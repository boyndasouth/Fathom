import json

import numpy as np
import pandas as pd
import planted
import pytest
from sklearn.datasets import load_wine

from fathom import explain, worker_api
from fathom.explain import (
    IMPORTANCE_MAX_ROWS,
    MISTAKES_MAX,
    error_summary,
    explain_row,
    feature_owners,
    linear_contributions,
)
from fathom.preflight import labels, make_holdout_split
from fathom.preprocess import plan_preprocessing
from fathom.project import ProjectError
from fathom.search import run_search


def trained(df, models=("logreg", "tree"), target="target", seed=42):
    transformer, _ = plan_preprocessing(df, target, seed)
    state = {"df": df, "target": target, "seed": seed, "split": make_holdout_split(df[target], seed),
             "transformer": transformer}
    payload = run_search(state, list(models), 3, 10_000)
    return state, payload


def wine():
    data = load_wine(as_frame=True)
    df = data.frame.copy()
    df["target"] = df["target"].map(dict(enumerate(data.target_names)))
    return df


def only_a(n=800, seed=0):
    """Only column `a` decides the class; `b`, `c` and `colour` are noise."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n),
                       "colour": rng.choice(["red", "blue", "green"], size=n)})
    df["target"] = np.where(df["a"] > 0, "yes", "no")
    return df


def row_ids(state, which):
    return [int(i) + 1 for i in state["split"][which]]


def strip_ms(p):
    return {k: v for k, v in p.items() if k != "ms"}


# ---------------------------------------------------------------- determinism


def test_same_seed_and_row_give_identical_explanation():
    out = []
    for _ in range(2):
        state, _ = trained(planted.base(), ("logreg", "forest"))
        rid = row_ids(state, 1)[3]
        out.append([strip_ms(explain_row(state, m, {"__rowId": rid})) for m in ("logreg", "forest")])
    assert out[0] == out[1]
    assert json.dumps(out[0], allow_nan=False)  # JSON-safe


# ---------------------------------------------------------------- neighbours


@pytest.mark.parametrize("which", [0, 1])  # a training row, then a holdout row
def test_neighbours_are_training_rows_and_never_the_row_itself(which):
    state, _ = trained(planted.with_duplicates(), ("logreg",))
    train = set(row_ids(state, 0))
    for rid in row_ids(state, which)[:25]:
        p = explain_row(state, "logreg", {"__rowId": rid})
        ids = [n["rowId"] for n in p["neighbours"]]
        assert len(ids) == explain.NEIGHBOURS and len(set(ids)) == len(ids)
        assert rid not in ids
        assert set(ids) <= train
        assert [n["distance"] for n in p["neighbours"]] == sorted(n["distance"] for n in p["neighbours"])
        assert all(len(n["values"]) == min(explain.NEIGHBOUR_COLUMNS, 8) for n in p["neighbours"])
        assert p["actual"] == str(state["df"]["target"].iloc[rid - 1])


def test_neighbour_summary_and_row_without_id():
    state, _ = trained(planted.base(), ("logreg",))
    p = explain_row(state, "logreg", {"f0": 0.5, "colour": "red", "f1": None})
    assert "rowId" not in p and "actual" not in p
    assert len(p["neighbours"]) == explain.NEIGHBOURS
    n_top = max(sum(n["actual"] == lab for n in p["neighbours"]) for lab in ("yes", "no"))
    assert p["neighbourSummary"].startswith(f"{n_top} of 5 similar training rows are labelled ")


def test_sent_values_override_the_stored_row():
    state, _ = trained(only_a(), ("logreg",))
    rid = row_ids(state, 1)[0]
    stored = explain_row(state, "logreg", {"__rowId": rid})
    flipped = -state["df"]["a"].iloc[rid - 1] * 5
    edited = explain_row(state, "logreg", {"__rowId": rid, "a": float(flipped)})
    assert stored["predicted"] != edited["predicted"]
    assert edited["rowValues"]["a"] == pytest.approx(flipped)


# ---------------------------------------------------------------- why this prediction


@pytest.mark.parametrize("make", [planted.base, wine])
def test_linear_contributions_rebuild_the_decision_function(make):
    state, _ = trained(make(), ("logreg",))
    pipe = state["models"]["logreg"]
    prep, est = pipe.named_steps["prep"], pipe.named_steps["est"]
    owners = feature_owners(prep)
    X = state["df"].drop(columns=["target"]).iloc[:40]
    Xt = prep.transform(X)
    dec = est.decision_function(Xt)
    for i in range(len(X)):
        for cls in range(len(est.classes_)):
            effects, b = linear_contributions(est, Xt[i], owners, cls)
            assert set(effects) == set(owners)
            if dec.ndim == 1:
                want = dec[i] if cls == 1 else -dec[i]
            else:
                want = dec[i, cls]
            assert sum(effects.values()) + b == pytest.approx(want, abs=1e-8)


def test_method_names_per_family():
    state, _ = trained(planted.base(), ("logreg", "tree", "gboost", "forest"))
    rid = row_ids(state, 1)[0]
    for m in ("logreg", "tree", "gboost", "forest", "baseline"):
        p = explain_row(state, m, {"__rowId": rid})
        want = "linear_contribution" if m == "logreg" else "typical_value_swap"
        assert p["method"] == want
        assert p["methodLabel"] == explain.METHOD_LABELS[want]
        assert len(p["contributions"]) == explain.TOP_CONTRIBUTIONS
        effects = [abs(c["effect"]) for c in p["contributions"]]
        assert effects == sorted(effects, reverse=True)
    assert explain.METHOD_LABELS["linear_contribution"].startswith("Linear contribution")
    assert "approximate" in explain.METHOD_LABELS["typical_value_swap"]


@pytest.mark.parametrize("model", ["logreg", "forest", "tree"])
def test_planted_column_ranks_first(model):
    state, _ = trained(only_a(), (model,))
    df = state["df"]
    hold = np.asarray(state["split"][1])
    # Rows on the other side of a's typical value (its training median). For rows on the same side,
    # "replace with a typical value" honestly changes nothing (every effect is about 0): that is the
    # method's known limit, and the UI says so; logistic regression has no such limit.
    med = df["a"].iloc[state["split"][0]].median()
    far = [int(i) + 1 for i in hold if abs(df["a"].iloc[i]) > 1.2 and np.sign(df["a"].iloc[i]) != np.sign(med)][:10]
    assert len(far) >= 5
    for rid in far:
        p = explain_row(state, model, {"__rowId": rid})
        assert p["contributions"][0]["column"] == "a", p["contributions"]
        assert p["contributions"][0]["effect"] > 0  # it pushed TOWARDS the predicted class
    assert p["globalImportance"][0]["column"] == "a"


# ---------------------------------------------------------------- global importance


def test_permutation_importance_respects_row_cap_and_is_cached(monkeypatch):
    seen = []
    real = explain.permutation_importance

    def spy(est, X, y, **kw):
        seen.append((len(X), kw["n_repeats"], kw["random_state"]))
        return real(est, X, y, **kw)

    monkeypatch.setattr(explain, "permutation_importance", spy)
    monkeypatch.setattr(explain, "IMPORTANCE_MAX_ROWS", 50)
    state, _ = trained(planted.base(), ("logreg",))
    rid = row_ids(state, 1)[0]
    a = explain_row(state, "logreg", {"__rowId": rid})
    b = explain_row(state, "logreg", {"__rowId": rid + 0})
    assert seen == [(50, explain.IMPORTANCE_REPEATS, 42)]  # capped, seeded, computed once
    assert a["globalImportance"] == b["globalImportance"]
    assert IMPORTANCE_MAX_ROWS == 2_000


# ---------------------------------------------------------------- mistakes summary


@pytest.mark.parametrize("make", [planted.base, wine])
def test_confusion_matrix_matches_holdout_scores(make):
    state, payload = trained(make(), ("logreg", "tree", "knn"))
    n_hold = payload["holdoutRows"]
    for r in payload["results"]:
        if r["status"] != "done":
            continue
        e = r["errors"]
        cm = np.array(e["confusion"])
        assert e["modelId"] == r["modelId"]
        assert cm.shape == (len(e["classes"]),) * 2
        assert cm.sum() == n_hold
        assert np.trace(cm) / n_hold == pytest.approx(r["holdout"]["accuracy"], abs=1e-6)
        wrong = n_hold - np.trace(cm)
        assert len(e["mistakes"]) == min(wrong, MISTAKES_MAX)
        conf = [m["confidence"] for m in e["mistakes"]]
        assert conf == sorted(conf, reverse=True)
        hold = set(row_ids(state, 1))
        assert all(m["rowId"] in hold and m["actual"] != m["predicted"] for m in e["mistakes"])


def test_mistakes_capped_and_ties_by_row_id():
    state, _ = trained(planted.base(), ("logreg",))
    df = state["df"]
    test_idx = np.asarray(state["split"][1])
    X = df.drop(columns=["target"]).iloc[test_idx]
    y = labels(df["target"])[test_idx]
    e = error_summary("baseline", state["models"]["baseline"], X, y, test_idx + 1, max_mistakes=7)
    assert len(e["mistakes"]) == 7
    ids = [m["rowId"] for m in e["mistakes"]]
    assert ids == sorted(ids)  # the baseline is equally sure everywhere: ties go by row id


# ---------------------------------------------------------------- worker API


def test_worker_predict_row_and_readable_errors():
    df = planted.base()
    worker_api.load_csv(df.to_csv(index=False), "target", 42)
    worker_api.preflight()
    worker_api.search(json.dumps(["logreg"]), 3, 10_000)
    p = json.loads(worker_api.predict_row("logreg", json.dumps({"__rowId": 5})))
    assert p["rowId"] == 5 and p["modelId"] == "logreg"
    assert len(p["rowPca"]) == 3 and all(len(n["pca"]) == 3 for n in p["neighbours"])
    with pytest.raises(worker_api.FathomError, match="isn't in the loaded data"):
        worker_api.predict_row("logreg", json.dumps({"__rowId": 999_999}))
    with pytest.raises(worker_api.FathomError, match="no trained model"):
        worker_api.predict_row("nope", json.dumps({"__rowId": 5}))
    with pytest.raises(worker_api.FathomError, match="valid JSON"):
        worker_api.predict_row("logreg", "{oops")


def test_explain_before_training_is_readable():
    with pytest.raises(ProjectError, match="Train some models first"):
        explain_row({"df": planted.base()}, "logreg", {})
