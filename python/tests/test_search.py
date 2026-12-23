import json

import numpy as np
import planted
import pytest
from sklearn.base import clone as real_clone
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.tree import DecisionTreeClassifier

from fathom import search, worker_api
from fathom.preflight import make_holdout_split, run_preflight
from fathom.preprocess import plan_preprocessing
from fathom.search import OVERFIT_GAP, rank_results, run_search, search_rows

ALL = ["logreg", "tree", "gboost", "forest", "knn"]
FAST = ["logreg", "tree"]


def sklearn_frame(loader):
    data = loader(as_frame=True)
    df = data.frame.copy()
    df["target"] = df["target"].map(dict(enumerate(data.target_names)))
    return df


def make_state(df, target="target", seed=42, findings=True):
    transformer, _ = plan_preprocessing(df, target, seed)
    split = make_holdout_split(df[target], seed)
    state = {"df": df, "target": target, "seed": seed, "split": split, "transformer": transformer}
    if findings:
        state["findings"] = run_preflight(df, target, seed, split=split)
    return state


def by_id(payload):
    return {r["modelId"]: r for r in payload["results"]}


# ---------------------------------------------------------------- determinism and shape


def test_same_seed_same_results():
    df = planted.base()
    a = run_search(make_state(df), ALL, 3, 600)
    b = run_search(make_state(df.copy()), ALL, 3, 600)
    strip = lambda p: [{k: v for k, v in r.items() if k != "fitSeconds"} for r in p["results"]]  # noqa: E731
    assert strip(a) == strip(b)
    assert a["tooGood"] == b["tooGood"]
    assert all(r["status"] == "done" for r in a["results"])


def test_payload_shape_and_baseline():
    p = run_search(make_state(planted.base()), FAST, 3, 600)
    assert set(p) == {"results", "rankedBy", "cvFolds", "searchRows", "holdoutRows", "seconds", "tooGood"}
    assert p["rankedBy"] == "f1_macro" and p["cvFolds"] == 3
    assert p["searchRows"] == 1600 and p["holdoutRows"] == 400
    ids = by_id(p)
    assert set(ids) == {"baseline", "logreg", "tree"}
    base = ids["baseline"]
    assert base["status"] == "done" and base["cv"]["rocAuc"] == pytest.approx(0.5)
    for r in p["results"]:
        assert set(r["cv"]) == {"accuracy", "f1", "rocAuc"} and set(r["holdout"]) == set(r["cv"])
        assert r["overfitGap"] == pytest.approx(r["trainF1"] - r["cv"]["f1"], abs=1e-5)
        assert all(isinstance(v, (str, int, float, bool)) or v is None for v in r["params"].values())
    json.dumps(p, allow_nan=False)  # must be valid JSON for the worker


def test_ranked_by_cv_f1_with_stable_ties():
    p = run_search(make_state(planted.base()), ALL, 3, 600)
    f1s = [r["cv"]["f1"] for r in p["results"]]
    assert f1s == sorted(f1s, reverse=True)
    tied = [{"modelId": f, "family": f, "status": "done", "cv": {"f1": 0.8}} for f in ["forest", "tree", "logreg"]]
    assert [r["family"] for r in rank_results(tied)] == ["logreg", "tree", "forest"]


def test_not_offered_families_are_failed_rows_and_unknown_raises():
    p = run_search(make_state(planted.base()), ["logreg", "mlp_tfjs"], 3, 600)
    mlp = by_id(p)["mlp_tfjs"]
    assert mlp["status"] == "failed" and "trains in TensorFlow.js" in mlp["note"]
    assert p["results"][-1]["modelId"] == "mlp_tfjs"
    with pytest.raises(search.SearchError, match="Unknown model family"):
        run_search(make_state(planted.base()), ["xgboost"], 3, 600)


def test_multiclass_roc_auc():
    p = run_search(make_state(sklearn_frame(load_wine), findings=False), ["logreg"], 3, 600)
    assert by_id(p)["logreg"]["cv"]["rocAuc"] > 0.9


# ---------------------------------------------------------------- budget


def test_zero_budget_skips_every_model_but_the_baseline():
    p = run_search(make_state(planted.base()), ALL, 3, 0)
    ids = by_id(p)
    assert ids["baseline"]["status"] == "done"
    for f in ALL:
        assert ids[f]["status"] == "skipped_budget"
        assert "time budget" in ids[f]["note"]
        assert "cv" not in ids[f]
    assert [r["modelId"] for r in p["results"]] == ["baseline", "logreg", "tree", "gboost", "forest", "knn"]


def test_first_fold_estimate_skips_a_slow_model(monkeypatch):
    """Fake time: each logistic-regression fit "takes" 20 s, so 5 folds can't fit in a 60 s budget."""
    now = [0.0]

    def slow_clone(est):
        c = real_clone(est)
        if type(getattr(c, "named_steps", {}).get("est", c)).__name__ == "LogisticRegression":
            fit = c.fit
            c.fit = lambda X, y: (now.__setitem__(0, now[0] + 20), fit(X, y))[1]
        return c

    monkeypatch.setattr(search, "clone", slow_clone)
    p = run_search(make_state(planted.base()), ["logreg", "tree"], 5, 60, clock=lambda: now[0])
    assert by_id(p)["tree"]["status"] == "done"  # later, faster models still run
    lr = by_id(p)["logreg"]
    assert lr["status"] == "skipped_budget"
    assert "one fold took" in lr["note"] and "Raise the budget" in lr["note"]


def test_skipped_models_are_not_kept():
    state = make_state(planted.base())
    run_search(state, ALL, 3, 0)
    assert set(state["models"]) == {"baseline"}


# ---------------------------------------------------------------- overfitting


def test_overfit_gap_on_an_unpruned_tree(monkeypatch):
    real = search.make_estimator

    def unpruned(family, seed):
        return DecisionTreeClassifier(random_state=seed) if family == "tree" else real(family, seed)

    monkeypatch.setattr(search, "make_estimator", unpruned)
    tree = by_id(run_search(make_state(planted.base()), ["tree"], 5, 600))["tree"]
    assert tree["trainF1"] == pytest.approx(1.0)  # an unpruned tree memorises its training rows
    assert tree["overfitGap"] == pytest.approx(1.0 - tree["cv"]["f1"], abs=1e-5)
    assert tree["overfitGap"] > OVERFIT_GAP


# ---------------------------------------------------------------- too good to be true


def test_too_good_fires_on_a_planted_leak():
    for df in (planted.with_leak(), planted.combined()):
        tg = run_search(make_state(df), FAST, 5, 600)["tooGood"]
        assert tg["flagged"] is True
        assert tg["relatedFinding"] == '"leaky" alone predicts the target almost perfectly'
        assert "leaky" in tg["reason"]


@pytest.mark.parametrize("loader", [load_breast_cancer, load_wine])
def test_too_good_stays_off_for_clean_datasets(loader):
    tg = run_search(make_state(sklearn_frame(loader)), ALL, 5, 600)["tooGood"]
    assert tg == {"flagged": False, "reason": ""}


# ---------------------------------------------------------------- the holdout stays out


def test_folds_never_touch_the_holdout(monkeypatch):
    seen, final_rows = [], []

    def spy_clone(est):
        c = real_clone(est)
        fit = c.fit

        def spy_fit(X, y):
            if hasattr(X, "index"):  # a fold: the whole pipeline on raw rows
                seen.append(set(X.index))
            else:  # the final refit: the estimator on rows already in the shared feature space
                final_rows.append(len(X))
            return fit(X, y)

        c.fit = spy_fit
        return c

    monkeypatch.setattr(search, "clone", spy_clone)
    state = make_state(planted.base())
    run_search(state, FAST, 3, 600)
    train, test = state["split"]
    holdout = set(test.tolist())
    assert len(seen) == 3 * 3  # 3 models x 3 folds
    assert all(rows.isdisjoint(holdout) for rows in seen)
    assert final_rows == [len(train)] * 3  # each final fit: all (search) training rows, no holdout
    # The shared preprocessor of the final models was fitted on the training split only.
    scaler = state["fitted_preprocessor"].named_transformers_["impute_scale"].named_steps["scale"]
    assert scaler.n_samples_seen_ == len(train)


def test_search_rows_are_capped_stratified_and_seeded():
    y = np.array(["a"] * 900 + ["b"] * 100)
    train = np.arange(1000)
    rows = search_rows(train, y, 42, max_rows=200)
    assert len(rows) == 200 and np.array_equal(rows, search_rows(train, y, 42, max_rows=200))
    assert (y[rows] == "b").sum() == 20
    assert np.array_equal(search_rows(train[:150], y, 42, max_rows=200), train[:150])


# ---------------------------------------------------------------- worker API


def test_worker_api_search_streams_partials():
    worker_api.load_csv(planted.base().to_csv(index=False), "target", 42)
    with pytest.raises(worker_api.FathomError, match="pre-flight"):
        worker_api.search(json.dumps(FAST), 3, 60)
    worker_api.preflight()
    events = []
    payload = json.loads(worker_api.search(json.dumps(FAST), 3, 600, lambda s, p, part: events.append((s, p, part))))
    partials = [json.loads(part) for _, _, part in events if part is not None]
    assert [r["modelId"] for r in partials] == ["baseline", "logreg", "tree"]
    assert any("fold 2 of 3" in s for s, _, _ in events)
    pcts = [p for _, p, _ in events]
    assert pcts == sorted(pcts) and 0 <= pcts[0] and pcts[-1] == 100
    assert sorted(r["modelId"] for r in payload["results"]) == sorted(r["modelId"] for r in partials)
    assert set(worker_api.STATE["models"]) == {"baseline", "logreg", "tree"}


def test_worker_api_search_readable_errors():
    worker_api.load_csv(planted.base().to_csv(index=False), "target", 42)
    worker_api.preflight()
    with pytest.raises(worker_api.FathomError, match="at least 2 folds"):
        worker_api.search(json.dumps(FAST), 1, 60)
