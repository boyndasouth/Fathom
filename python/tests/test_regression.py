"""M10a: regression targets through checks, search and terrain."""

import json

import numpy as np
import planted
import pytest

from fathom import worker_api
from fathom.preflight import run_preflight
from fathom.preprocess import plan_preprocessing
from fathom.regression import (MAX_BINS, quantile_bins, regression_folds, regression_rows, regression_split,
                               target_values)
from fathom.search import FAMILY_ORDER, REG_LABELS, run_search
from fathom.terrain import run_terrain

ALL = ["logreg", "tree", "gboost", "forest", "knn"]
FAST = ["logreg", "tree"]


def make_state(df, target="target", seed=42, findings=True):
    df = df.copy()
    df[target] = target_values(df[target])
    transformer, _ = plan_preprocessing(df, target, seed)
    split = regression_split(df[target].to_numpy(), seed)
    state = {"df": df, "target": target, "seed": seed, "split": split, "transformer": transformer,
             "task": "regression"}
    if findings:
        state["findings"] = run_preflight(df, target, seed, split=split, task="regression")
    return state


def by_id(payload):
    return {r["modelId"]: r for r in payload["results"]}


def strip_times(p):
    return [{k: v for k, v in r.items() if k != "fitSeconds"} for r in p["results"]]


# ---------------------------------------------------------------- split and folds


def test_bins_are_equal_sized_and_ordered():
    y = np.random.default_rng(0).lognormal(size=1000)
    b = quantile_bins(y)
    assert b.min() == 0 and b.max() == MAX_BINS - 1
    assert set(np.bincount(b)) == {100}
    # Higher bins hold higher values.
    assert all(y[b == k].max() <= y[b == k + 1].min() for k in range(MAX_BINS - 1))
    # Fewer bins when rows are scarce, a single bin when very few.
    assert quantile_bins(y[:45]).max() == 3
    assert quantile_bins(y[:8]).max() == 0


def test_binned_split_is_deterministic_and_keeps_the_distribution():
    y = np.random.default_rng(1).lognormal(mean=3, sigma=1, size=5000)
    a, b = regression_split(y, 42), regression_split(y.copy(), 42)
    assert all(np.array_equal(x, z) for x, z in zip(a, b))
    train, test = a
    assert len(test) == 1000 and len(np.intersect1d(train, test)) == 0
    assert len(train) + len(test) == len(y)
    # Every decile of the target has its fair 20% share in the holdout.
    per_bin = np.bincount(quantile_bins(y)[test], minlength=MAX_BINS)
    assert per_bin.min() >= 95 and per_bin.max() <= 105
    assert abs(np.median(y[test]) - np.median(y[train])) / np.median(y) < 0.05
    assert not np.array_equal(regression_split(y, 7)[1], test)


def test_holdout_rows_never_reach_the_folds():
    df = planted.regression_base()
    state = make_state(df)
    train, test = state["split"]
    y = df["target"].to_numpy()
    rows = regression_rows(train, y, 42, 1_000)
    assert len(rows) == 1_000 and set(rows) <= set(train)
    folds = regression_folds(y[rows], 5, 42)
    assert len(folds) == 5
    used = set()
    for tr, va in folds:
        assert len(np.intersect1d(tr, va)) == 0
        used |= set(rows[va])
    assert used == set(rows) and not used & set(test)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, regression_folds(y[rows], 5, 42)))


def test_non_numeric_target_is_refused_readably():
    df = planted.regression_base(rows=200)
    df["target"] = df["target"].astype(object)
    df.loc[3, "target"] = "n/a?"
    with pytest.raises(worker_api.FathomError, match="aren't numbers"):
        worker_api.load_csv(df.to_csv(index=False), "target", 42, "regression")


# ---------------------------------------------------------------- pre-flight


def leakage(findings):
    return [f for f in findings if f["check"] == "leakage"]


def test_planted_leak_is_flagged():
    f = leakage(run_preflight(planted.regression_with_leak(), "target", 42, task="regression"))
    assert [x["columns"] for x in f] == [["leaky"]]
    assert f[0]["severity"] == "high"
    assert f[0]["evidence"]["r2"] >= 0.95 and abs(f[0]["evidence"]["spearman"]) >= 0.99


@pytest.mark.parametrize("make", [planted.diabetes, planted.regression_base])
def test_no_false_leakage_on_honest_data(make):
    findings = run_preflight(make(), "target", 42, task="regression")
    assert leakage(findings) == []


def test_target_shape_fires_on_a_lognormal_target():
    findings = run_preflight(planted.regression_lognormal(), "target", 42, task="regression")
    shape = {f["severity"]: f for f in findings if f["check"] == "target_shape"}
    assert set(shape) == {"warning", "info"}
    assert shape["info"]["evidence"]["skewness"] > 2
    assert "log of the target" in shape["info"]["fix"]
    assert shape["warning"]["evidence"]["share"] > 0.01
    assert not any(f["check"] == "imbalance" for f in findings)


def test_honest_targets_have_no_shape_findings():
    for df in (planted.diabetes(), planted.regression_base()):
        assert not [f for f in run_preflight(df, "target", 42, task="regression") if f["check"] == "target_shape"]


def test_regression_conflicting_duplicates_mean_same_features_other_target():
    df = planted.regression_base(rows=500)
    twin = df.iloc[[0]].copy()
    twin["target"] = twin["target"] + 100
    findings = run_preflight(__import__("pandas").concat([df, twin], ignore_index=True), "target", 42, task="regression")
    conflicts = [f for f in findings if f["check"] == "duplicates" and "different targets" in f["title"]]
    assert conflicts and conflicts[0]["evidence"]["conflicting_rows"] == 2


# ---------------------------------------------------------------- search


def test_every_family_returns_regression_scores_and_baseline_is_near_zero():
    p = run_search(make_state(planted.regression_base()), ALL, 3, 600)
    assert p["task"] == "regression" and p["rankedBy"] == "rmse" and p["cvFolds"] == 3
    ids = by_id(p)
    assert set(ids) == {"baseline", *ALL}
    for r in ids.values():
        assert r["task"] == "regression" and r["status"] == "done", r
        assert r["label"] == REG_LABELS[r["family"]]
        for part in ("cv", "holdout"):
            assert set(r[part]) == {"r2", "rmse", "mae"}
            assert r[part]["rmse"] >= r[part]["mae"] >= 0
        assert r["overfitGap"] == pytest.approx(r["trainR2"] - r["cv"]["r2"], abs=1e-5)
        assert r["cvRmseStd"] >= 0
        e = r["errors"]
        assert e["modelId"] == r["modelId"] and len(e["largest"]) == 200
        assert e["mae"] == pytest.approx(r["holdout"]["mae"], abs=1e-5)
        errs = [abs(x["error"]) for x in e["largest"]]
        assert errs == sorted(errs, reverse=True)
        assert all(x["error"] == pytest.approx(x["predicted"] - x["actual"], abs=1e-5) for x in e["largest"])
    assert abs(ids["baseline"]["cv"]["r2"]) < 0.02 and abs(ids["baseline"]["holdout"]["r2"]) < 0.02
    assert ids["logreg"]["label"] == "Linear regression (ridge)"
    assert ids["logreg"]["cv"]["r2"] > 0.9  # make_regression is linear
    # Ranked by CV RMSE, lowest first.
    rmses = [r["cv"]["rmse"] for r in p["results"]]
    assert rmses == sorted(rmses)
    assert "confusion" not in ids["logreg"]["errors"]


def test_same_seed_gives_identical_regression_results():
    df = planted.regression_base()
    a = run_search(make_state(df), ALL, 3, 600)
    b = run_search(make_state(df.copy()), ALL, 3, 600)
    assert strip_times(a) == strip_times(b) and a["tooGood"] == b["tooGood"]


def test_tiny_budget_skips_models():
    p = run_search(make_state(planted.regression_base(), findings=False), ALL, 3, 0)
    ids = by_id(p)
    assert ids["baseline"]["status"] == "done"
    for f in ALL:
        assert ids[f]["status"] == "skipped_budget" and ids[f]["task"] == "regression"
    assert [r["family"] for r in p["results"][1:]] == [f for f in FAMILY_ORDER if f in ALL]


def test_too_good_fires_on_the_planted_leak_only():
    leak = run_search(make_state(planted.regression_with_leak()), FAST, 3, 600)
    assert leak["tooGood"]["flagged"]
    assert "leaky" in leak["tooGood"]["relatedFinding"]
    for honest in (planted.diabetes(), planted.regression_base()):
        p = run_search(make_state(honest), FAST, 3, 600)
        assert not p["tooGood"]["flagged"], p["tooGood"]


def test_worker_api_regression_round_trip():
    df = planted.diabetes()
    loaded = json.loads(worker_api.load_csv(df.to_csv(index=False), "target", 42, "regression"))
    assert loaded["task"] == "regression" and loaded["rows"] == 442
    pf = json.loads(worker_api.preflight())
    assert not leakage(pf["findings"])
    p = json.loads(worker_api.search(json.dumps(FAST), 5, 600))
    assert p["task"] == "regression" and p["cvFolds"] == 5
    # M10b: the 3D view works for regression too (the M10a refusal is gone).
    assert json.loads(worker_api.project("pca", 3)[0])["task"] == "regression"
    # Classification is still the default.
    assert json.loads(worker_api.load_csv(planted.base().to_csv(index=False), "target", 42))["task"] == "classification"
    with pytest.raises(worker_api.FathomError, match="Unknown task"):
        worker_api.load_csv("a,b\n1,2\n3,4\n", "b", 42, "clustering")


# ---------------------------------------------------------------- terrain


def test_regression_terrain_is_deterministic_and_uses_r2():
    df = planted.regression_base()

    def run():
        st = make_state(df, findings=False)
        run_search(st, ["tree"], 3, 600)
        return run_terrain(st, "tree", 4, 3, 600)

    a, b = run(), run()
    strip = lambda p: [{k: v for k, v in t.items() if k != "seconds"} for t in p["trials"]]  # noqa: E731
    assert strip(a) == strip(b) and a["best"] == b["best"]
    assert a["task"] == "regression" and a["scoreLabel"] == "R²" and len(a["trials"]) == 16
    t = a["trials"][0]
    assert t["task"] == "regression" and {"score", "scoreStd", "trainScore"} <= set(t) and "cvF1" not in t
    best = max(a["trials"], key=lambda t: t["score"])
    assert (a["best"]["i"], a["best"]["j"]) == (best["i"], best["j"])
    tuned = a["tuned"]
    assert tuned["task"] == "regression" and tuned["modelId"] == "tree_tuned"
    assert set(tuned["cv"]) == {"r2", "rmse", "mae"} and tuned["cv"]["r2"] == pytest.approx(best["score"], abs=1e-5)
    assert tuned["errors"]["largest"]
