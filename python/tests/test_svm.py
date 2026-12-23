"""M11: the support vector machine family (SVC / SVR with an RBF kernel), through every stage.

- Same seed, same results (both tasks); the SVM is opt-in and leaves every other model as it was.
- The row cap: an SVM cross-validates and fits on at most SVM_MAX_ROWS search rows, and says so.
- SVR's C and epsilon come only from the training rows' targets (each fold's, then all capped rows').
- The terrain's C × gamma values are valid for scikit-learn, and gamma is a multiple of "scale".
- `probaMismatch` counts the holdout rows where `predict` and the Platt probabilities disagree.
- Export: ONNX ships only when parity passes, otherwise with a readable reason; score.py --check passes.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import planted
import pytest
from sklearn.svm import SVC, SVR

from fathom import export, search, terrain, worker_api
from fathom.boundary import boundary
from fathom.explain import explain_row
from fathom.preflight import make_holdout_split, run_preflight
from fathom.preprocess import plan_preprocessing
from fathom.regression import regression_folds, regression_split, target_values
from fathom.search import fit_params, proba_mismatch, run_search, svm_rows, svr_params
from fathom.terrain import TERRAINS, gamma_scale, run_terrain, svm_trial_params

ROOT = Path(__file__).resolve().parents[2]
TITANIC = ROOT / "tests" / "fixtures" / "titanic-style.csv"
onnx_deps = pytest.mark.skipif(importlib.util.find_spec("skl2onnx") is None or importlib.util.find_spec("onnxruntime") is None,
                               reason="needs skl2onnx and onnxruntime")


def cls_state(df=None, target="target", seed=42):
    df = planted.base(rows=600) if df is None else df
    transformer, columns = plan_preprocessing(df, target, seed)
    split = make_holdout_split(df[target], seed)
    return {"df": df, "target": target, "seed": seed, "split": split, "transformer": transformer,
            "columns": columns, "findings": run_preflight(df, target, seed, split=split)}


def reg_state(df=None, target="target", seed=42):
    df = (planted.regression_base(rows=600) if df is None else df).copy()
    df[target] = target_values(df[target])
    transformer, columns = plan_preprocessing(df, target, seed)
    split = regression_split(df[target].to_numpy(), seed)
    return {"df": df, "target": target, "seed": seed, "split": split, "transformer": transformer,
            "columns": columns, "task": "regression",
            "findings": run_preflight(df, target, seed, split=split, task="regression")}


def by_id(payload):
    return {r["modelId"]: r for r in payload["results"]}


def no_times(payload):
    return [{k: v for k, v in r.items() if k != "fitSeconds"} for r in payload["results"]]


def write(files, folder: Path) -> Path:
    for name, data in files:
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return folder


# ---------------------------------------------------------------- the family


@pytest.mark.parametrize("make", [cls_state, reg_state])
def test_svm_is_deterministic_for_the_same_seed(make):
    a = run_search(make(), ["svm"], 3, 1e6)
    b = run_search(make(), ["svm"], 3, 1e6)
    assert no_times(a) == no_times(b)
    svm = by_id(a)["svm"]
    assert svm["status"] == "done" and svm["label"] == "Support vector machine (RBF)"
    assert svm["params"]["maxRows"] == search.SVM_MAX_ROWS


def test_estimators_and_labels():
    svc = search.make_estimator("svm", 7)
    assert isinstance(svc, SVC) and svc.kernel == "rbf" and svc.C == 1.0 and svc.gamma == "scale"
    assert svc.probability is True and svc.random_state == 7
    svr = search.make_regressor("svm", 7)
    assert isinstance(svr, SVR) and svr.kernel == "rbf" and svr.gamma == "scale"
    assert search.LABELS["svm"] == search.REG_LABELS["svm"] == "Support vector machine (RBF)"
    assert "svm" in search.OFFERED and "svm" not in search.NOT_OFFERED and "mlp_tfjs" in search.NOT_OFFERED


def test_svm_does_not_change_the_other_models():
    """Ticking SVM adds one row; every other result is exactly what a run without it gives."""
    plain = run_search(cls_state(), ["logreg", "tree"], 3, 1e6)
    more = run_search(cls_state(), ["logreg", "tree", "svm"], 3, 1e6)
    others = [r for r in no_times(more) if r["modelId"] != "svm"]
    assert sorted(others, key=lambda r: r["modelId"]) == sorted(no_times(plain), key=lambda r: r["modelId"])
    assert "probaMismatch" not in json.dumps(plain)


def test_svm_runs_last_and_ties_rank_it_after_the_others():
    assert search.FAMILY_ORDER[-1] == "svm"
    tied = [{"modelId": f, "family": f, "status": "done", "cv": {"f1": 0.8}} for f in ["svm", "knn", "logreg"]]
    assert [r["family"] for r in search.rank_results(tied)] == ["logreg", "knn", "svm"]


# ---------------------------------------------------------------- the row cap


@pytest.mark.parametrize("make", [cls_state, reg_state])
def test_row_cap_is_applied_and_reported(make, monkeypatch):
    monkeypatch.setattr(search, "SVM_MAX_ROWS", 150)
    state = make()
    p = run_search(state, ["logreg", "svm"], 3, 1e6)
    svm = by_id(p)["svm"]
    assert p["searchRows"] > 150 and svm["status"] == "done" and svm["params"]["maxRows"] == 150
    assert state["models"]["svm"].named_steps["est"].shape_fit_[0] == 150
    assert state["models"]["logreg"].named_steps["est"].n_features_in_  # the others still use every search row


def test_capped_rows_are_seeded_and_stratified():
    y = np.array(["a"] * 900 + ["b"] * 100)
    rows = np.arange(1000)
    one = svm_rows(rows, y, 42, "classification", 200)
    assert np.array_equal(one, svm_rows(rows, y, 42, "classification", 200))
    assert len(one) == 200 and (y[one] == "b").sum() == 20 and np.all(np.diff(one) > 0)
    assert np.array_equal(svm_rows(rows[:150], y, 42, "classification", 200), rows[:150])  # fewer rows: all of them
    reg = svm_rows(rows, np.arange(1000.0), 42, "regression", 100)
    assert len(reg) == 100 and np.histogram(reg, bins=10, range=(0, 1000))[0].tolist() == [10] * 10


def test_cap_leaves_small_data_on_the_shared_folds():
    """Below the cap the SVM uses exactly the search rows and folds every family uses."""
    state = cls_state()
    run_search(state, ["svm"], 3, 1e6)
    assert state["models"]["svm"].named_steps["est"].shape_fit_[0] == state["search_rows"]


# ---------------------------------------------------------------- SVR's C and epsilon


def test_svr_rule_of_thumb():
    y = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    m, s = y.mean(), y.std()
    assert svr_params(y) == pytest.approx({"C": max(abs(m + 3 * s), abs(m - 3 * s)), "epsilon": 0.1 * s})
    assert svr_params(-y)["C"] == pytest.approx(svr_params(y)["C"])  # symmetric in sign
    assert svr_params(np.zeros(4)) == {"C": 1.0, "epsilon": 0.0}  # never an invalid C
    assert fit_params("svm", "classification", y) == {} and fit_params("forest", "regression", y) == {}


def test_svr_settings_come_only_from_training_fold_targets(monkeypatch):
    seen = []
    real = search.svr_params
    monkeypatch.setattr(search, "svr_params", lambda y: seen.append(np.asarray(y).copy()) or real(y))
    state = reg_state()
    p = run_search(state, ["svm"], 3, 1e6)
    y_all = state["df"]["target"].to_numpy()
    rows = np.asarray(state["split"][0])  # 480 search rows: under the cap, so the shared folds
    y = y_all[rows]
    folds = regression_folds(y, p["cvFolds"], 42)
    want = [y[tr] for tr, _ in folds] + [y]
    assert len(seen) == len(want)
    for got, exp in zip(seen, want):
        assert np.array_equal(got, exp)
    hold = set(np.asarray(state["split"][1]).tolist())
    assert not hold & set(rows.tolist())
    est = state["models"]["svm"].named_steps["est"]
    assert est.C == pytest.approx(real(y)["C"]) and est.epsilon == pytest.approx(real(y)["epsilon"])
    params = by_id(p)["svm"]["params"]
    assert params["C"] == pytest.approx(est.C, rel=1e-6) and params["epsilon"] == pytest.approx(est.epsilon, rel=1e-6)


def test_terrain_svr_settings_come_from_each_fold(monkeypatch):
    seen = []
    real = terrain.svr_params
    monkeypatch.setattr(terrain, "svr_params", lambda y: seen.append(len(y)) or real(y))
    state = reg_state()
    p = run_terrain(state, "svm", 4, 3, 1e6)
    n = p["rows"]
    # 16 trials × 3 folds (each about 2/3 of the terrain rows), then the refit on the 480 capped search rows.
    assert len(seen) == 16 * 3 + 1
    assert all(abs(k - n * 2 / 3) <= 2 for k in seen[:-1]) and seen[-1] == len(state["split"][0])


# ---------------------------------------------------------------- the terrain


def test_terrain_axes_are_valid_in_sklearn():
    spec = TERRAINS["svm"]
    assert spec["x"]["name"] == "C" and spec["y"]["name"] == "gamma" and spec["x"]["log"] and spec["y"]["log"]
    assert spec["x"]["values"] == spec["y"]["values"] == [0.1, 0.3, 1, 3, 10, 30]
    assert spec["max_rows"] == terrain.SVM_TERRAIN_MAX_ROWS == 2_000
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y_cls, y_reg = np.array([0, 1] * 30), X[:, 0] * 50 + 200
    for c in spec["x"]["values"]:
        for g in spec["y"]["values"]:
            p = {"C": c, "gamma": g}
            SVC(probability=False, **svm_trial_params(p, X, y_cls, False)).fit(X, y_cls)
            SVR(**svm_trial_params(p, X, y_reg, True)).fit(X, y_reg)


def test_gamma_is_a_multiple_of_scale_and_regression_c_of_the_rule():
    X = np.random.default_rng(1).normal(size=(50, 5)) * 3
    y = np.linspace(100, 300, 50)
    assert gamma_scale(X) == pytest.approx(1 / (5 * X.var()))
    assert gamma_scale(np.ones((5, 2))) == 1.0
    assert SVC(gamma="scale").fit(X, y > 200)._gamma == pytest.approx(gamma_scale(X))
    cls = svm_trial_params({"C": 3, "gamma": 0.3}, X, y, False)
    assert cls == pytest.approx({"C": 3.0, "gamma": 0.3 * gamma_scale(X)})
    reg = svm_trial_params({"C": 3, "gamma": 0.3}, X, y, True)
    assert reg == pytest.approx({"C": 3 * svr_params(y)["C"], "gamma": 0.3 * gamma_scale(X),
                                 "epsilon": svr_params(y)["epsilon"]})


@pytest.mark.parametrize("make", [cls_state, reg_state])
def test_terrain_runs_and_refits_with_probabilities(make, monkeypatch):
    monkeypatch.setattr(terrain, "SVM_TERRAIN_MAX_ROWS", 200)
    monkeypatch.setitem(TERRAINS["svm"], "max_rows", 200)
    state = make()
    a = run_terrain(state, "svm", 4, 3, 1e6)
    b = run_terrain(make(), "svm", 4, 3, 1e6)
    strip = lambda p: [{k: v for k, v in t.items() if k != "seconds"} for t in p["trials"]]  # noqa: E731
    assert strip(a) == strip(b) and a["rows"] == 200 and len(a["trials"]) == 16
    est = state["models"]["svm_tuned"].named_steps["est"]
    tuned = a["tuned"]
    assert tuned["params"]["maxRows"] == search.SVM_MAX_ROWS and tuned["params"]["gammaFactor"] in [0.1, 1, 3, 30]
    if isinstance(est, SVC):
        assert est.probability is True and "Platt" in tuned["note"]
        assert tuned["probaMismatch"] == proba_mismatch(state["models"]["svm_tuned"],
                                                        state["df"].drop(columns=["target"]).iloc[state["split"][1]])
    else:
        assert "CFactor" in tuned["params"] and "Platt" not in tuned["note"] and "probaMismatch" not in tuned
    assert est.C == pytest.approx(tuned["params"]["C"], rel=1e-5)


def test_svm_trials_score_without_probabilities(monkeypatch):
    """Terrain CV fits use probability=False (F1 needs only `predict`), which is about 5× faster."""
    fitted = []
    real_fit = SVC.fit

    def spy(self, X, y, sample_weight=None):
        fitted.append(self.probability)
        return real_fit(self, X, y, sample_weight)

    monkeypatch.setattr(SVC, "fit", spy)
    run_terrain(cls_state(), "svm", 4, 3, 1e6)
    assert fitted[:-1] == [False] * (16 * 3) and fitted[-1] is True


# ---------------------------------------------------------------- probabilities vs predict


def test_proba_mismatch_counts_disagreeing_rows():
    class Fake:
        classes_ = np.array(["a", "b"])

        def predict(self, X):
            return np.array(["a", "a", "b", "b"])

        def predict_proba(self, X):
            return np.array([[0.9, 0.1], [0.4, 0.6], [0.3, 0.7], [0.6, 0.4]])

    assert proba_mismatch(Fake(), np.zeros((4, 1))) == 2
    assert proba_mismatch(Fake(), np.zeros((0, 1))) == 0


def test_search_reports_the_holdout_mismatch():
    state = cls_state(planted.base(rows=600, flip_y=0.3))
    p = run_search(state, ["svm"], 3, 1e6)
    X_hold = state["df"].drop(columns=["target"]).iloc[state["split"][1]]
    assert by_id(p)["svm"]["probaMismatch"] == proba_mismatch(state["models"]["svm"], X_hold)
    assert isinstance(by_id(p)["svm"]["probaMismatch"], int)


# ---------------------------------------------------------------- 3D, explorer


@pytest.mark.parametrize("make", [cls_state, reg_state])
def test_boundary_and_explorer_work(make):
    state = make()
    run_search(state, ["svm"], 3, 1e6)
    b = boundary(state, "svm", 8)
    assert b["modelId"] == "svm"
    e = explain_row(state, "svm", {"__rowId": 3})
    assert e["method"] == "typical_value_swap" and e["contributions"] and e["globalImportance"]


# ---------------------------------------------------------------- export


@onnx_deps
@pytest.mark.parametrize("make", [cls_state, reg_state])
def test_onnx_ships_only_when_parity_passes(make):
    state = make()
    run_search(state, ["svm"], 3, 1e6)
    files, onnx = export.export_bundle(state, "svm")
    names = [n for n, _ in files]
    assert ("model.onnx" in names) == onnx["ok"]
    if onnx["ok"]:
        if state.get("task") == "regression":
            assert onnx["maxAbsDiff"] <= onnx["tolerance"]
        else:
            assert onnx["maxProbaDiff"] <= export.PARITY_PROBA_TOL
    else:
        assert onnx["reason"] and "Error" not in onnx["reason"], onnx["reason"]


@onnx_deps
def test_svc_onnx_with_a_category_column_passes_parity():
    """A category column makes skl2onnx end the probabilities in a float32 Cast under a float64 output;
    `_match_output_cast(onx, 1)` fixes it, and the label follows `predict` like scikit-learn's."""
    df = pd.read_csv(TITANIC)
    state = cls_state(df, "Survived")
    run_search(state, ["svm"], 3, 1e6)
    files, onnx = export.export_bundle(state, "svm")
    assert onnx["ok"], onnx
    doc = json.loads(dict(files)["onnx_inputs.json"])
    assert doc["outputs"]["probabilitiesType"] == "float64"  # SVC's probabilities are float64, and the doc says so


def test_model_card_names_the_support_vectors_and_platt(tmp_path):
    state = cls_state()
    run_search(state, ["svm"], 3, 1e6)
    state["results"]["svm"]["probaMismatch"] = 2
    files, _ = export.export_bundle(state, "svm", check=lambda c: {"ok": False, "reason": "Not checked."})
    card = dict(files)["README.md"].decode()
    assert "support vectors, which are training rows" in card and "Platt" in card and "on 2 of" in card
    meta = json.loads(dict(files)["metadata.json"])
    assert meta["metrics"]["probaMismatch"] == 2 and meta["estimator"] == "SVC"


@pytest.mark.parametrize("make,csv", [(cls_state, "cls.csv"), (reg_state, "reg.csv")])
def test_score_py_check_passes(make, csv, tmp_path):
    state = make()
    run_search(state, ["svm"], 3, 1e6)
    path = tmp_path / csv
    state["df"].to_csv(path, index=False)
    files, _ = export.export_bundle(state, "svm", check=lambda c: {"ok": False, "reason": "Not checked."})
    folder = write(files, tmp_path / "bundle")
    run = subprocess.run([sys.executable, str(folder / "score.py"), "--check", str(path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "OK: this folder works" in run.stdout


# ---------------------------------------------------------------- worker round trip


def test_worker_api_svm_on_both_samples():
    for path, target, task in [("public/samples/penguins.csv", "species", "classification"),
                               ("public/samples/greenhouse-yield.csv", "yield_kg_m2", "regression")]:
        worker_api.load_csv((ROOT / path).read_bytes().decode("utf-8").replace("\r\n", "\n"), target, 42, task)
        worker_api.preflight()
        p = json.loads(worker_api.search(json.dumps(["svm"]), 3, 1e6))
        assert by_id(p)["svm"]["status"] == "done"
        row = json.loads(worker_api.predict_row("svm", json.dumps({"__rowId": 1})))
        assert row["modelId"] == "svm" and row["method"] == "typical_value_swap"
