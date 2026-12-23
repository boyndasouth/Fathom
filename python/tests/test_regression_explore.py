"""M10b: regression through the 3D cloud, the prediction surface, the error explorer, export and the
regression sample."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import planted
import pytest
from sklearn.inspection import permutation_importance

from fathom import boundary as boundary_mod
from fathom import export, project as project_mod, worker_api
from fathom.boundary import grid_bounds, grid_points
from fathom.explain import explain_row, fmt_amount, global_importance, percentile_of, ridge_contributions
from fathom.preflight import run_preflight
from fathom.preprocess import plan_preprocessing
from fathom.regression import band_edges, band_of, quantile_bins, regression_split, spread_sample, target_values
from fathom.search import run_search

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ["logreg", "tree", "gboost", "forest", "knn"]


def make_state(df, target="target", seed=42):
    df = df.copy()
    df[target] = target_values(df[target])
    transformer, columns = plan_preprocessing(df, target, seed)
    split = regression_split(df[target].to_numpy(), seed)
    return {"df": df, "target": target, "seed": seed, "split": split, "transformer": transformer,
            "columns": columns, "task": "regression",
            "findings": run_preflight(df, target, seed, split=split, task="regression")}


@pytest.fixture(scope="module")
def diabetes_state():
    state = make_state(planted.diabetes())
    run_search(state, FAMILIES, 3, 1e6)
    return state


def dominant(seed=42, rows=600):
    """`main` drives the target; `a` and `b` matter a little; `noise` not at all."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"main": rng.normal(0, 1, rows), "a": rng.normal(0, 1, rows), "b": rng.normal(0, 1, rows),
                       "noise": rng.normal(0, 1, rows)})
    df["target"] = 50 * df["main"] + 3 * df["a"] - 2 * df["b"] + rng.normal(0, 2, rows)
    return df


# ---------------------------------------------------------------- projection


def test_projection_is_deterministic_and_carries_target_values(diabetes_state):
    a = project_mod.project(diabetes_state, "pca")
    b = project_mod.project(make_state(planted.diabetes()), "pca")
    assert a["task"] == "regression" and "labels" not in a and "classes" not in a
    assert np.array_equal(a["values"], b["values"]) and a["projectionCode"] == b["projectionCode"]
    y = diabetes_state["df"]["target"].to_numpy()
    assert np.allclose(a["target"], y.astype(np.float32))  # every row drawn (442 < 20,000)
    st = a["targetStats"]
    assert st["min"] <= st["p2"] <= st["median"] <= st["p98"] <= st["max"]
    assert st["median"] == pytest.approx(float(np.median(y)), abs=1e-6)
    assert a["targetName"] == "target" and len(a["split"]) == a["n"]


def test_projection_samples_rows_stratified_on_target_bins(monkeypatch):
    monkeypatch.setattr(project_mod, "DISPLAY_MAX_ROWS", 300)
    state = make_state(planted.regression_lognormal())
    p = project_mod.project(state, "pca")
    assert p["n"] == 300 and p["sampled"]
    y_all = state["df"]["target"].to_numpy()
    shown = np.asarray(p["target"], dtype=np.float64)
    # Each of the 10 quantile bins of the WHOLE target keeps its share (30 rows each, ±1).
    edges = np.quantile(y_all, np.linspace(0, 1, 11))
    counts = np.histogram(shown, bins=edges)[0]
    assert counts.min() >= 28 and counts.max() <= 32, counts
    again = project_mod.project(make_state(planted.regression_lognormal()), "pca")
    assert again["rowIds"] == p["rowIds"]


# ---------------------------------------------------------------- prediction surface


def test_surface_grid_values_bands_and_agreement(diabetes_state):
    project_mod.project(diabetes_state, "pca")
    for fam in ("logreg", "tree"):
        b = boundary_mod.boundary(diabetes_state, fam, 8)
        proj = diabetes_state["projection"]
        est = diabetes_state["models"][fam].named_steps["est"]
        lo, hi = grid_bounds(proj["coords"])
        cells = grid_points(lo, hi, 8)
        want = est.predict(proj["pca"].inverse_transform(cells[:, : proj["components"]]))
        assert b["task"] == "regression" and b["cellValue"].dtype == np.float32 and len(b["cellValue"]) == 512
        assert np.allclose(b["cellValue"], want.astype(np.float32))
        y_train = diabetes_state["df"]["target"].to_numpy()[diabetes_state["split"][0]]
        assert len(b["bandEdges"]) == 7 and b["bandEdges"] == sorted(b["bandEdges"])
        assert b["bandEdges"] == pytest.approx(list(np.quantile(y_train, np.linspace(0, 1, 7))), abs=1e-5)
        assert 0 <= b["agreement"] <= 1 and b["meanAbsDiff"] >= 0


def test_band_helper():
    edges = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    assert band_of(np.array([-5, 0, 9.99, 10, 25, 59, 60, 99]), edges).tolist() == [0, 0, 0, 1, 2, 5, 5, 5]
    assert band_edges(np.arange(601.0)) == pytest.approx([0, 100, 200, 300, 400, 500, 600])


def test_point_errors_are_pipeline_predictions_minus_actuals(diabetes_state):
    b = boundary_mod.boundary(diabetes_state, "forest", 4)
    proj = diabetes_state["projection"]
    df = diabetes_state["df"]
    rows = df.drop(columns=["target"]).iloc[proj["idx"]]
    pred = diabetes_state["models"]["forest"].predict(rows)
    assert np.allclose(b["pointPred"], pred.astype(np.float32))
    assert np.allclose(b["pointError"], (pred - df["target"].to_numpy()[proj["idx"]]).astype(np.float32), atol=1e-3)


# ---------------------------------------------------------------- error explorer


def test_ridge_contributions_plus_intercept_rebuild_the_prediction(diabetes_state):
    pipe = diabetes_state["models"]["logreg"]
    prep, est = pipe.named_steps["prep"], pipe.named_steps["est"]
    from fathom.explain import feature_owners

    X = diabetes_state["df"].drop(columns=["target"]).iloc[:5]
    for i in range(5):
        xt = np.asarray(prep.transform(X.iloc[[i]]), dtype=np.float64)[0]
        effects, intercept = ridge_contributions(est, xt, feature_owners(prep))
        assert sum(effects.values()) + intercept == pytest.approx(float(pipe.predict(X.iloc[[i]])[0]), abs=1e-8)
    p = explain_row(diabetes_state, "logreg", {"__rowId": 10})
    assert p["task"] == "regression" and p["method"] == "linear_contribution"
    assert isinstance(p["predicted"], float) and isinstance(p["actual"], float)
    assert 0 <= p["percentile"] <= 100
    assert p["neighbourSummary"].startswith("Similar rows have actual values")
    assert all(isinstance(n["actual"], float) for n in p["neighbours"])


def test_swap_ranks_the_planted_dominant_feature_first():
    state = make_state(dominant())
    run_search(state, ["forest"], 3, 1e6)
    p = explain_row(state, "forest", {"__rowId": 1})
    assert p["method"] == "typical_value_swap"
    assert p["contributions"][0]["column"] == "main"


def test_permutation_importance_uses_rmse(diabetes_state):
    out = global_importance(diabetes_state, "gboost")
    df = diabetes_state["df"]
    test_idx = np.asarray(diabetes_state["split"][1])
    res = permutation_importance(diabetes_state["models"]["gboost"], df.drop(columns=["target"]).iloc[test_idx],
                                 df["target"].to_numpy()[test_idx], n_repeats=5, random_state=42,
                                 scoring="neg_root_mean_squared_error")
    want = dict(zip(df.drop(columns=["target"]).columns, res.importances_mean))
    for g in out:
        assert g["mean"] == pytest.approx(want[g["column"]], abs=1e-5)
    assert explain_row(diabetes_state, "gboost", {"__rowId": 3})["importanceLabel"].endswith("(increase in RMSE)")


def test_percentile_and_amount_helpers():
    assert percentile_of(5, np.arange(10)) == 50.0
    assert fmt_amount(152.3) == "152.3" and fmt_amount(12345.6) == "12,346" and fmt_amount(0.012345) == "0.01235"


def test_scatter_sample_spreads_over_the_actual_values():
    y = np.random.default_rng(0).lognormal(size=10_000)
    pick = spread_sample(y, 2000)
    assert len(pick) == 2000 and list(pick) == sorted(pick)
    assert np.bincount(quantile_bins(y)[pick]).tolist() == [200] * 10
    assert list(spread_sample(y[:50], 2000)) == list(range(50))


# ---------------------------------------------------------------- export


def write(files, folder: Path) -> Path:
    for name, data in files:
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return folder


def no_onnx(_candidate):
    return {"ok": False, "reason": "Not checked in this test."}


@pytest.mark.parametrize("family", FAMILIES + ["baseline"])
def test_score_py_check_passes_for_every_family(diabetes_state, family, tmp_path):
    csv = tmp_path / "diabetes.csv"
    planted.diabetes().to_csv(csv, index=False)
    files, onnx = export.export_bundle(diabetes_state, family, check=no_onnx)
    folder = write(files, tmp_path / "bundle")
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["task"] == "regression" and meta["metrics"]["rankedBy"] == "rmse" and "classes" not in meta
    assert set(meta["metrics"]["holdout"]) == {"r2", "rmse", "mae"}
    card = (folder / "README.md").read_text(encoding="utf-8")
    assert "(a number)" in card and "RMSE" in card and "did not transform the target" in card
    run = subprocess.run([sys.executable, str(folder / "score.py"), "--check", str(csv)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "OK: this folder works" in run.stdout
    out = subprocess.run([sys.executable, str(folder / "score.py"), str(csv)], capture_output=True, text=True)
    lines = out.stdout.strip().splitlines()
    assert lines[0] == "prediction" and len(lines) == 443


def test_regression_parity_uses_the_tolerance():
    exp = {"values": [100.0, 200.0, 300.0], "tolerance": 0.01, "roundsBefore": "the trees"}
    ok = export.parity_result_regression(exp, np.array([[100.005], [199.995], [300.0]], dtype=np.float32))
    assert ok["ok"] and ok["maxAbsDiff"] <= 0.01 and ok["tolerance"] == 0.01 and "tiedRowsSkipped" not in ok
    bad = export.parity_result_regression(exp, [100.0, 200.5, 300.0])
    assert not bad["ok"] and bad["maxAbsDiff"] == pytest.approx(0.5)
    assert bad["reason"] == export.rounding_reason(0.5, "the trees")
    assert not export.parity_result_regression(exp, [1.0])["ok"]
    assert not export.parity_result_regression(exp, [np.nan, 200, 300])["ok"]


def test_tolerance_is_a_ten_thousandth_of_the_target_spread(diabetes_state):
    y = diabetes_state["df"]["target"].to_numpy()[diabetes_state["split"][0]]
    assert export.reg_tolerance(diabetes_state) == pytest.approx(1e-4 * y.std())


@pytest.mark.skipif(importlib.util.find_spec("skl2onnx") is None or importlib.util.find_spec("onnxruntime") is None,
                    reason="needs skl2onnx and onnxruntime")
def test_onnx_ships_only_when_parity_passes(diabetes_state):
    for fam in FAMILIES:
        files, onnx = export.export_bundle(diabetes_state, fam)
        names = [n for n, _ in files]
        assert ("model.onnx" in names) == onnx["ok"]
        if onnx["ok"]:
            assert onnx["maxAbsDiff"] <= onnx["tolerance"] and "tiedRowsSkipped" not in onnx
            doc = json.loads(dict(files)["onnx_inputs.json"])
            assert doc["task"] == "regression" and "prediction" in doc["outputs"]
        else:
            assert onnx["reason"]
    # Ridge is plain arithmetic in float64: it always passes.
    assert export.export_bundle(diabetes_state, "logreg")[1]["ok"]


@pytest.mark.skipif(importlib.util.find_spec("skl2onnx") is None or importlib.util.find_spec("onnxruntime") is None,
                    reason="needs skl2onnx and onnxruntime")
def test_knn_onnx_runs_with_a_category_column():
    """A category column makes skl2onnx hand the kNN float32 and cast its targets to float32 while declaring a
    float64 output; onnxruntime then refuses the file. `_match_output_cast` makes the cast float64."""
    df = dominant(rows=400)
    df["kind"] = np.where(df["a"] > 0, "x", "y")
    state = make_state(df)
    run_search(state, ["knn"], 3, 1e6)
    _, onnx = export.export_bundle(state, "knn")
    assert onnx["ok"], onnx
    assert onnx["maxAbsDiff"] <= onnx["tolerance"]


# ---------------------------------------------------------------- worker_api round trip


def test_worker_api_runs_every_regression_stage():
    df = planted.diabetes()
    worker_api.load_csv(df.to_csv(index=False), "target", 42, "regression")
    worker_api.preflight()
    worker_api.search(json.dumps(["logreg", "tree"]), 3, 600)
    head, values, target = worker_api.project("pca", 3)
    p = json.loads(head)
    assert p["task"] == "regression" and len(np.frombuffer(target, np.float32)) == p["n"] == 442
    assert len(np.frombuffer(values, np.float32)) == 3 * p["n"]
    head, cell, pred, err = worker_api.boundary("tree", 6)
    b = json.loads(head)
    assert b["task"] == "regression" and len(np.frombuffer(cell, np.float32)) == 216
    assert len(np.frombuffer(pred, np.float32)) == len(np.frombuffer(err, np.float32)) == 442
    row = json.loads(worker_api.predict_row("tree", json.dumps({"__rowId": 7})))
    assert row["task"] == "regression" and row["rowId"] == 7
    typed = json.loads(worker_api.predict_row("logreg", json.dumps({"age": 50, "sex": 1, "bmi": 30})))
    assert "actual" not in typed and isinstance(typed["predicted"], float)
    json.loads(worker_api.export_prepare("logreg")[0])  # converter missing on a bare desktop is fine
    out = worker_api.export_finish("logreg", json.dumps({"ok": False, "reason": "Not checked."}))
    assert json.loads(out[0])["onnx"] == {"ok": False, "reason": "Not checked."}


# ---------------------------------------------------------------- the regression sample


def load_sample_script():
    spec = importlib.util.spec_from_file_location("make_greenhouse_sample", ROOT / "scripts" / "make_greenhouse_sample.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sample_script_is_deterministic_and_matches_the_shipped_file():
    mod = load_sample_script()
    a, b = mod.make(), mod.make()
    assert a == b and len(a) == mod.ROWS + 1 and a[0] == mod.HEADER
    shipped = (ROOT / "public" / "samples" / "greenhouse-yield.csv").read_text(encoding="utf-8").splitlines()
    assert shipped == a


def test_sample_raises_no_high_finding_and_is_learnable():
    df = pd.read_csv(ROOT / "public" / "samples" / "greenhouse-yield.csv")
    target = "yield_kg_m2"
    split = regression_split(df[target].to_numpy(), 42)
    findings = run_preflight(df, target, 42, split=split, task="regression")
    assert not [f for f in findings if f["severity"] == "high"], findings
    state = make_state(df, target)
    res = run_search(state, ["logreg", "gboost"], 3, 1e6)
    best = res["results"][0]
    assert best["cv"]["r2"] > 0.2 and not res["tooGood"]["flagged"]
