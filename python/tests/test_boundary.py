import json

import numpy as np
import pandas as pd
import planted
import pytest
from sklearn.datasets import load_wine

from fathom import worker_api
from fathom.boundary import GRID_MAX, boundary, grid_bounds, grid_points
from fathom.preflight import make_holdout_split
from fathom.preprocess import fitted_preprocessor, plan_preprocessing
from fathom.project import ProjectError, project
from fathom.search import run_search


def trained(df, models=("logreg", "tree"), target="target", seed=42):
    transformer, _ = plan_preprocessing(df, target, seed)
    state = {"df": df, "target": target, "seed": seed, "split": make_holdout_split(df[target], seed),
             "transformer": transformer}
    run_search(state, list(models), 3, 10_000)
    project(state, "pca")
    return state


def wine():
    data = load_wine(as_frame=True)
    df = data.frame.copy()
    df["target"] = df["target"].map(dict(enumerate(data.target_names)))
    return df


def three_d(n=600, seed=0):
    """Data that truly lives in 3 dimensions: PCA(3) loses nothing, so the picture is exact."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    df["target"] = np.where(X[:, 0] + 0.5 * X[:, 1] - X[:, 2] > 0, "yes", "no")
    return df


# ---------------------------------------------------------------- the grid


def test_grid_shape_order_and_bounds():
    state = trained(planted.base())
    out = boundary(state, "logreg", 12)
    g = out["gridSize"]
    assert g == 12
    assert out["cellClass"].shape == (g**3,) and out["cellClass"].dtype == np.uint8
    assert out["cellConfidence"].shape == (g**3,) and out["cellConfidence"].dtype == np.float32
    assert np.all(out["cellClass"] < len(out["classes"]))
    assert np.all((out["cellConfidence"] > 0) & (out["cellConfidence"] <= 1 + 1e-6))
    lo, hi = np.array(out["bounds"]["min"]), np.array(out["bounds"]["max"])
    coords = state["projection"]["coords"]
    # Padded box around the bulk of the displayed points (0.5% trimmed at each end).
    inside = np.all((coords >= lo) & (coords <= hi), axis=1)
    assert inside.mean() >= 0.98
    q_lo, q_hi = np.quantile(coords, 0.005, axis=0), np.quantile(coords, 0.995, axis=0)
    assert np.allclose(lo, q_lo - 0.05 * (q_hi - q_lo)) and np.allclose(hi, q_hi + 0.05 * (q_hi - q_lo))


def test_grid_points_are_cell_centres_x_fastest():
    pts = grid_points(np.array([0.0, 0.0, 0.0]), np.array([4.0, 2.0, 1.0]), 2)
    assert pts.shape == (8, 3)
    assert np.allclose(pts[0], [1.0, 0.5, 0.25])
    assert np.allclose(pts[1], [3.0, 0.5, 0.25])  # x changes first
    assert np.allclose(pts[2], [1.0, 1.5, 0.25])
    assert np.allclose(pts[4], [1.0, 0.5, 0.75])


def test_flat_axis_gets_a_usable_range():
    coords = np.zeros((10, 3))
    coords[:, 0] = np.arange(10)
    lo, hi = grid_bounds(coords)
    assert np.all(hi > lo)


def test_same_seed_same_output():
    a = boundary(trained(planted.base()), "tree", 10)
    b = boundary(trained(planted.base()), "tree", 10)
    for k in ("cellClass", "cellConfidence", "pointPred", "pointCorrect"):
        assert np.array_equal(a[k], b[k])
    assert a["agreement"] == b["agreement"] and a["bounds"] == b["bounds"]
    assert a["projectionCode"] == b["projectionCode"]


# ---------------------------------------------------------------- the shared preprocessor


def test_every_final_model_uses_the_shared_preprocessor():
    df = planted.base()
    state = trained(df, models=("logreg", "tree", "gboost", "forest", "knn"))
    shared = state["fitted_preprocessor"]
    X = df.drop(columns=["target"])
    expected = shared.transform(X)
    assert len(state["models"]) >= 3
    for model in state["models"].values():
        prep = model.named_steps["prep"]
        assert prep is shared
        assert np.array_equal(prep.transform(X), expected)
    assert state["projection"]["prep"] is shared


def test_shared_preprocessor_never_sees_holdout_rows():
    df = wine()
    transformer, _ = plan_preprocessing(df, "target", 42)
    state = {"df": df, "target": "target", "seed": 42, "split": make_holdout_split(df["target"], 42),
             "transformer": transformer}
    prep = fitted_preprocessor(state)
    train, test = state["split"]
    scaler = prep.named_transformers_["impute_scale"].named_steps["scale"]
    cols = list(prep.transformers_[0][2])
    assert scaler.n_samples_seen_ == len(train)
    assert np.allclose(scaler.mean_, df.iloc[train][cols].mean().to_numpy())
    assert not np.allclose(scaler.mean_, df[cols].mean().to_numpy())
    assert fitted_preprocessor(state) is prep  # cached


# ---------------------------------------------------------------- points and agreement


def test_point_predictions_are_the_real_pipeline_on_real_rows():
    df = planted.base()
    state = trained(df)
    out = boundary(state, "tree", 8)
    idx = state["projection"]["idx"]
    real = state["models"]["tree"].predict(df.drop(columns=["target"]).iloc[idx])
    assert [out["classes"][i] for i in out["pointPred"]] == [str(p) for p in real]
    actual = df["target"].astype(str).to_numpy()[idx]
    assert np.array_equal(out["pointCorrect"], (np.asarray([str(p) for p in real]) == actual).astype(np.uint8))
    assert len(out["pointPred"]) == len(idx)


def test_agreement_is_a_share_and_near_one_for_3d_data():
    out = boundary(trained(planted.base()), "logreg", 8)
    assert 0 <= out["agreement"] <= 1
    exact = boundary(trained(three_d()), "logreg", 8)
    assert exact["agreement"] >= 0.99


def test_tree_and_logreg_draw_different_boundaries():
    state = trained(three_d())
    a = boundary(state, "tree", 16)
    b = boundary(state, "logreg", 16)
    assert not np.array_equal(a["cellClass"], b["cellClass"])
    # Logistic regression is confident far from its plane and unsure near it: confidences vary smoothly.
    assert len(np.unique(b["cellConfidence"])) > len(np.unique(a["cellConfidence"]))


def test_baseline_is_one_colour():
    out = boundary(trained(planted.base()), "baseline", 6)
    assert len(np.unique(out["cellClass"])) == 1


# ---------------------------------------------------------------- errors and the worker entry point


def test_readable_errors():
    df = planted.base()
    transformer, _ = plan_preprocessing(df, "target", 42)
    bare = {"df": df, "target": "target", "seed": 42, "split": make_holdout_split(df["target"], 42),
            "transformer": transformer}
    with pytest.raises(ProjectError, match="Train some models"):
        boundary(bare, "tree")
    state = trained(df)
    with pytest.raises(ProjectError, match="no trained model"):
        boundary(state, "svm")
    with pytest.raises(ProjectError, match="between"):
        boundary(state, "tree", GRID_MAX + 1)


def test_boundary_computes_the_pca_projection_if_needed():
    df = planted.base()
    state = trained(df)
    code = state["projection"]["code"]
    del state["projection"]
    assert boundary(state, "tree", 4)["projectionCode"] == code


def test_worker_api_boundary_returns_json_and_bytes():
    df = planted.base()
    worker_api.load_csv(df.to_csv(index=False), "target", 42)
    worker_api.preflight()
    worker_api.search(json.dumps(["tree"]), 3, 10_000)
    pj, _ = worker_api.project("pca", 3)
    meta, cell_class, cell_conf, pred, correct = worker_api.boundary("tree", 5)
    meta = json.loads(meta)
    assert meta["projectionCode"] == json.loads(pj)["projectionCode"]
    assert "cellClass" not in meta and meta["gridSize"] == 5
    assert len(cell_class) == 125 and len(cell_conf) == 125 * 4
    n = json.loads(pj)["n"]
    assert len(pred) == n and len(correct) == n
    with pytest.raises(worker_api.FathomError, match="no trained model"):
        worker_api.boundary("forest", 5)
