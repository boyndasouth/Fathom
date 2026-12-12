import json

import numpy as np
import pandas as pd
import planted
import pytest
from sklearn.datasets import load_wine

from fathom import project as project_mod
from fathom import worker_api
from fathom.preflight import make_holdout_split
from fathom.preprocess import plan_preprocessing
from fathom.project import ProjectError, display_rows, project


def make_state(df, target="target", seed=42):
    transformer, _ = plan_preprocessing(df, target, seed)
    return {"df": df, "target": target, "seed": seed, "split": make_holdout_split(df[target], seed),
            "transformer": transformer}


def wine():
    data = load_wine(as_frame=True)
    df = data.frame.copy()
    df["target"] = df["target"].map(dict(enumerate(data.target_names)))
    return df


def big_imbalanced(n=30_000, seed=0):
    """More rows than the display cap, with one very rare class (3 rows)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                       "c": rng.choice(["x", "y", "z"], size=n)})
    y = np.where(df["a"] + rng.normal(scale=0.5, size=n) > 0, "pos", "neg").astype(object)
    y[[5, 500, 5000]] = "rare"
    df["target"] = y
    return df


# ---------------------------------------------------------------- shapes


@pytest.mark.parametrize("method", ["pca", "umap"])
def test_shapes(method):
    df = planted.base()
    out = project(make_state(df), method)
    n = out["n"]
    assert n == len(df) == out["totalRows"] and out["sampled"] is False
    assert out["values"].dtype == np.float32
    assert out["values"].shape == (n, out["dims"])
    assert len(out["labels"]) == len(out["split"]) == len(out["rowIds"]) == n
    assert set(out["rows"]) == set(df.columns)
    assert all(len(col) == n for col in out["rows"].values())
    assert set(out["split"]) <= {"train", "holdout"}
    assert out["classes"] == sorted(set(out["labels"]))
    if method == "pca":
        assert out["dims"] == 3
        evr = out["explainedVariance"]
        assert len(evr) == 3 and all(0 <= v <= 1 for v in evr) and sum(evr) <= 1 + 1e-6
        assert evr == sorted(evr, reverse=True)
    else:
        assert "explainedVariance" not in out
        assert out["dims"] >= 3


def test_sampled_to_display_cap_and_every_class_kept():
    df = big_imbalanced()
    out = project(make_state(df), "pca")
    assert out["n"] == project_mod.DISPLAY_MAX_ROWS
    assert out["totalRows"] == len(df) and out["sampled"] is True
    assert set(out["labels"]) == {"pos", "neg", "rare"}
    # Both splits are drawn, roughly in the 80/20 proportion.
    holdout_share = out["split"].count("holdout") / out["n"]
    assert 0.15 < holdout_share < 0.25


def test_display_rows_stratified_and_sorted():
    y = np.array(["a"] * 900 + ["b"] * 99 + ["c"] * 1)
    rows = display_rows(y, seed=1, max_rows=100)
    assert len(rows) == 100 and len(set(rows)) == 100
    assert np.all(np.diff(rows) > 0)
    picked = pd.Series(y[rows]).value_counts()
    assert picked["c"] == 1
    assert abs(picked["a"] - 90) <= 1 and abs(picked["b"] - 10) <= 1


def test_umap_input_capped_at_50_dims():
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(400, 70)), columns=[f"f{i}" for i in range(70)])
    df["target"] = np.where(df["f0"] > 0, "a", "b")
    out = project(make_state(df), "umap")
    assert out["dims"] == project_mod.UMAP_MAX_DIMS
    assert out["values"].shape == (400, 50)


# ---------------------------------------------------------------- determinism


@pytest.mark.parametrize("method", ["pca", "umap"])
def test_same_seed_same_output(method):
    df = big_imbalanced()
    a = project(make_state(df, seed=7), method)
    b = project(make_state(df, seed=7), method)
    assert np.array_equal(a.pop("values"), b.pop("values"))
    assert a == b
    c = project(make_state(df, seed=8), method)
    assert c["rowIds"] != a["rowIds"]


# ---------------------------------------------------------------- fitted on training rows only


def test_preprocessor_and_pca_fitted_on_training_rows_only():
    df = wine()
    state = make_state(df)
    project(state, "pca")
    train, test = state["split"]
    prep, pca = state["projection"]["prep"], state["projection"]["pca"]
    X = df.drop(columns=["target"])
    # The scaler's means are the training rows' means, not the whole dataset's.
    scaler = prep.named_transformers_["impute_scale"].named_steps["scale"]
    cols = list(prep.transformers_[0][2])
    assert np.allclose(scaler.mean_, X.iloc[train][cols].mean().to_numpy())
    assert not np.allclose(scaler.mean_, X[cols].mean().to_numpy())
    # PCA's mean is the mean of the transformed training rows (~0 after scaling them).
    Xt_train = prep.transform(X.iloc[train])
    assert np.allclose(pca.mean_, Xt_train.mean(axis=0))
    assert pca.n_samples_ == len(train)


def test_inverse_transform_round_trips_on_full_rank_data():
    rng = np.random.default_rng(11)
    df = pd.DataFrame(rng.normal(size=(500, 3)) @ np.array([[2, 0.5, 0], [0, 1, 0.3], [0, 0, 0.7]]),
                      columns=["a", "b", "c"])
    df["target"] = np.where(df["a"] > 0, "yes", "no")
    state = make_state(df)
    project(state, "pca")
    pca = state["projection"]["pca"]
    Xt = state["projection"]["prep"].transform(df.drop(columns=["target"]))
    assert np.allclose(pca.inverse_transform(pca.transform(Xt)), Xt, atol=1e-8)


def test_fewer_than_three_features_pads_with_zeros():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    df["target"] = np.where(df["a"] > 0, "p", "q")
    out = project(make_state(df), "pca")
    assert out["explainedVariance"][2] == 0
    assert np.all(out["values"][:, 2] == 0)


# ---------------------------------------------------------------- original values


def test_original_values_line_up_with_row_ids():
    df = planted.base()
    df.loc[3, "num_0"] = np.nan
    out = project(make_state(df), "pca")
    for i in range(0, out["n"], 97):
        row = df.iloc[out["rowIds"][i] - 1]
        for col, values in out["rows"].items():
            v = row[col]
            if pd.isna(v):
                assert values[i] is None
            elif isinstance(v, (float, np.floating)):
                assert values[i] == pytest.approx(float(v))
            else:
                assert str(values[i]) == str(v)
        assert out["labels"][i] == str(row["target"])
    assert json.dumps(out["rows"], allow_nan=False)


def test_worker_api_row_ids_count_csv_rows_and_skip_missing_targets():
    csv = "a,b,target\n1,x,yes\n2,y,\n3,x,no\n4,y,yes\n5,x,no\n6,y,yes\n7,x,no\n8,y,yes\n9,x,no\n10,y,yes\n"
    worker_api.load_csv(csv, "target", 42)
    worker_api.preflight()
    meta_json, raw = worker_api.project("pca", 3)
    meta = json.loads(meta_json)
    values = np.frombuffer(raw, dtype=np.float32)
    assert values.shape == (meta["n"] * 3,)
    assert meta["n"] == 9
    # CSV data row 2 has no target and is left out, so the ids skip it.
    assert meta["rowIds"] == [1, 3, 4, 5, 6, 7, 8, 9, 10]
    assert meta["rows"]["a"] == meta["rowIds"]


def test_worker_api_projection_errors_are_readable():
    worker_api.STATE.clear()
    with pytest.raises(worker_api.FathomError, match="pre-flight"):
        worker_api.project("pca", 3)
    df = planted.base()
    with pytest.raises(ProjectError, match="Unknown projection"):
        project(make_state(df), "tsne")
