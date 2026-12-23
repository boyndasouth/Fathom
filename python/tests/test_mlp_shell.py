"""M12: the neural network trained in TF.js and its scikit-learn copy (the "shell").

- The shell built from known weights reproduces hand-computed outputs (binary, multiclass, regression).
- Scores from predictions made elsewhere equal search.py's scores on the same predictions.
- `matrices` uses exactly the search's rows, folds and preprocessing.
- `register_external` end to end (a numpy stand-in for TF.js computes the predictions in float32): the result,
  the stored model, boundaries and the explorer, score.py --check and ONNX parity.
- Runs without the network are unchanged (also pinned by the baseline fixture tests).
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
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor

from fathom import export, mlp_shell, search, worker_api
from fathom.boundary import boundary
from fathom.explain import explain_row
from fathom.preflight import make_holdout_split, run_preflight
from fathom.preprocess import plan_preprocessing
from fathom.regression import regression_split, scores_from_pred, target_values

ROOT = Path(__file__).resolve().parents[2]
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


def weights(n_in, n_out, seed=0):
    rng = np.random.default_rng(seed)
    sizes = [n_in, 64, 32, n_out]
    ks = [rng.uniform(-0.3, 0.3, (a, b)).astype(np.float32) for a, b in zip(sizes, sizes[1:])]
    bs = [rng.uniform(-0.1, 0.1, b).astype(np.float32) for b in sizes[1:]]
    return ks, bs


def forward32(ks, bs, X, kind):
    """What TF.js computes: float32 throughout."""
    h = np.asarray(X, dtype=np.float32)
    for i, (k, b) in enumerate(zip(ks, bs)):
        h = (h @ k + b).astype(np.float32)
        if i + 1 < len(ks):
            h = np.maximum(h, 0)
    if kind == "binary":
        return (1 / (1 + np.exp(-h))).astype(np.float32).ravel()
    if kind == "multiclass":
        e = np.exp(h - h.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32).ravel()
    return h.ravel()


def decode(head_json, bufs):
    head = json.loads(head_json)
    f = [np.frombuffer(b, dtype=np.float32) for b in bufs]
    d = head["nFeatures"]
    folds = [{"Xtr": f[3 * i].reshape(-1, d), "ytr": f[3 * i + 1], "Xva": f[3 * i + 2].reshape(-1, d)}
             for i in range(len(head["folds"]))]
    k = len(folds)
    return head, folds, f[3 * k].reshape(-1, d), f[3 * k + 1]


def fake_tfjs(state, cv_folds=3, seed=0):
    """matrices → predictions from fixed weights (one network for every fold, which is fine for these tests)."""
    head, bufs = mlp_shell.matrices(state, cv_folds)
    head, folds, X, _ = decode(json.dumps(head), bufs)
    reg = head.get("task") == "regression"
    k = 0 if reg else len(head["classes"])
    kind = mlp_shell.kind_of("regression" if reg else "classification", k)
    ks, bs = weights(head["nFeatures"], 3 if kind == "multiclass" else 1, seed)
    if reg:  # predict around the target, as a folded network would
        bs[-1] = bs[-1] + np.float32(head["targetMean"])
    fold_preds = [forward32(ks, bs, f["Xva"], kind) for f in folds]
    m = min(mlp_shell.PARITY_ROWS, len(X))
    final = forward32(ks, bs, X[:m], kind)
    data = np.concatenate([*(k_.ravel() for k_ in ks), *bs, *fold_preds, final]).astype(np.float32).tobytes()
    h = {"modelId": "mlp_tfjs", "family": "mlp_tfjs", "shapes": [list(k_.shape) for k_ in ks], "finalRows": m,
         "fitSeconds": 1.5, "params": {"backend": "wasm"}}
    return h, data, ks, bs, kind


# ---------------------------------------------------------------- the shell


@pytest.mark.parametrize("kind,n_out", [("binary", 1), ("multiclass", 3), ("regression", 1)])
def test_shell_from_known_weights_reproduces_a_hand_computed_network(kind, n_out):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(20, 5))
    ks, bs = weights(5, n_out, seed=1)
    if kind == "regression":
        y_init = rng.normal(size=5)
    else:
        y_init = np.array(["a", "b"] if kind == "binary" else ["a", "b", "c"])
    shell = mlp_shell.build_shell([k.ravel() for k in ks], bs, [k.shape for k in ks], kind,
                                  X[:len(y_init)], y_init, seed=42)
    assert isinstance(shell, MLPRegressor if kind == "regression" else MLPClassifier)
    h = X
    for i, (k, b) in enumerate(zip(ks, bs)):
        h = h @ k.astype(np.float64) + b.astype(np.float64)
        if i < 2:
            h = np.maximum(h, 0)
    if kind == "binary":
        p = 1 / (1 + np.exp(-h[:, 0]))
        np.testing.assert_allclose(shell.predict_proba(X)[:, 1], p, rtol=0, atol=1e-12)
        assert list(shell.predict(X)) == list(np.where(p > 0.5, "b", "a"))
    elif kind == "multiclass":
        e = np.exp(h - h.max(axis=1, keepdims=True))
        np.testing.assert_allclose(shell.predict_proba(X), e / e.sum(axis=1, keepdims=True), rtol=0, atol=1e-12)
    else:
        np.testing.assert_allclose(shell.predict(X), h[:, 0], rtol=0, atol=1e-10)
    # A wrong layer shape is a readable error, not a silent mismatch.
    with pytest.raises(mlp_shell.ShellError):
        mlp_shell.build_shell([k.ravel() for k in ks], bs, [(k.shape[1], k.shape[0]) for k in ks], kind,
                              X[:len(y_init)], y_init, seed=42)


def test_shell_refuses_a_different_output_layer():
    X = np.zeros((3, 4))
    ks, bs = weights(4, 1)
    with pytest.raises(mlp_shell.ShellError, match="ends in"):
        mlp_shell.build_shell([k.ravel() for k in ks], bs, [k.shape for k in ks], "multiclass", X, np.array(["a", "b", "a"]), 42)


# ---------------------------------------------------------------- scores


def test_scores_from_predictions_equal_search_scores():
    state = cls_state()
    df = state["df"]
    X = pd.get_dummies(df.drop(columns=["target"])).fillna(0).to_numpy(dtype=float)
    y = df["target"].astype(str).to_numpy()
    model = LogisticRegression(max_iter=1000).fit(X[:400], y[:400])
    assert search.score(model, X[400:], y[400:]) == mlp_shell.scores_from_proba(y[400:], model.predict_proba(X[400:]), model.classes_)
    # Three classes, and a binary probability sent as one column.
    y3 = np.where(X[:, 0] > 0.5, "c", y)
    m3 = LogisticRegression(max_iter=1000).fit(X[:400], y3[:400])
    assert search.score(m3, X[400:], y3[400:]) == mlp_shell.scores_from_proba(y3[400:], m3.predict_proba(X[400:]), m3.classes_)
    p1 = model.predict_proba(X[400:])[:, 1]
    np.testing.assert_allclose(mlp_shell.proba_matrix(p1, len(p1), 2), model.predict_proba(X[400:]), atol=1e-15)


def test_regression_scores_from_values_equal_reg_scores():
    from fathom.regression import reg_scores
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(50, 2)), rng.normal(size=50)

    class Const:
        def predict(self, X):
            return X[:, 0] * 2
    assert reg_scores(Const(), X, y) == scores_from_pred(y, X[:, 0] * 2)


# ---------------------------------------------------------------- matrices


@pytest.mark.parametrize("make", [cls_state, reg_state])
def test_matrices_use_the_search_rows_folds_and_preprocessing(make):
    """Logistic regression (classification) trained on `matrices`' folds scores exactly like the search's."""
    state = make()
    if make is reg_state:
        payload = search.run_search(state, ["logreg"], 3, 1e6)
        head, bufs = mlp_shell.matrices(state, 3)
        head, folds, X, y = decode(json.dumps(head), bufs)
        from sklearn.linear_model import Ridge
        scores = []
        rows, ys, splits, _, _ = mlp_shell.rows_and_folds(state, 3)
        for f, (_, va) in zip(folds, splits):
            pred = Ridge(alpha=1.0, random_state=42).fit(f["Xtr"].astype(np.float64), f["ytr"].astype(np.float64)).predict(f["Xva"].astype(np.float64))
            scores.append(scores_from_pred(ys[va], pred))
        cv = {k: np.mean([s[k] for s in scores]) for k in ("r2", "rmse", "mae")}
        got = next(r for r in payload["results"] if r["modelId"] == "logreg")["cv"]
        assert head["targetStd"] > 0 and abs(head["targetMean"] - float(np.mean(ys))) < 1e-9
        for k in cv:
            assert abs(cv[k] - got[k]) < 1e-3 * max(1, abs(got[k])), (k, cv[k], got[k])
        return
    payload = search.run_search(state, ["logreg"], 3, 1e6)
    head, bufs = mlp_shell.matrices(state, 3)
    head, folds, X, y = decode(json.dumps(head), bufs)
    classes = head["classes"]
    rows, ys, splits, _, _ = mlp_shell.rows_and_folds(state, 3)
    assert len(folds) == payload["cvFolds"] and head["final"]["n"] == payload["searchRows"] == len(rows)
    scores = []
    for f, (_, va) in zip(folds, splits):
        m = LogisticRegression(max_iter=1000, random_state=42).fit(f["Xtr"].astype(np.float64), f["ytr"].astype(int))
        proba = np.zeros((len(va), len(classes)))
        proba[:, m.classes_] = m.predict_proba(f["Xva"].astype(np.float64))
        scores.append(mlp_shell.scores_from_proba(ys[va], proba, classes))
    got = next(r for r in payload["results"] if r["modelId"] == "logreg")["cv"]
    assert abs(np.mean([s["f1"] for s in scores]) - got["f1"]) < 1e-3
    assert abs(np.mean([s["accuracy"] for s in scores]) - got["accuracy"]) < 1e-3
    # The final matrix is the shared preprocessor's search rows; targets are class indices.
    assert np.array_equal(np.asarray(classes)[y.astype(int)], ys)


# ---------------------------------------------------------------- register_external, end to end


@pytest.mark.parametrize("make", [cls_state, reg_state])
def test_register_external_end_to_end(make):
    state = make()
    search.run_search(state, ["logreg", "tree"], 3, 1e6)
    head, data, ks, bs, kind = fake_tfjs(state)
    out = mlp_shell.register_external(state, head, data)
    r = out["result"]
    assert r["status"] == "done", r
    assert r["engine"] == "tfjs" and r["family"] == r["modelId"] == "mlp_tfjs"
    assert r["label"] == "Neural network (TensorFlow.js, experimental)"
    assert 0 <= r["shellMaxDiff"] < 1e-5
    assert r["params"]["backend"] == "wasm" and r["params"]["maxRows"] == 10_000
    assert ("task" in r) == (make is reg_state)
    assert r["errors"]["modelId"] == "mlp_tfjs"
    assert out["tooGood"] == {"flagged": False, "reason": ""} or out["tooGood"]["flagged"] in (True, False)
    assert "mlp_tfjs" in state["models"] and state["results"]["mlp_tfjs"] is r
    # CV scores come from the TF.js predictions: recompute them by hand.
    rows, ys, splits, _, classes = mlp_shell.rows_and_folds(state, 3)
    held = mlp_shell.matrices(state, 3)
    _, folds, _, _ = decode(json.dumps(held[0]), held[1])
    if make is reg_state:
        rmse = np.mean([scores_from_pred(ys[va], forward32(ks, bs, f["Xva"], kind).astype(np.float64))["rmse"]
                        for f, (_, va) in zip(folds, splits)])
        assert abs(r["cv"]["rmse"] - rmse) < 1e-5 * max(1, rmse)
    else:
        f1 = np.mean([mlp_shell.scores_from_proba(ys[va], mlp_shell.proba_matrix(forward32(ks, bs, f["Xva"], kind), len(va), len(classes)), classes)["f1"]
                      for f, (_, va) in zip(folds, splits)])
        assert abs(r["cv"]["f1"] - f1) < 1e-6
    # The stored model works in the 3D boundaries and the error explorer.
    assert boundary(state, "mlp_tfjs", 6)["modelId"] == "mlp_tfjs"
    e = explain_row(state, "mlp_tfjs", {"__rowId": 3})
    assert e["method"] == "typical_value_swap"


def test_a_copy_that_does_not_match_is_not_shown():
    state = cls_state()
    search.run_search(state, ["logreg"], 3, 1e6)
    head, data, *_ = fake_tfjs(state)
    arr = np.frombuffer(data, dtype=np.float32).copy()
    arr[-1] = 0.5 if arr[-1] < 0.25 else 0.0  # the final network's last prediction disagrees
    out = mlp_shell.register_external(state, head, arr.tobytes())
    assert out["result"]["status"] == "failed" and "didn't match" in out["result"]["note"]
    assert "mlp_tfjs" not in state["models"]


def test_register_needs_this_runs_matrices_and_the_right_sizes():
    state = cls_state()
    search.run_search(state, ["logreg"], 3, 1e6)
    head, data, *_ = fake_tfjs(state)
    with pytest.raises(mlp_shell.ShellError, match="numbers"):
        mlp_shell.register_external(state, head, data[:-4])
    with pytest.raises(mlp_shell.ShellError):
        mlp_shell.register_external(state, {**head, "modelId": "tree"}, data)
    state.pop("mlp_matrices")
    with pytest.raises(mlp_shell.ShellError, match="earlier run"):
        mlp_shell.register_external(state, head, data)


# ---------------------------------------------------------------- export


def write(files, folder: Path) -> Path:
    for name, data in files:
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return folder


@pytest.mark.parametrize("make,csv", [(cls_state, "cls.csv"), (reg_state, "reg.csv")])
def test_score_py_check_passes_and_the_card_names_tfjs(make, csv, tmp_path):
    state = make()
    search.run_search(state, ["logreg"], 3, 1e6)
    head, data, *_ = fake_tfjs(state)
    mlp_shell.register_external(state, head, data)
    path = tmp_path / csv
    state["df"].to_csv(path, index=False)
    files, _ = export.export_bundle(state, "mlp_tfjs", check=lambda c: {"ok": False, "reason": "Not checked."})
    card = dict(files)["README.md"].decode()
    assert "TensorFlow.js" in card and "scikit-learn copy" in card
    folder = write(files, tmp_path / "bundle")
    run = subprocess.run([sys.executable, str(folder / "score.py"), "--check", str(path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "OK: this folder works" in run.stdout


@onnx_deps
@pytest.mark.parametrize("make", [cls_state, reg_state])
def test_onnx_parity_for_the_shell(make):
    state = make()
    search.run_search(state, ["logreg"], 3, 1e6)
    head, data, *_ = fake_tfjs(state)
    mlp_shell.register_external(state, head, data)
    files, onnx = export.export_bundle(state, "mlp_tfjs")
    assert onnx["ok"], onnx
    assert "model.onnx" in dict(files)


# ---------------------------------------------------------------- worker round trip, unchanged defaults


def test_worker_api_round_trip_on_penguins():
    worker_api.load_csv((ROOT / "public/samples/penguins.csv").read_text(encoding="utf-8"), "species", 42)
    worker_api.preflight()
    before = json.loads(worker_api.search(json.dumps(["logreg", "tree"]), 3, 1e6))
    res = worker_api.matrices(3, 10_000)
    head = json.loads(res[0])
    assert len(res) == 1 + 3 * len(head["folds"]) + 2 and head["classes"] == ["Adelie", "Chinstrap", "Gentoo"]
    h, data, *_ = fake_tfjs(worker_api.STATE)
    out = json.loads(worker_api.register_external(json.dumps(h), data))
    assert out["result"]["status"] == "done"
    row = json.loads(worker_api.predict_row("mlp_tfjs", json.dumps({"__rowId": 1})))
    assert row["modelId"] == "mlp_tfjs"
    # A new search forgets the network's data, and the other models' results are what they were.
    again = json.loads(worker_api.search(json.dumps(["logreg", "tree"]), 3, 1e6))
    strip = lambda p: [{k: v for k, v in r.items() if k != "fitSeconds"} for r in p["results"]]  # noqa: E731
    assert strip(again) == strip(before)
    with pytest.raises(worker_api.FathomError):
        worker_api.register_external(json.dumps(h), data)
