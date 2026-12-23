"""Neural network trained in TensorFlow.js (M12, family `mlp_tfjs`, opt-in and experimental).

The network trains in the browser, in its own worker (src/worker/tfjs.worker.ts), not in Python. Python's part:

1. `matrices(state, cv_folds, max_rows)`: the same search rows and CV folds as `search.run_search`, preprocessed
   the same way: per fold a clone of the preprocessor fitted on that fold's training rows only, and for the
   final fit the shared preprocessor (`preprocess.fitted_preprocessor`) that every other final model uses.
2. `register_external(state, head, data)`: the trained weights come back. They are loaded into a scikit-learn
   MLPClassifier / MLPRegressor with the same layers (the "shell"), which must reproduce TF.js's predictions
   (`shellMaxDiff`). The shell, behind the shared preprocessor, is stored like any other final model, so the
   3D boundaries, the error explorer, export (pickle, ONNX) and test-a-row work unchanged.

Scores: CV scores come from TF.js's own predictions on each fold's validation rows, computed with the same
metric code as `search.py`. Train and holdout scores come from the shell. "Train" is the final network on
its own training rows (search.py averages each fold model's score on its fold's training rows instead).

TF.js Dense kernels are row-major (inputs, outputs), the same layout as scikit-learn's `coefs_[i]`, so the
weights load without a transpose.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline

from . import search as _search
from .explain import error_summary
from .preflight import labels
from .preprocess import fitted_preprocessor
from .regression import (fold_count, mean_reg_scores, reg_error_summary, reg_scores, regression_folds,
                         regression_rows, scores_from_pred)

FAMILY = "mlp_tfjs"
LABEL = "Neural network (TensorFlow.js, experimental)"
# The network (the same constants as src/data/mlp.ts MLP).
HIDDEN = (64, 32)
ACTIVATION = "relu"
EPOCHS = 40
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
L2 = 1e-4
MAX_ROWS = 10_000
OUT_ACTIVATION = {"binary": "logistic", "multiclass": "softmax", "regression": "identity"}
# The shell must reproduce TF.js within these (probabilities; regression: times the target's std).
PARITY_PROBA = 1e-5
PARITY_REG = 1e-5
PARITY_ROWS = 500
ENGINE_NOTE = "Trained in TensorFlow.js; shown via an identical scikit-learn copy"


class ShellError(Exception):
    """A readable problem with the external model (worker_api turns it into a FathomError)."""


def kind_of(task: str, n_classes: int) -> str:
    if task == "regression":
        return "regression"
    return "binary" if n_classes == 2 else "multiclass"


# ---------------------------------------------------------------- rows and folds (as search.run_search)


def rows_and_folds(state: dict, cv_folds: int, max_rows: int = MAX_ROWS):
    """(rows, y of those rows, splits, task, classes or None): the search's rows and CV folds.

    Mirrors `search.run_search` exactly (same samplers, seeds and fold rules), so the network is compared with
    the other families on the same rows. `max_rows` only matters if it is below the search's 10,000."""
    df, target, seed = state["df"], state["target"], int(state["seed"])
    reg = _search.is_regression(state)
    train_idx = np.asarray(state["split"][0])
    y_all = df[target].to_numpy(dtype=np.float64) if reg else labels(df[target])
    limit = min(int(max_rows), _search.SEARCH_MAX_ROWS)
    if reg:
        rows = regression_rows(train_idx, y_all, seed, limit)
    else:
        rows = _search.search_rows(train_idx, y_all, seed, limit)
    y = y_all[rows]
    if reg:
        folds = fold_count(len(rows), cv_folds)
        if folds < 2:
            raise ShellError(f"Only {len(rows)} training rows: too few to cross-validate.")
        return rows, y, regression_folds(y, folds, seed), "regression", None
    counts = pd.Series(y).value_counts()
    folds = min(int(cv_folds), int(counts.min()))
    if len(counts) < 2 or folds < 2:
        raise ShellError("A class has too few training rows to cross-validate.")
    splits = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    return rows, y, splits, "classification", [str(c) for c in np.unique(y)]


def _f32(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def matrices(state: dict, cv_folds: int, max_rows: int = MAX_ROWS) -> tuple[dict, list[bytes]]:
    """The MatricesPayload head (JSON-ready) and its arrays as float32 bytes, in this order: for each fold
    Xtr, ytr, Xva; then the final X and y. Targets are class indices (into `classes`) or the raw values."""
    for key in ("df", "target", "seed", "split", "transformer"):
        if key not in state:
            raise ShellError("Run the pre-flight checks first, then train models.")
    df, target = state["df"], state["target"]
    rows, y, splits, task, classes = rows_and_folds(state, cv_folds, max_rows)
    X = df.drop(columns=[target]).iloc[rows]
    if classes is not None:
        y_num = np.searchsorted(np.asarray(classes), y).astype(np.float32)
    else:
        y_num = np.asarray(y, dtype=np.float64)
    bufs: list[bytes] = []
    folds = []
    for tr, va in splits:
        prep = clone(state["transformer"]).fit(X.iloc[tr], y[tr])
        Xtr, Xva = _f32(prep.transform(X.iloc[tr])), _f32(prep.transform(X.iloc[va]))
        bufs += [Xtr.tobytes(), _f32(y_num[tr]).tobytes(), Xva.tobytes()]
        folds.append({"nTr": int(len(tr)), "nVa": int(len(va))})
    Xf = _f32(fitted_preprocessor(state).transform(X))
    bufs += [Xf.tobytes(), _f32(y_num).tobytes()]
    head: dict = {"nFeatures": int(Xf.shape[1]), "folds": folds, "final": {"n": int(len(rows))}}
    if task == "regression":
        head.update(task="regression", targetMean=float(np.mean(y_num)), targetStd=float(np.std(y_num)))
    else:
        head["classes"] = classes
    state["mlp_matrices"] = {"rows": rows, "splits": splits, "classes": classes, "task": task,
                             "nFeatures": int(Xf.shape[1])}
    return head, bufs


# ---------------------------------------------------------------- the shell


def build_shell(kernels: list, biases: list, shapes: list, kind: str, X_init, y_init, seed: int):
    """A scikit-learn MLP carrying the given weights. It is first fitted for one step on a few rows (warnings
    silenced) so every fitted attribute exists, then its weights are replaced."""
    cls = MLPRegressor if kind == "regression" else MLPClassifier
    shell = cls(hidden_layer_sizes=HIDDEN, activation=ACTIVATION, alpha=L2, batch_size=BATCH_SIZE,
                learning_rate_init=LEARNING_RATE, max_iter=1, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # one step on a few rows: convergence and batch-size warnings mean nothing here
        shell.fit(X_init, y_init)
    if shell.out_activation_ != OUT_ACTIVATION[kind]:
        raise ShellError(f"The scikit-learn copy ends in {shell.out_activation_}, but the network in TF.js ends in "
                         f"{OUT_ACTIVATION[kind]}.")
    if len(kernels) != len(shell.coefs_) or len(biases) != len(shell.intercepts_):
        raise ShellError("The network from TF.js has a different number of layers than the scikit-learn copy.")
    coefs = []
    for k, s, old in zip(kernels, shapes, shell.coefs_):
        c = np.asarray(k, dtype=np.float64).reshape(int(s[0]), int(s[1]))
        if c.shape != old.shape:
            raise ShellError(f"A layer from TF.js is {c.shape[0]}×{c.shape[1]}, the scikit-learn copy's is "
                             f"{old.shape[0]}×{old.shape[1]}.")
        coefs.append(c)
    inters = [np.asarray(b, dtype=np.float64).ravel() for b in biases]
    if any(i.shape != old.shape for i, old in zip(inters, shell.intercepts_)):
        raise ShellError("A bias from TF.js has the wrong length.")
    shell.coefs_, shell.intercepts_ = coefs, inters
    return shell


def _init_rows(y: np.ndarray, classes) -> np.ndarray:
    """A few row positions for the one-step fit: one per class (so the shell knows every class), or 5 rows."""
    if classes is None:
        return np.arange(min(5, len(y)))
    return np.asarray([int(np.flatnonzero(y == c)[0]) for c in classes])


def shell_output(shell, X, kind: str) -> np.ndarray:
    """What TF.js sends for the same rows: P(second class) for binary, all probabilities (row-major) for
    multiclass, the predicted value for regression."""
    if kind == "regression":
        return np.asarray(shell.predict(X), dtype=np.float64)
    proba = np.asarray(shell.predict_proba(X), dtype=np.float64)
    return proba[:, 1] if kind == "binary" else proba.ravel()


# ---------------------------------------------------------------- scores from TF.js predictions


def proba_matrix(values: np.ndarray, n: int, n_classes: int) -> np.ndarray:
    """TF.js output as an (n, classes) probability matrix: binary sends P(second class) only."""
    v = np.asarray(values, dtype=np.float64)
    if n_classes == 2:
        if v.size != n:
            raise ShellError(f"Expected {n} probabilities from TF.js, got {v.size}.")
        return np.column_stack([1.0 - v, v])
    if v.size != n * n_classes:
        raise ShellError(f"Expected {n}×{n_classes} probabilities from TF.js, got {v.size}.")
    return v.reshape(n, n_classes)


def scores_from_proba(y: np.ndarray, proba: np.ndarray, classes) -> dict:
    """`search.score` for predictions made elsewhere: the class is the most probable one (scikit-learn's MLP
    `predict` does the same: argmax, or P > 0.5 for binary, ties to the first class)."""
    classes = np.asarray(classes)
    pred = classes[np.argmax(proba, axis=1)]
    out = {"accuracy": float(accuracy_score(y, pred)),
           "f1": float(f1_score(y, pred, average="macro", labels=classes, zero_division=0)),
           "rocAuc": None}
    if len(np.unique(y)) < 2:
        return out
    try:
        if len(classes) == 2:
            auc = roc_auc_score(y == classes[1], proba[:, 1])
        else:
            auc = roc_auc_score(y, proba, multi_class="ovr", labels=classes)
        out["rocAuc"] = float(auc) if np.isfinite(auc) else None
    except ValueError:
        pass
    return out


def shown_params(seed: int, backend: str) -> dict:
    return {"hidden_layers": "64, 32", "activation": ACTIVATION, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE, "l2": L2, "backend": str(backend), "maxRows": MAX_ROWS,
            "random_state": int(seed)}


def _unpack(head: dict, data: np.ndarray, splits, classes, kind: str):
    """Split the float32 buffer into kernels, biases, fold predictions and the final network's predictions."""
    shapes = [(int(a), int(b)) for a, b in head["shapes"]]
    sizes = [a * b for a, b in shapes] + [b for _, b in shapes]
    per_row = len(classes) if kind == "multiclass" else 1
    fold_sizes = [len(va) * per_row for _, va in splits]
    n_final = int(head["finalRows"]) * per_row
    expected = sum(sizes) + sum(fold_sizes) + n_final
    if data.size != expected:
        raise ShellError(f"The network from TF.js sent {data.size} numbers; {expected} were expected.")
    parts, at = [], 0
    for s in sizes + fold_sizes + [n_final]:
        parts.append(data[at:at + s])
        at += s
    nl = len(shapes)
    return shapes, parts[:nl], parts[nl:2 * nl], parts[2 * nl:2 * nl + len(splits)], parts[-1]


def register_external(state: dict, head: dict, data) -> dict:
    """Load TF.js's weights into the shell, score it, store it. Returns {"result": ModelResult, "tooGood": ...}.

    `head`: {"modelId", "family", "shapes", "finalRows", "fitSeconds", "params"}; `data`: float32 bytes of the
    kernels, the biases, each fold's validation predictions and the final network's predictions on the first
    `finalRows` search rows, in that order."""
    held = state.get("mlp_matrices")
    if not held or "models" not in state:
        raise ShellError("Train the other models first: the network's data is from an earlier run.")
    if head.get("modelId") != FAMILY or head.get("family") != FAMILY:
        raise ShellError(f'Only the "{FAMILY}" network can be registered this way.')
    df, target, seed = state["df"], state["target"], int(state["seed"])
    rows, splits, classes, task = held["rows"], held["splits"], held["classes"], held["task"]
    reg = task == "regression"
    kind = kind_of(task, 0 if classes is None else len(classes))
    arr = np.frombuffer(bytes(data), dtype=np.float32).astype(np.float64)
    shapes, kernels, biases, fold_preds, final_pred = _unpack(head, arr, splits, classes, kind)

    X_all = df.drop(columns=[target])
    y_all = df[target].to_numpy(dtype=np.float64) if reg else labels(df[target])
    X, y = X_all.iloc[rows], y_all[rows]
    test_idx = np.asarray(state["split"][1])
    X_hold, y_hold = X_all.iloc[test_idx], y_all[test_idx]
    source = state.get("source_rows")
    hold_ids = (np.asarray(source) if source is not None else np.arange(len(df)))[test_idx] + 1

    shared = fitted_preprocessor(state)
    Xt = shared.transform(X)
    init = _init_rows(y, classes)
    shell = build_shell(kernels, biases, shapes, kind, Xt[init], y[init], seed)
    final = Pipeline([("prep", shared), ("est", shell)])

    m = int(head["finalRows"])
    diff = float(np.max(np.abs(shell_output(shell, Xt[:m], kind) - final_pred))) if m else 0.0
    limit = PARITY_REG * max(float(np.std(y)), 1e-12) if reg else PARITY_PROBA
    tag = {"task": "regression"} if reg else {}
    params = {**shown_params(seed, head.get("params", {}).get("backend", "wasm"))}
    result = {**tag, "modelId": FAMILY, "family": FAMILY, "label": LABEL, "params": params,
              "engine": "tfjs", "shellMaxDiff": float(f"{diff:.3g}")}
    if not np.isfinite(diff) or diff > limit:
        result.update(status="failed", note=f"The scikit-learn copy of the network didn't match TensorFlow.js (off by "
                                            f"{diff:.2g}, allowed {limit:.2g}), so it isn't shown.")
        return _finish(state, result)

    fold_scores = []
    for (_, va), p in zip(splits, fold_preds):
        if reg:
            fold_scores.append(scores_from_pred(np.asarray(y[va], dtype=np.float64), p))
        else:
            fold_scores.append(scores_from_proba(y[va], proba_matrix(p, len(va), len(classes)), classes))
    fit_seconds = round(float(head.get("fitSeconds", 0.0)), 3)
    if reg:
        cv = mean_reg_scores(fold_scores)
        tr2 = reg_scores(final, X, y)["r2"]
        result.update(status="done", cv=_search._round(cv),
                      cvRmseStd=round(float(np.std([f["rmse"] for f in fold_scores])), 6),
                      trainR2=round(tr2, 6), overfitGap=round(tr2 - cv["r2"], 6),
                      holdout=_search._round(reg_scores(final, X_hold, y_hold)),
                      errors=reg_error_summary(FAMILY, final, X_hold, y_hold, hold_ids), fitSeconds=fit_seconds)
    else:
        cv = _search._mean_scores(fold_scores)
        tf1 = _search.score(final, X, y)["f1"]
        result.update(status="done", cv=_search._round(cv),
                      cvF1Std=round(float(np.std([f["f1"] for f in fold_scores])), 6),
                      trainF1=round(tf1, 6), overfitGap=round(tf1 - cv["f1"], 6),
                      holdout=_search._round(_search.score(final, X_hold, y_hold)),
                      errors=error_summary(FAMILY, final, X_hold, y_hold, hold_ids), fitSeconds=fit_seconds)
    state["models"][FAMILY] = final
    return _finish(state, result)


def _finish(state: dict, result: dict) -> dict:
    """Keep the result for the export's model card and re-check "too good to be true" with it included."""
    results = {**state.get("results", {}), FAMILY: result}
    state["results"] = results
    ranked = list(results.values())
    findings = state.get("findings", [])
    if result.get("task") == "regression":
        verdict = _search.too_good_regression(_search.rank_results_regression(ranked), findings)
    else:
        verdict = _search.too_good(_search.rank_results(ranked), findings)
    return {"result": result, "tooGood": verdict}
