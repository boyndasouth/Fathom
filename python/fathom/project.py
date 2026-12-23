"""Projections for the 3D data cloud (M4).

`project(state, method, dims=3)` returns a dict that mirrors ProjectPayload in src/worker/protocol.ts,
except that `values` is a float32 numpy array (worker_api sends it as raw bytes, not JSON).

- Display rows: a seeded, stratified sample of at most DISPLAY_MAX_ROWS rows from the whole loaded
  dataset (training and holdout rows), each tagged with its split.
- The shared preprocessor (`preprocess.fitted_preprocessor`: fitted once on the TRAINING split only,
  and also used by every final model) is applied to the display rows.
- "pca": PCA(3) fitted on the transformed training rows. The PCA, the display rows and their PCA
  coordinates are kept in state["projection"] so boundary.py can map 3D grid points back to feature
  space with `inverse_transform`.
- "umap": the transformed feature matrix (reduced to UMAP_MAX_DIMS with PCA when wider), which
  UMAP-js lays out in the browser. UMAP is display only.

M10b, regression (state["task"] == "regression"): the display rows are a seeded sample stratified on
the target's quantile bins (regression.regression_rows), and the payload carries the target values
(`target`, raw float32 bytes like `values`) and their spread (`targetStats`) instead of labels and
classes. PCA and UMAP are the same as for classification. Classification payloads are unchanged.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .preflight import labels
from .preprocess import fitted_preprocessor
from .regression import regression_rows

# At most this many rows are drawn in the cloud (Iris Xe budget; see SPEC §3).
DISPLAY_MAX_ROWS = 20_000
# UMAP input is reduced to at most this many dimensions with PCA first.
UMAP_MAX_DIMS = 50
METHODS = ("pca", "umap")


class ProjectError(Exception):
    """A readable problem with the projection request (worker_api turns it into a FathomError)."""


def display_rows(y: np.ndarray, seed: int, max_rows: int = DISPLAY_MAX_ROWS) -> np.ndarray:
    """Sorted row positions to draw: all rows, or a seeded stratified sample of `max_rows`.

    Every class keeps at least one row (when there are at most `max_rows` classes); the rest of the
    quota is shared in proportion to class size (largest remainder), so a rare class never vanishes.
    """
    n = len(y)
    if n <= max_rows:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    classes, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    exact = counts * (max_rows / n)
    quota = np.floor(exact).astype(int)
    if len(classes) <= max_rows:
        quota = np.maximum(quota, 1)
    quota = np.minimum(quota, counts)
    # Hand out (or take back) the difference one row at a time, deterministically.
    order_up = np.lexsort((np.arange(len(classes)), -(exact - np.floor(exact))))
    order_down = np.lexsort((np.arange(len(classes)), -quota))
    diff = max_rows - int(quota.sum())
    i = 0
    while diff > 0 and i < 10 * len(classes) + max_rows:
        c = order_up[i % len(classes)]
        if quota[c] < counts[c]:
            quota[c] += 1
            diff -= 1
        i += 1
    i = 0
    while diff < 0 and i < 10 * len(classes) + max_rows:
        c = order_down[i % len(classes)]
        if quota[c] > 1:
            quota[c] -= 1
            diff += 1
        i += 1
    picked = []
    for c in range(len(classes)):
        members = np.flatnonzero(inverse == c)
        picked.append(rng.choice(members, size=int(quota[c]), replace=False))
    return np.sort(np.concatenate(picked))


def _json_value(v):
    """One original cell as a JSON-safe value: str, finite number or None."""
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return int(v)
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def original_rows(df: pd.DataFrame, idx: np.ndarray) -> dict[str, list]:
    """The untouched values of the display rows, column by column."""
    sub = df.iloc[idx]
    return {str(c): [_json_value(v) for v in sub[c].tolist()] for c in df.columns}


def is_regression(state: dict) -> bool:
    return state.get("task") == "regression"


def value_labels(y: np.ndarray) -> list[str]:
    """Regression targets as text for projection_code (9 significant digits: float32 exact)."""
    return [f"{float(v):.9g}" for v in y]


def target_stats(y: np.ndarray) -> dict:
    """Min, 2nd percentile, median, 98th percentile and max of the drawn target values."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) == 0:
        return {"min": 0.0, "p2": 0.0, "median": 0.0, "p98": 0.0, "max": 0.0}
    q = np.quantile(y, [0.0, 0.02, 0.5, 0.98, 1.0])
    return {k: round(float(v), 6) for k, v in zip(("min", "p2", "median", "p98", "max"), q)}


def projection_code(values: np.ndarray, labels_: list[str]) -> str:
    """Short code for one projection: its float32 coordinates and labels. boundary.py returns the
    PCA one, so the UI can refuse a boundary that was computed for a different cloud."""
    h = hashlib.sha1(np.ascontiguousarray(values, dtype=np.float32).tobytes())
    h.update("\x1f".join(labels_).encode("utf-8"))
    return h.hexdigest()[:8]


def _fit_prep(state: dict, X_all: pd.DataFrame, train_idx: np.ndarray):
    """The shared preprocessor and the transformed training rows (cached for this state)."""
    prep = fitted_preprocessor(state)
    cached = state.get("projection")
    if cached is not None and cached.get("prep") is prep:
        return prep, cached["Xt_train"]
    Xt_train = np.asarray(prep.transform(X_all.iloc[train_idx]), dtype=np.float64)
    state["projection"] = {"prep": prep, "Xt_train": Xt_train}
    return prep, Xt_train


def project(state: dict, method: str, dims: int = 3) -> dict:
    for key in ("df", "target", "seed", "split", "transformer"):
        if key not in state:
            raise ProjectError("Run the pre-flight checks first, then explore your data.")
    if method not in METHODS:
        raise ProjectError(f'Unknown projection "{method}". Use "pca" or "umap".')
    if int(dims) != 3:
        raise ProjectError("Only 3D projections are supported.")

    df, target, seed = state["df"], state["target"], int(state["seed"])
    train_idx, test_idx = (np.asarray(a) for a in state["split"])
    reg = is_regression(state)
    y_all = df[target].to_numpy(dtype=np.float64) if reg else labels(df[target])
    X_all = df.drop(columns=[target])

    idx = regression_rows(np.arange(len(df)), y_all, seed, DISPLAY_MAX_ROWS) if reg else display_rows(y_all, seed)
    shown = value_labels(y_all[idx]) if reg else [str(v) for v in y_all[idx]]
    is_train = np.zeros(len(df), dtype=bool)
    is_train[train_idx] = True
    split = ["train" if is_train[i] else "holdout" for i in idx]

    prep, Xt_train = _fit_prep(state, X_all, train_idx)
    if Xt_train.shape[1] == 0:
        raise ProjectError("No columns are left to draw after preprocessing (every column was left out).")
    Xt = np.asarray(prep.transform(X_all.iloc[idx]), dtype=np.float64)

    if method == "pca":
        k = min(3, Xt_train.shape[1], Xt_train.shape[0])
        pca = PCA(n_components=k, random_state=seed).fit(Xt_train)
        coords = np.zeros((len(idx), 3), dtype=np.float64)
        coords[:, :k] = pca.transform(Xt)
        evr = [float(v) for v in pca.explained_variance_ratio_] + [0.0] * (3 - k)
        code = projection_code(coords, shown)
        state["projection"].update(pca=pca, components=k, idx=idx, coords=coords, code=code)
        values, width, extra = coords, 3, {"explainedVariance": [round(v, 6) for v in evr]}
    else:
        if Xt_train.shape[1] > UMAP_MAX_DIMS:
            reducer = PCA(n_components=UMAP_MAX_DIMS, random_state=seed).fit(Xt_train)
            Xt = reducer.transform(Xt)
        values, width, extra = Xt, Xt.shape[1], {}
        code = projection_code(Xt, shown)

    # Row ids count data rows of the CSV Python received, from 1 (the header is not counted).
    source = state.get("source_rows")
    row_ids = (np.asarray(source)[idx] + 1) if source is not None else (idx + 1)
    if reg:
        return {
            "task": "regression",
            "method": method,
            "n": int(len(idx)),
            "totalRows": int(len(df)),
            "sampled": bool(len(idx) < len(df)),
            "dims": int(width),
            "values": np.ascontiguousarray(values, dtype=np.float32),
            "projectionCode": code,
            **extra,
            "target": np.ascontiguousarray(y_all[idx], dtype=np.float32),
            "targetName": str(target),
            "targetStats": target_stats(y_all[idx]),
            "split": split,
            "rowIds": [int(r) for r in row_ids],
            "rows": original_rows(df, idx),
        }
    classes = sorted(set(y_all[idx].tolist()))
    return {
        "method": method,
        "n": int(len(idx)),
        "totalRows": int(len(df)),
        "sampled": bool(len(idx) < len(df)),
        "dims": int(width),
        "values": np.ascontiguousarray(values, dtype=np.float32),
        "projectionCode": code,
        **extra,
        "labels": [str(v) for v in y_all[idx]],
        "classes": classes,
        "split": split,
        "rowIds": [int(r) for r in row_ids],
        "rows": original_rows(df, idx),
    }
