"""Decision boundaries in the PCA view (M5).

`boundary(state, model_id, grid_size)` returns a dict that mirrors BoundaryPayload in
src/worker/protocol.ts, except that the four arrays are numpy arrays (worker_api sends them as raw
bytes, not JSON).

- The grid: `grid_size`³ cells over the PCA box of the displayed points, plus 5% padding. The box
  uses the same 0.5% trim at each end as the 3D view (src/data/cloud.ts normalizeToUnitCube), so a
  few far outliers can't stretch the grid into empty space. Cell (x, y, z) is at index
  x + g·(y + g·z) (x fastest), and its value is taken at the cell centre.
- Each cell centre goes through `pca.inverse_transform` into the shared preprocessed feature space,
  then through the model's own estimator. This is an APPROXIMATION: a 3D squeeze of the data, so
  the UI says so.
- Points: every displayed row is predicted with the FULL pipeline on its real values (exact).
- Agreement: the share of displayed points where that exact prediction equals the prediction at the
  point's own PCA position after the inverse transform, i.e. how faithful the 3D picture is.

M10b, regression: the same grid and the same inverse PCA, but each cell carries the predicted value
(`cellValue`). `bandEdges` cut values into regression.BANDS bands at the TRAINING target's quantiles
(the UI draws where the band changes). Points get the exact prediction (`pointPred`) and its error
(`pointError` = predicted − actual). Agreement is the share of displayed points whose grid prediction
(at their own PCA position) falls in the same band as the exact prediction; `meanAbsDiff` is the mean
absolute gap between the two, in target units. Classification payloads are unchanged.
"""

from __future__ import annotations

import time

import numpy as np

from .preflight import labels
from .project import ProjectError, is_regression, project
from .regression import band_edges, band_of

GRID_DEFAULT = 20
GRID_MAX = 32
GRID_MIN = 2
# Share of extreme points ignored at each end when sizing the box (same as the 3D view).
BOX_TRIM = 0.005
# Padding added on every side, as a share of the box size on that axis.
BOX_PAD = 0.05
# Cell classes are sent as one byte each.
MAX_CLASSES = 255


def grid_bounds(coords: np.ndarray, trim: float = BOX_TRIM, pad: float = BOX_PAD) -> tuple[np.ndarray, np.ndarray]:
    """Per-axis (min, max) of the PCA box: trimmed range plus padding. A flat axis gets ±0.5."""
    lo = np.quantile(coords, trim, axis=0)
    hi = np.quantile(coords, 1 - trim, axis=0)
    span = hi - lo
    flat = span <= 1e-12
    lo = np.where(flat, lo - 0.5, lo - pad * span)
    hi = np.where(flat, hi + 0.5, hi + pad * span)
    return lo.astype(np.float64), hi.astype(np.float64)


def grid_points(lo: np.ndarray, hi: np.ndarray, g: int) -> np.ndarray:
    """Cell centres, (g³, 3), x fastest."""
    axes = [lo[a] + (np.arange(g) + 0.5) * (hi[a] - lo[a]) / g for a in range(3)]
    zz, yy, xx = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    return np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)


def _class_and_confidence(est, X: np.ndarray, classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Class index (into `classes`) and confidence (top probability; 1 without probabilities)."""
    if hasattr(est, "predict_proba"):
        proba = np.asarray(est.predict_proba(X), dtype=np.float64)
        return proba.argmax(axis=1).astype(np.uint8), proba.max(axis=1).astype(np.float32)
    index = {c: i for i, c in enumerate(classes)}
    pred = [index[str(p)] for p in est.predict(X)]
    return np.asarray(pred, dtype=np.uint8), np.ones(len(pred), dtype=np.float32)


def _class_index(pred, classes: list[str]) -> np.ndarray:
    index = {c: i for i, c in enumerate(classes)}
    return np.asarray([index[str(p)] for p in pred], dtype=np.uint8)


def boundary(state: dict, model_id: str, grid_size: int = GRID_DEFAULT) -> dict:
    t0 = time.perf_counter()
    models = state.get("models") or {}
    if not models:
        raise ProjectError("Train some models first, then look at their boundaries.")
    if model_id not in models:
        raise ProjectError(f'There is no trained model called "{model_id}". Pick one from the leaderboard.')
    g = int(grid_size)
    if not GRID_MIN <= g <= GRID_MAX:
        raise ProjectError(f"The grid size must be between {GRID_MIN} and {GRID_MAX} (got {g}).")

    proj = state.get("projection") or {}
    if "pca" not in proj:
        project(state, "pca")  # same seed and data: the same display rows and PCA as the view
        proj = state["projection"]
    pipe = models[model_id]
    prep, est = pipe.named_steps["prep"], pipe.named_steps["est"]
    if prep is not proj["prep"]:
        raise ProjectError("This model and the 3D view use different preprocessing. Run the checks and training again.")
    if is_regression(state):
        return _regression_surface(state, model_id, pipe, est, proj, g, t0)
    classes = [str(c) for c in est.classes_]
    if len(classes) > MAX_CLASSES:
        raise ProjectError(f"Boundaries can show at most {MAX_CLASSES} classes; this model has {len(classes)}.")

    pca, k, idx, coords = proj["pca"], int(proj["components"]), proj["idx"], proj["coords"]
    lo, hi = grid_bounds(coords)
    cells = grid_points(lo, hi, g)
    cell_class, cell_conf = _class_and_confidence(est, pca.inverse_transform(cells[:, :k]), classes)

    # Point predictions don't depend on the grid: computed once per fitted model and this projection.
    cache = proj.setdefault("points", {})
    hit = cache.get(model_id)
    if hit is not None and hit[0] is pipe:
        point_pred, point_correct, agreement = hit[1:]
    else:
        df, target = state["df"], state["target"]
        rows = df.drop(columns=[target]).iloc[idx]
        actual = labels(df[target])[idx]
        real = np.asarray([str(p) for p in pipe.predict(rows)])
        point_pred = _class_index(real, classes)
        point_correct = (real == actual).astype(np.uint8)
        approx = np.asarray([str(p) for p in est.predict(pca.inverse_transform(coords[:, :k]))])
        agreement = float(np.mean(approx == real))
        cache[model_id] = (pipe, point_pred, point_correct, agreement)

    return {
        "modelId": str(model_id),
        "gridSize": g,
        "projectionCode": proj["code"],
        "bounds": {"min": [float(v) for v in lo], "max": [float(v) for v in hi]},
        "classes": classes,
        "cellClass": cell_class,
        "cellConfidence": cell_conf,
        "pointPred": point_pred,
        "pointCorrect": point_correct,
        "agreement": round(agreement, 6),
        "ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def _regression_surface(state: dict, model_id: str, pipe, est, proj: dict, g: int, t0: float) -> dict:
    """The regression payload (see the module notes)."""
    pca, k, idx, coords = proj["pca"], int(proj["components"]), proj["idx"], proj["coords"]
    lo, hi = grid_bounds(coords)
    cells = grid_points(lo, hi, g)
    cell_value = np.asarray(est.predict(pca.inverse_transform(cells[:, :k])), dtype=np.float64)
    df, target = state["df"], state["target"]
    y = df[target].to_numpy(dtype=np.float64)
    edges = band_edges(y[np.asarray(state["split"][0])])

    cache = proj.setdefault("points", {})
    hit = cache.get(model_id)
    if hit is not None and hit[0] is pipe:
        point_pred, point_error, agreement, mean_abs = hit[1:]
    else:
        real = np.asarray(pipe.predict(df.drop(columns=[target]).iloc[idx]), dtype=np.float64)
        approx = np.asarray(est.predict(pca.inverse_transform(coords[:, :k])), dtype=np.float64)
        point_pred = real
        point_error = real - y[idx]
        agreement = float(np.mean(band_of(approx, edges) == band_of(real, edges))) if len(idx) else 1.0
        mean_abs = float(np.mean(np.abs(approx - real))) if len(idx) else 0.0
        cache[model_id] = (pipe, point_pred, point_error, agreement, mean_abs)

    return {
        "task": "regression",
        "modelId": str(model_id),
        "gridSize": g,
        "projectionCode": proj["code"],
        "bounds": {"min": [float(v) for v in lo], "max": [float(v) for v in hi]},
        "bandEdges": [round(v, 6) for v in edges],
        "cellValue": cell_value.astype(np.float32),
        "pointPred": np.asarray(point_pred, dtype=np.float32),
        "pointError": np.asarray(point_error, dtype=np.float32),
        "agreement": round(agreement, 6),
        "meanAbsDiff": round(mean_abs, 6),
        "ms": round((time.perf_counter() - t0) * 1000, 1),
    }
