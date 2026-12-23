"""Regression helpers (M10a), shared by preflight, search and terrain.

Splits for a number target are stratified on quantile bins of the target, so the holdout, every CV
fold and every row sample see the same spread of values (small, middle and large targets alike).

- `quantile_bins(y)`: up to MAX_BINS equal-count bins (fewer when rows are scarce). Ties are broken by
  row position, so bins are always equal-sized and deterministic.
- `regression_split(y, seed)`: the seeded 80/20 holdout.
- `regression_rows(idx, y_all, seed, max_rows)`: a seeded, binned sample of training rows.
- `regression_folds(y, folds, seed)`: StratifiedKFold on the bins of exactly those rows.

Nothing here touches classification.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

MAX_BINS = 10
# Each bin needs this many rows, so that both a 20% holdout and 5 CV folds can take some of each.
MIN_ROWS_PER_BIN = 10
HOLDOUT_SHARE = 0.2
# How many of the largest holdout errors a ModelResult carries.
MAX_ERRORS = 200
# M10b: holdout rows sent for the predicted-vs-actual scatter (evenly spread over the actual values).
SCATTER_MAX = 2_000
# M10b: the prediction surface cuts predictions into this many bands at the training target's quantiles.
BANDS = 6


class RegressionTargetError(ValueError):
    """The target can't be used for regression; the message is readable as-is."""


def target_values(y: pd.Series) -> np.ndarray:
    """The target as float64. Raises RegressionTargetError if a value isn't a finite number."""
    nums = pd.to_numeric(y, errors="coerce")
    bad = y.notna() & (nums.isna() | ~np.isfinite(nums.astype("float64")))
    if bad.any():
        examples = ", ".join(f'"{v}"' for v in pd.unique(y[bad].astype(str))[:3])
        raise RegressionTargetError(
            f'Regression needs a number in every row of the target, but "{y.name}" has {int(bad.sum()):,} '
            f"value{'s' if int(bad.sum()) != 1 else ''} that aren't numbers (for example {examples}). "
            "Treat it as categories instead, or fix those values.")
    return nums.astype("float64").to_numpy()


def n_bins(n_rows: int, folds: int = 1) -> int:
    """Bins for n rows: up to MAX_BINS, each with at least MIN_ROWS_PER_BIN rows (and `folds` rows)."""
    per_bin = max(MIN_ROWS_PER_BIN, int(folds))
    return int(max(1, min(MAX_BINS, n_rows // per_bin)))


def quantile_bins(y: np.ndarray, bins: int | None = None) -> np.ndarray:
    """Equal-count bin index (0…bins-1) per row, by the rank of y (ties broken by position)."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    b = n_bins(n) if bins is None else int(max(1, min(bins, n)))
    if b <= 1 or n == 0:
        return np.zeros(n, dtype=np.int64)
    rank = np.empty(n, dtype=np.int64)
    rank[np.argsort(y, kind="stable")] = np.arange(n)
    return (rank * b // n).astype(np.int64)


def regression_split(y, seed: int, test_share: float = HOLDOUT_SHARE) -> tuple[np.ndarray, np.ndarray]:
    """Seeded 80/20 split of row positions, stratified on the target's quantile bins."""
    yv = np.asarray(y, dtype=np.float64)
    idx = np.arange(len(yv))
    bins = quantile_bins(yv)
    strat = bins if bins.max(initial=0) > 0 else None
    try:
        train, test = train_test_split(idx, test_size=test_share, random_state=seed, stratify=strat)
    except ValueError:  # too few rows to stratify
        train, test = train_test_split(idx, test_size=test_share, random_state=seed)
    return np.sort(train), np.sort(test)


def regression_rows(rows: np.ndarray, y_all: np.ndarray, seed: int, max_rows: int) -> np.ndarray:
    """All of `rows`, or a seeded sample of `max_rows` of them stratified on their target's bins."""
    rows = np.asarray(rows)
    if len(rows) <= max_rows:
        return np.sort(rows)
    bins = quantile_bins(np.asarray(y_all)[rows])
    try:
        out, _ = train_test_split(rows, train_size=max_rows, random_state=seed, stratify=bins)
    except ValueError:
        out, _ = train_test_split(rows, train_size=max_rows, random_state=seed)
    return np.sort(out)


def fold_count(n_rows: int, wanted: int) -> int:
    """Folds actually used: `wanted`, or fewer so every fold has at least 2 validation rows."""
    return int(min(int(wanted), n_rows // 2))


def regression_folds(y: np.ndarray, folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, valid) positions into `y` for `folds`-fold CV, stratified on y's quantile bins.

    Every bin holds at least `folds` rows, so StratifiedKFold never warns; with too few rows for 2 bins
    it falls back to a plain shuffled KFold."""
    y = np.asarray(y, dtype=np.float64)
    bins = quantile_bins(y, n_bins(len(y), folds))
    if bins.max(initial=0) >= 1:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(y)), bins))
    return list(KFold(n_splits=folds, shuffle=True, random_state=seed).split(np.zeros(len(y))))


# ---------------------------------------------------------------- scores


def reg_scores(model, X, y: np.ndarray) -> dict:
    """R² (1 is perfect, 0 is no better than the average), RMSE and MAE (both in target units)."""
    pred = np.asarray(model.predict(X), dtype=np.float64)
    return scores_from_pred(np.asarray(y, dtype=np.float64), pred)


def scores_from_pred(y: np.ndarray, pred: np.ndarray) -> dict:
    return {"r2": float(r2_score(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mae": float(mean_absolute_error(y, pred))}


def mean_reg_scores(folds: list[dict]) -> dict:
    return {k: float(np.mean([f[k] for f in folds])) for k in ("r2", "rmse", "mae")}


def spread_sample(y: np.ndarray, max_points: int = SCATTER_MAX) -> np.ndarray:
    """Sorted positions of at most `max_points` rows, evenly spaced by the rank of y (no randomness), so
    small, middle and large values all appear. All rows when there are few enough."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    if n <= max_points:
        return np.arange(n)
    order = np.argsort(y, kind="stable")
    picks = np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(np.int64))
    return np.sort(order[picks])


def band_edges(y_train: np.ndarray, bands: int = BANDS) -> list[float]:
    """bands + 1 edges: the training target's min, its quantiles at 1/bands … (bands-1)/bands, and its max."""
    y = np.asarray(y_train, dtype=np.float64)
    if len(y) == 0:
        return [0.0] * (bands + 1)
    qs = np.quantile(y, np.linspace(0, 1, bands + 1))
    return [float(v) for v in qs]


def band_of(values: np.ndarray, edges: list[float]) -> np.ndarray:
    """Band index 0…len(edges)-2 of each value: how many inner edges it is at or above."""
    inner = np.asarray(edges[1:-1], dtype=np.float64)
    return np.searchsorted(inner, np.asarray(values, dtype=np.float64), side="right").astype(np.uint8)


def reg_error_summary(model_id: str, model, X_hold, y_hold: np.ndarray, row_ids: np.ndarray,
                      limit: int = MAX_ERRORS) -> dict:
    """ModelResult.errors for regression: the holdout's largest absolute errors and summary numbers.

    `error` = predicted − actual, so a positive error means the model guessed too high. M10b adds
    `scatter`: at most SCATTER_MAX holdout rows (spread over the actual values) for the
    predicted-vs-actual chart."""
    y = np.asarray(y_hold, dtype=np.float64)
    pred = np.asarray(model.predict(X_hold), dtype=np.float64)
    err = pred - y
    ae = np.abs(err)
    ids = np.asarray(row_ids)
    order = np.lexsort((ids, -ae))[:limit]  # largest |error| first; ties by row id
    largest = [{"rowId": int(ids[k]), "actual": round(float(y[k]), 6), "predicted": round(float(pred[k]), 6),
                "error": round(float(err[k]), 6)} for k in order]
    pick = spread_sample(y)
    scatter = {"rowIds": [int(ids[k]) for k in pick], "actual": [round(float(y[k]), 6) for k in pick],
               "predicted": [round(float(pred[k]), 6) for k in pick]}
    return {"modelId": model_id,
            "mae": round(float(ae.mean()), 6) if len(ae) else 0.0,
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 6) if len(err) else 0.0,
            "medianAbsError": round(float(np.median(ae)), 6) if len(ae) else 0.0,
            "largest": largest,
            "scatter": scatter}
