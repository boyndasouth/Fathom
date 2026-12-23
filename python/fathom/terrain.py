"""Hyperparameter terrain (M6b): cross-validated F1 over a grid of two hyperparameters of one family.

`run_terrain(state, family, grid_size, cv_folds, budget_seconds, on_trial)` returns a TerrainPayload
dict (see src/worker/protocol.ts).

- Rows: a seeded, stratified sample of at most TERRAIN_MAX_ROWS training rows (never the holdout).
- Cross-validation never leaks: the preprocessor is cloned and refitted on each fold's training rows
  (as in search.py), once per fold, and every trial reuses those per-fold features. The final refit
  uses the shared preprocessor (fitted once on the training split only), like every final model.
- Trials run in a seeded, shuffled order so the surface fills evenly, and stop starting once the next
  one (plus the final refit) would pass the time budget; the rest are counted as skipped.
- The best trial (highest CV F1; ties go to the earlier grid position) is refitted on the same
  search rows as the main search, scored on the holdout, and stored as "<family>_tuned" in
  state["models"], so boundaries and the error explorer can use it. Its CV score is the best of N, so
  it is a little optimistic; the UI says so. A family's "refit" settings replace the speed-only
  "fixed" ones for that final model (the forest is tuned with 30 trees and refitted with 50, as the
  default forest on the leaderboard is).

Regression (M10a): the same grids with the regressor classes; the height is CV R² instead of F1,
rows and folds are stratified on target quantile bins, and trials carry
{task: "regression", score, scoreStd, trainScore, scoreLabel: "R²"} instead of cvF1/cvF1Std/trainF1.
Classification trials and payloads are exactly as before M10.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from .explain import error_summary
from .preflight import labels
from .preprocess import fitted_preprocessor
from .regression import (fold_count, mean_reg_scores, reg_error_summary, reg_scores, regression_folds,
                         regression_rows)
from .search import (SEARCH_MAX_ROWS, SearchError, _mean_scores, _round, is_regression, labels_for, make_estimator, make_regressor, score,
                     search_rows, shown_params)

# At most this many training rows are used for the terrain's cross-validation.
TERRAIN_MAX_ROWS = 5_000
GRID_MIN, GRID_MAX, GRID_DEFAULT = 4, 6, 6
CV_FOLDS_DEFAULT = 3

# Two hyperparameters per family (x, then y). Values are checked against sklearn in the tests.
TERRAINS: dict[str, dict] = {
    "tree": {
        "fixed": {},
        "x": {"name": "max_depth", "values": [2, 3, 4, 6, 8, 12], "log": False},
        "y": {"name": "min_samples_leaf", "values": [1, 2, 5, 10, 25, 50], "log": False},
    },
    "gboost": {
        "fixed": {"max_iter": 60, "early_stopping": False},
        "x": {"name": "learning_rate", "values": [0.02, 0.05, 0.1, 0.2, 0.35, 0.5], "log": True},
        "y": {"name": "max_leaf_nodes", "values": [4, 8, 16, 31, 48, 64], "log": False},
    },
    "forest": {
        "fixed": {"n_estimators": 30},
        "refit": {"n_estimators": 50},
        "refit_note": "Tuned with 30 trees, final model uses 50.",
        "x": {"name": "max_depth", "values": [2, 4, 6, 8, 12, 16], "log": False},
        "y": {"name": "max_features", "values": [0.1, 0.2, 0.35, 0.5, 0.75, 1.0], "log": False},
    },
}

OnTrial = Callable[..., None]


def axis_values(values: list, grid_size: int) -> list:
    """`grid_size` evenly spread values from the full list (always keeping both ends)."""
    if grid_size >= len(values):
        return list(values)
    idx = np.unique(np.round(np.linspace(0, len(values) - 1, grid_size)).astype(int))
    return [values[i] for i in idx]


def clamp_grid(grid_size) -> int:
    try:
        g = int(grid_size)
    except (TypeError, ValueError) as e:
        raise SearchError(f"The terrain grid size must be a whole number (got {grid_size!r}).") from e
    return max(GRID_MIN, min(GRID_MAX, g))


def terrain_rows(train_idx: np.ndarray, y_all: np.ndarray, seed: int, max_rows: int = TERRAIN_MAX_ROWS) -> np.ndarray:
    return search_rows(np.asarray(train_idx), y_all, seed, max_rows)


def trial_order(nx: int, ny: int, seed: int) -> list[tuple[int, int]]:
    """Every (i, j) cell once, in a seeded shuffled order."""
    cells = [(i, j) for j in range(ny) for i in range(nx)]
    order = np.random.default_rng(seed).permutation(len(cells))
    return [cells[k] for k in order]


def _num(v):
    return int(v) if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else float(v)


def _noop(*_a, **_k) -> None:
    pass


def fold_features(transformer, X, y: np.ndarray, splits: list) -> list[tuple]:
    """Per fold: (X_train, y_train, X_valid, y_valid) as arrays, with a clone of the UNFITTED
    preprocessor fitted on that fold's training rows only (so validation rows never leak into it)."""
    out = []
    for tr, va in splits:
        prep = clone(transformer).fit(X.iloc[tr])
        out.append((np.asarray(prep.transform(X.iloc[tr]), dtype=np.float64), y[tr],
                    np.asarray(prep.transform(X.iloc[va]), dtype=np.float64), y[va]))
    return out


def run_terrain(state: dict, family: str, grid_size: int = GRID_DEFAULT, cv_folds: int = CV_FOLDS_DEFAULT,
                budget_seconds: float = 90.0, on_trial: OnTrial | None = None,
                clock: Callable[[], float] = time.perf_counter) -> dict:
    """`on_trial(stage, pct, partial=None)`: `partial` is the start message, then one TrialResult each."""
    on_trial = on_trial or _noop
    for key in ("df", "target", "seed", "split", "transformer"):
        if key not in state:
            raise SearchError("Run the pre-flight checks first, then tune a model.")
    if family not in TERRAINS:
        raise SearchError(f'Tuning is offered for the decision tree, gradient boosting and random forest, not "{family}".')
    t0 = clock()
    g = clamp_grid(grid_size)
    spec = TERRAINS[family]
    xs, ys = axis_values(spec["x"]["values"], g), axis_values(spec["y"]["values"], g)
    x_axis = {"name": spec["x"]["name"], "values": [_num(v) for v in xs], "log": bool(spec["x"]["log"])}
    y_axis = {"name": spec["y"]["name"], "values": [_num(v) for v in ys], "log": bool(spec["y"]["log"])}

    df, target, seed = state["df"], state["target"], int(state["seed"])
    reg = is_regression(state)
    task = "regression" if reg else "classification"
    train_idx, test_idx = (np.asarray(a) for a in state["split"])
    y_all = df[target].to_numpy(dtype=np.float64) if reg else labels(df[target])
    X_all = df.drop(columns=[target])
    if reg:
        rows = regression_rows(train_idx, y_all, seed, TERRAIN_MAX_ROWS)
        X, y = X_all.iloc[rows], y_all[rows]
        if len(np.unique(y)) < 2:
            raise SearchError("Every training row has the same target value, so there is nothing to tune.")
        folds = fold_count(len(rows), max(2, int(cv_folds)))
        if folds < 2:
            raise SearchError("Too few training rows to cross-validate. Add rows.")
        splits = regression_folds(y, folds, seed)
    else:
        rows = terrain_rows(train_idx, y_all, seed)
        X, y = X_all.iloc[rows], y_all[rows]
        counts = np.unique(y, return_counts=True)[1]
        if len(counts) < 2:
            raise SearchError("The training rows contain only one class, so there is nothing to tune.")
        folds = min(max(2, int(cv_folds)), int(counts.min()))
        if folds < 2:
            raise SearchError("A class has too few training rows to cross-validate. Merge it with another class or add rows.")
        splits = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y))
    shared = fitted_preprocessor(state)
    folds_data = fold_features(state["transformer"], X, y, splits)

    base = make_regressor(family, seed) if reg else make_estimator(family, seed)
    base.set_params(**spec["fixed"])
    order = trial_order(len(xs), len(ys), seed)
    total = len(order)
    tag = {"task": "regression", "scoreLabel": "R²"} if reg else {}
    on_trial("Tuning: starting", 0.0, {"kind": "terrainStart", "family": family, **tag, "x": x_axis, "y": y_axis,
                                       "total": total, "rows": int(len(rows)), "cvFolds": folds})
    score_fn = reg_scores if reg else score
    key = "r2" if reg else "f1"

    # The final refit uses the main search's rows (≤ 10,000): roughly this many terrain folds of work.
    srows = regression_rows(train_idx, y_all, seed, SEARCH_MAX_ROWS) if reg else search_rows(train_idx, y_all, seed)
    refit_factor = len(srows) / max(1, len(rows) * (folds - 1) / folds)

    trials: list[dict] = []
    full_scores: dict[tuple[int, int], dict] = {}
    spent = 0.0
    for n, (i, j) in enumerate(order):
        elapsed = clock() - t0
        if trials:
            per_trial = spent / len(trials)
            if elapsed + per_trial + per_trial / folds * refit_factor > budget_seconds:
                break
        params = {x_axis["name"]: x_axis["values"][i], y_axis["name"]: y_axis["values"][j]}
        est = clone(base).set_params(**params)
        s0 = clock()
        fold_scores, train_f1 = [], []
        for X_tr, y_tr, X_va, y_va in folds_data:
            fitted = clone(est).fit(X_tr, y_tr)
            fold_scores.append(score_fn(fitted, X_va, y_va))
            train_f1.append(score_fn(fitted, X_tr, y_tr)[key])
        secs = clock() - s0
        spent += secs
        f1s = [f[key] for f in fold_scores]
        if reg:
            trial = {"kind": "trial", "family": family, "task": "regression", "i": int(i), "j": int(j),
                     "params": params, "score": round(float(np.mean(f1s)), 6),
                     "scoreStd": round(float(np.std(f1s)), 6), "trainScore": round(float(np.mean(train_f1)), 6),
                     "scoreLabel": "R²", "seconds": round(secs, 3)}
            full_scores[(i, j)] = {**mean_reg_scores(fold_scores),
                                   "rmseStd": float(np.std([f["rmse"] for f in fold_scores]))}
        else:
            trial = {"kind": "trial", "family": family, "i": int(i), "j": int(j), "params": params,
                     "cvF1": round(float(np.mean(f1s)), 6), "cvF1Std": round(float(np.std(f1s)), 6),
                     "trainF1": round(float(np.mean(train_f1)), 6), "seconds": round(secs, 3)}
            full_scores[(i, j)] = _mean_scores(fold_scores)
        trials.append(trial)
        on_trial(f"Tuning: {len(trials)} of {total} settings", round(100 * len(trials) / total, 1), trial)

    skipped = total - len(trials)
    payload = {"kind": "terrain", "family": family, **tag, "x": x_axis, "y": y_axis, "trials": trials,
               "skipped": int(skipped), "rows": int(len(rows)), "cvFolds": folds}
    best_key = "score" if reg else "cvF1"
    if trials:
        best = max(trials, key=lambda t: (t[best_key], -t["j"], -t["i"]))
        payload["best"] = {"i": best["i"], "j": best["j"]}
        on_trial("Tuning: refitting the best settings", 100.0)
        m0 = clock()
        est = clone(base).set_params(**spec.get("refit", {}), **best["params"])
        Xs, ys_ = X_all.iloc[srows], y_all[srows]
        final = Pipeline([("prep", shared), ("est", est.fit(np.asarray(shared.transform(Xs)), ys_))])
        X_hold, y_hold = X_all.iloc[test_idx], y_all[test_idx]
        source = state.get("source_rows")
        hold_ids = (np.asarray(source) if source is not None else np.arange(len(df)))[test_idx] + 1
        model_id = f"{family}_tuned"
        state.setdefault("models", {})[model_id] = final
        cv = full_scores[(best["i"], best["j"])]
        note = " ".join(filter(None, [f"Best of {len(trials)} settings tried on the terrain; its CV score is a little optimistic.",
                                      spec.get("refit_note")]))
        if reg:
            payload["tuned"] = {
                "task": "regression", "modelId": model_id, "family": family,
                "label": f"{labels_for(task)[family]} (tuned)",
                "params": {**shown_params(family, est, task), **best["params"]},
                "status": "done", "note": note,
                "cv": _round({k: cv[k] for k in ("r2", "rmse", "mae")}), "cvRmseStd": round(cv["rmseStd"], 6),
                "trainR2": best["trainScore"], "overfitGap": round(best["trainScore"] - cv["r2"], 6),
                "holdout": _round(reg_scores(final, X_hold, y_hold)),
                "errors": reg_error_summary(model_id, final, X_hold, y_hold, hold_ids),
                "fitSeconds": round(best["seconds"] + clock() - m0, 3),
            }
            state.setdefault("results", {})[model_id] = payload["tuned"]
            payload["seconds"] = round(clock() - t0, 2)
            return payload
        payload["tuned"] = {
            "modelId": model_id, "family": family, "label": f"{labels_for(task)[family]} (tuned)",
            "params": {**shown_params(family, est), **best["params"]},
            "status": "done",
            "note": " ".join(filter(None, [f"Best of {len(trials)} settings tried on the terrain; its CV score is a little optimistic.",
                                           spec.get("refit_note")])),
            "cv": _round(cv), "cvF1Std": best["cvF1Std"], "trainF1": best["trainF1"],
            "overfitGap": round(best["trainF1"] - cv["f1"], 6),
            "holdout": _round(score(final, X_hold, y_hold)),
            "errors": error_summary(model_id, final, X_hold, y_hold, hold_ids),
            "fitSeconds": round(best["seconds"] + clock() - m0, 3),
        }
        state.setdefault("results", {})[model_id] = payload["tuned"]
    payload["seconds"] = round(clock() - t0, 2)
    return payload

