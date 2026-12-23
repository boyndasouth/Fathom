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

Support vector machine (M11): C × gamma, both log-spaced. gamma's values are multipliers on
scikit-learn's "scale" default (1 / (features × variance of the features), worked out on each fold's
training features, and on the refit's), so they read "× default". For regression C's values are
multipliers on the Cherkassky–Ma C of each fold's training targets (search.svr_params), whose epsilon
is kept. Trials use at most SVM_TERRAIN_MAX_ROWS rows and probability=False (scores come from
`predict`, which is all F1 needs); the tuned model is refitted with probability=True on the SVM's
capped search rows (search.svm_rows), like the SVM on the leaderboard. Its params show the real C
and gamma, plus the multipliers.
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
from . import search as _search
from .search import (SEARCH_MAX_ROWS, SearchError, _mean_scores, _round, is_regression, labels_for,
                     make_estimator, make_regressor, proba_mismatch, score, search_rows, shown_params, svm_rows,
                     svr_params)

# At most this many training rows are used for the terrain's cross-validation.
TERRAIN_MAX_ROWS = 5_000
GRID_MIN, GRID_MAX, GRID_DEFAULT = 4, 6, 6
CV_FOLDS_DEFAULT = 3
# M11: support vector machines tune on at most this many rows (they scale with the square of the rows).
SVM_TERRAIN_MAX_ROWS = 2_000
SVM_FACTORS = [0.1, 0.3, 1, 3, 10, 30]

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
    # M11. gamma (and, for regression, C) are multipliers on a default worked out from the training
    # fold: see svm_trial_params.
    "svm": {
        "fixed": {"probability": False},
        "refit": {"probability": True},
        "refit_note": "Tuned without probabilities (faster); the final model adds them (Platt scaling).",
        "max_rows": SVM_TERRAIN_MAX_ROWS,
        "x": {"name": "C", "values": SVM_FACTORS, "log": True},
        "y": {"name": "gamma", "values": SVM_FACTORS, "log": True},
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


def gamma_scale(X: np.ndarray) -> float:
    """scikit-learn's gamma="scale" for dense features X: 1 / (features × variance), or 1 if X is constant."""
    var = float(np.asarray(X, dtype=np.float64).var())
    return 1.0 / (X.shape[1] * var) if var != 0 else 1.0


def svm_trial_params(axis_params: dict, X_tr: np.ndarray, y_tr: np.ndarray, reg: bool) -> dict:
    """Concrete SVC/SVR settings for one terrain cell on one set of training rows. gamma = factor ×
    "scale"; C = the value itself (classification) or factor × the Cherkassky–Ma C (regression)."""
    out = {"gamma": float(axis_params["gamma"]) * gamma_scale(X_tr)}
    if reg:
        rule = svr_params(y_tr)
        out.update(C=float(axis_params["C"]) * rule["C"], epsilon=rule["epsilon"])
    else:
        out["C"] = float(axis_params["C"])
    return out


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
        raise SearchError("Tuning is offered for the decision tree, gradient boosting, random forest and support "
                          f'vector machine, not "{family}".')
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
        rows = regression_rows(train_idx, y_all, seed, spec.get("max_rows", TERRAIN_MAX_ROWS))
        X, y = X_all.iloc[rows], y_all[rows]
        if len(np.unique(y)) < 2:
            raise SearchError("Every training row has the same target value, so there is nothing to tune.")
        folds = fold_count(len(rows), max(2, int(cv_folds)))
        if folds < 2:
            raise SearchError("Too few training rows to cross-validate. Add rows.")
        splits = regression_folds(y, folds, seed)
    else:
        cap = (spec["max_rows"],) if "max_rows" in spec else ()  # only the SVM has its own cap
        rows = terrain_rows(train_idx, y_all, seed, *cap)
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
    known = base.get_params()  # SVR has no `probability`: settings the estimator lacks are left out
    base.set_params(**{k: v for k, v in spec["fixed"].items() if k in known})
    refit = {k: v for k, v in spec.get("refit", {}).items() if k in known}
    order = trial_order(len(xs), len(ys), seed)
    total = len(order)
    tag = {"task": "regression", "scoreLabel": "R²"} if reg else {}
    on_trial("Tuning: starting", 0.0, {"kind": "terrainStart", "family": family, **tag, "x": x_axis, "y": y_axis,
                                       "total": total, "rows": int(len(rows)), "cvFolds": folds})
    score_fn = reg_scores if reg else score
    key = "r2" if reg else "f1"

    # The final refit uses the main search's rows (≤ 10,000): roughly this many terrain folds of work.
    srows = regression_rows(train_idx, y_all, seed, SEARCH_MAX_ROWS) if reg else search_rows(train_idx, y_all, seed)
    svm = family == "svm"
    if svm:  # the SVM's capped search rows, as on the leaderboard
        srows = svm_rows(srows, y_all, seed, task)
    refit_factor = len(srows) / max(1, len(rows) * (folds - 1) / folds)
    if svm:  # an SVM fit grows with the square of the rows; SVC's Platt scaling adds about 5 more fits
        refit_factor = refit_factor ** 2 * (5 if refit.get("probability") else 1)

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
            fold_est = clone(est).set_params(**svm_trial_params(params, X_tr, y_tr, reg)) if svm else clone(est)
            fitted = fold_est.fit(X_tr, y_tr)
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
        Xs, ys_ = X_all.iloc[srows], y_all[srows]
        Xs_t = np.asarray(shared.transform(Xs))
        if svm:
            est = clone(base).set_params(**refit, **svm_trial_params(best["params"], Xs_t, ys_, reg))
            factors = {"gammaFactor": best["params"]["gamma"], **({"CFactor": best["params"]["C"]} if reg else {})}
            shown = {**shown_params(family, est, task), "maxRows": _search.SVM_MAX_ROWS,
                     **{k: round(float(est.get_params()[k]), 6) for k in ("C", "gamma", "epsilon") if k in est.get_params()
                        and (k != "epsilon" or reg)}, **factors}
        else:
            est = clone(base).set_params(**refit, **best["params"])
            shown = {**shown_params(family, est, task), **best["params"]}
        final = Pipeline([("prep", shared), ("est", est.fit(Xs_t, ys_))])
        X_hold, y_hold = X_all.iloc[test_idx], y_all[test_idx]
        source = state.get("source_rows")
        hold_ids = (np.asarray(source) if source is not None else np.arange(len(df)))[test_idx] + 1
        model_id = f"{family}_tuned"
        state.setdefault("models", {})[model_id] = final
        cv = full_scores[(best["i"], best["j"])]
        note = " ".join(filter(None, [f"Best of {len(trials)} settings tried on the terrain; its CV score is a little optimistic.",
                                      spec.get("refit_note") if refit else None]))
        if reg:
            payload["tuned"] = {
                "task": "regression", "modelId": model_id, "family": family,
                "label": f"{labels_for(task)[family]} (tuned)",
                "params": shown,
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
            "params": shown,
            "status": "done",
            "note": " ".join(filter(None, [f"Best of {len(trials)} settings tried on the terrain; its CV score is a little optimistic.",
                                           spec.get("refit_note")])),
            "cv": _round(cv), "cvF1Std": best["cvF1Std"], "trainF1": best["trainF1"],
            "overfitGap": round(best["trainF1"] - cv["f1"], 6),
            "holdout": _round(score(final, X_hold, y_hold)),
            "errors": error_summary(model_id, final, X_hold, y_hold, hold_ids),
            "fitSeconds": round(best["seconds"] + clock() - m0, 3),
        }
        if svm:
            payload["tuned"]["probaMismatch"] = proba_mismatch(final, X_hold)
        state.setdefault("results", {})[model_id] = payload["tuned"]
    payload["seconds"] = round(clock() - t0, 2)
    return payload

