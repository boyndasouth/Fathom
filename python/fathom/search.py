"""Model search: compare model families with stratified cross-validation, within a time budget.

`run_search(state, models, cv_folds, budget_seconds, on_progress)` returns a SearchPayload dict
(see src/worker/protocol.ts). For cross-validation every model is a Pipeline(preprocessor, estimator),
cloned for each fold, so preprocessing is fitted on training folds only. The final refit of each model
is Pipeline([("prep", shared), ("est", estimator)]), where `shared` is the preprocessor fitted once on
the whole training split (`preprocess.fitted_preprocessor`), the same one the PCA view uses (M5).
The holdout split is never used to fit anything. Every finished model also carries `errors`
(explain.error_summary: holdout confusion matrix and mistakes), so the error explorer works without
the decision boundaries.

Regression (M10a, state["task"] == "regression"): the same families map to regressors, the rows and
folds are stratified on target quantile bins (regression.py), models are scored by R², RMSE and MAE,
ranked by CV RMSE (lowest first), and `errors` holds the holdout's largest absolute errors. Results
and the payload then carry `task: "regression"`; classification output has no `task` field and is
exactly as before M10.

Support vector machines (M11, `svm`, opt-in): SVC(kernel="rbf", probability=True) or SVR(kernel="rbf").
They scale roughly with the square of the row count, so they cross-validate and fit on a seeded,
stratified (target-binned for regression) sample of at most SVM_MAX_ROWS of the search rows
(`svm_rows`); with fewer search rows they use exactly the same rows and folds as every other family.
SVR's C and epsilon follow the Cherkassky–Ma rule (`svr_params`), computed from the training targets of
each fold (and of all capped rows for the final fit), never from validation or holdout rows. SVC's
labels come from `predict` and its probabilities from libsvm's Platt scaling, which can disagree: the
result counts the holdout rows where they do (`probaMismatch`). Results without SVM are unchanged.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .explain import error_summary
from .preflight import labels
from .preprocess import fitted_preprocessor
from .regression import (fold_count, mean_reg_scores, reg_error_summary, reg_scores, regression_folds,
                         regression_rows)

# At most this many training rows are used for the search (one seeded, stratified sample).
SEARCH_MAX_ROWS = 10_000
# An overfit badge is shown above this train-minus-CV F1 gap (the UI uses the same number).
OVERFIT_GAP = 0.10
# "Too good to be true" thresholds, checked on cross-validation scores.
# - F1 (macro) treats every class equally, so it is the main signal.
# - Accuracy only counts when the baseline is low: on a 99:1 dataset guessing the common class
#   already scores 0.99.
# - ROC-AUC is NOT used alone: honest, easy datasets reach it (wine: 1.000, breast_cancer: 0.996).
TOO_GOOD_F1 = 0.99
TOO_GOOD_ACCURACY = 0.99
TOO_GOOD_BASELINE_MAX = 0.90
# With a leakage finding: flag when the best model beats the baseline's holdout F1 by this much.
LEAK_HOLDOUT_GAIN = 0.30
# Regression (M10a): too good when CV R² reaches this, or with a leakage finding when the best
# holdout R² reaches LEAK_HOLDOUT_R2. The overfit badge uses the same OVERFIT_GAP, on R².
TOO_GOOD_R2 = 0.99
LEAK_HOLDOUT_R2 = 0.90
# M11: support vector machines train on at most this many search rows (the UI shows the cap).
SVM_MAX_ROWS = 5_000

# Run order: cheapest first. `svm` (M11) is opt-in and runs last. `mlp_tfjs` (M12) trains in TF.js, not here.
FAMILY_ORDER = ["baseline", "logreg", "tree", "gboost", "forest", "knn", "svm"]
OFFERED = set(FAMILY_ORDER) - {"baseline"}
LABELS = {
    "baseline": "Baseline (always guesses the most common class)",
    "logreg": "Logistic regression",
    "tree": "Decision tree",
    "gboost": "Gradient boosting",
    "forest": "Random forest",
    "knn": "Nearest neighbours",
    "svm": "Support vector machine (RBF)",
}
REG_LABELS = {
    "baseline": "Baseline (always guesses the average)",
    "logreg": "Linear regression (ridge)",
    "tree": "Decision tree",
    "gboost": "Gradient boosting",
    "forest": "Random forest",
    "knn": "Nearest neighbours",
    "svm": "Support vector machine (RBF)",
}
NOT_OFFERED = {
    "mlp_tfjs": "The neural network trains in TensorFlow.js, not in this search (the app runs it after the other models).",
}

Progress = Callable[..., None]


class SearchError(Exception):
    """A readable problem with the search request (worker_api turns it into a FathomError)."""


def is_regression(state: dict) -> bool:
    return state.get("task", "classification") == "regression"


def labels_for(task: str) -> dict:
    return REG_LABELS if task == "regression" else LABELS


def make_regressor(family: str, seed: int):
    """The regression estimator for one family (M10a). Seeded where the class supports it."""
    if family == "baseline":
        return DummyRegressor(strategy="mean")
    if family == "logreg":
        return Ridge(alpha=1.0, random_state=seed)
    if family == "tree":
        return DecisionTreeRegressor(max_depth=8, random_state=seed)
    if family == "gboost":
        return HistGradientBoostingRegressor(early_stopping=False, max_iter=100, random_state=seed)
    if family == "forest":
        return RandomForestRegressor(n_estimators=50, max_depth=12, random_state=seed)
    if family == "knn":
        return KNeighborsRegressor(n_neighbors=15)
    if family == "svm":  # C and epsilon are set from the training targets before each fit (svr_params)
        return SVR(kernel="rbf", gamma="scale")
    raise SearchError(f'Unknown model family "{family}".')


def make_estimator(family: str, seed: int, task: str = "classification"):
    """The estimator for one family, with Fathom's defaults. Every one is seeded; none uses n_jobs."""
    if task == "regression":
        return make_regressor(family, seed)
    if family == "baseline":
        return DummyClassifier(strategy="most_frequent", random_state=seed)
    if family == "logreg":
        return LogisticRegression(max_iter=1000, random_state=seed)
    if family == "tree":
        return DecisionTreeClassifier(max_depth=8, random_state=seed)
    if family == "gboost":
        return HistGradientBoostingClassifier(early_stopping=False, max_iter=100, random_state=seed)
    if family == "forest":
        return RandomForestClassifier(n_estimators=50, max_depth=12, random_state=seed)
    if family == "knn":
        return KNeighborsClassifier(n_neighbors=15)
    if family == "svm":
        return SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=seed)
    raise SearchError(f'Unknown model family "{family}".')


_SHOWN_PARAMS = {
    "baseline": ["strategy"],
    "logreg": ["C", "max_iter"],
    "tree": ["max_depth", "min_samples_leaf"],
    "gboost": ["max_iter", "learning_rate", "max_depth", "early_stopping"],
    "forest": ["n_estimators", "max_depth"],
    "knn": ["n_neighbors", "weights"],
    "svm": ["kernel", "C", "gamma", "probability"],
}


_SHOWN_PARAMS_REG = {**_SHOWN_PARAMS, "logreg": ["alpha"], "svm": ["kernel", "C", "epsilon", "gamma"]}


def svr_params(y_train) -> dict:
    """SVR's C and epsilon from the training targets only (Cherkassky & Ma, 2004):
    C = max(|mean + 3·std|, |mean − 3·std|), epsilon = 0.1 × std. Fixed rules, no tuning."""
    y = np.asarray(y_train, dtype=np.float64)
    mean, std = float(y.mean()), float(y.std())
    c = max(abs(mean + 3 * std), abs(mean - 3 * std))
    return {"C": c if c > 0 else 1.0, "epsilon": 0.1 * std}


def fit_params(family: str, task: str, y_train) -> dict:
    """Settings that depend on the training targets, set on the estimator right before it is fitted."""
    return svr_params(y_train) if family == "svm" and task == "regression" else {}


def svm_rows(rows: np.ndarray, y_all: np.ndarray, seed: int, task: str, max_rows: int | None = None) -> np.ndarray:
    """The rows (positions into the data) an SVM trains on: all of `rows`, or a seeded sample of
    `max_rows` (default SVM_MAX_ROWS) of them, stratified on the class (classification) or the target's
    bins (regression)."""
    max_rows = SVM_MAX_ROWS if max_rows is None else max_rows
    if task == "regression":
        return regression_rows(np.asarray(rows), y_all, seed, max_rows)
    return search_rows(np.asarray(rows), y_all, seed, max_rows)


def proba_mismatch(model, X, classes=None) -> int:
    """Rows where `predict` differs from the class with the highest probability (SVC: Platt scaling)."""
    if len(X) == 0:
        return 0
    classes = np.asarray(model.classes_ if classes is None else classes)
    pred = np.asarray(model.predict(X))
    top = classes[np.asarray(model.predict_proba(X)).argmax(axis=1)]
    return int(np.sum(pred != top))


def shown_params(family: str, estimator, task: str = "classification") -> dict:
    p = estimator.get_params()
    out = {k: p[k] for k in (_SHOWN_PARAMS_REG if task == "regression" else _SHOWN_PARAMS)[family]}
    if "random_state" in p:
        out["random_state"] = p["random_state"]
    return {k: (v if isinstance(v, (bool, int, float, str)) or v is None else str(v)) for k, v in out.items()}


# ---------------------------------------------------------------- rows


def search_rows(train_idx: np.ndarray, y_all: np.ndarray, seed: int, max_rows: int = SEARCH_MAX_ROWS) -> np.ndarray:
    """Row positions used for the search: all training rows, or a seeded stratified sample of them."""
    if len(train_idx) <= max_rows:
        return np.sort(train_idx)
    try:
        rows, _ = train_test_split(train_idx, train_size=max_rows, random_state=seed, stratify=y_all[train_idx])
    except ValueError:
        rows, _ = train_test_split(train_idx, train_size=max_rows, random_state=seed)
    return np.sort(rows)


# ---------------------------------------------------------------- scoring


def score(model, X: pd.DataFrame, y: np.ndarray) -> dict:
    """accuracy, F1 (macro) and ROC-AUC (binary, or one-vs-rest for multiclass; None if not possible)."""
    pred = model.predict(X)
    classes = model.classes_
    out = {"accuracy": float(accuracy_score(y, pred)),
           "f1": float(f1_score(y, pred, average="macro", labels=classes, zero_division=0)),
           "rocAuc": None}
    if len(np.unique(y)) < 2 or not hasattr(model, "predict_proba"):
        return out
    try:
        proba = model.predict_proba(X)
        if len(classes) == 2:
            auc = roc_auc_score(y == classes[1], proba[:, 1])
        else:
            auc = roc_auc_score(y, proba, multi_class="ovr", labels=classes)
        out["rocAuc"] = float(auc) if np.isfinite(auc) else None
    except ValueError:  # e.g. a class missing from these rows
        pass
    return out


def _mean_scores(folds: list[dict]) -> dict:
    aucs = [f["rocAuc"] for f in folds]
    return {"accuracy": float(np.mean([f["accuracy"] for f in folds])),
            "f1": float(np.mean([f["f1"] for f in folds])),
            "rocAuc": None if any(a is None for a in aucs) else float(np.mean(aucs))}


def _round(scores: dict) -> dict:
    return {k: (None if v is None else round(v, 6)) for k, v in scores.items()}


# ---------------------------------------------------------------- ranking and the too-good check


def rank_results(results: list[dict]) -> list[dict]:
    """Finished models by CV F1 (macro), best first; ties keep family order. Skipped/failed go last."""
    order = {f: i for i, f in enumerate(FAMILY_ORDER)}
    done = [r for r in results if r["status"] == "done"]
    rest = [r for r in results if r["status"] != "done"]
    done.sort(key=lambda r: (-r["cv"]["f1"], order.get(r["family"], 99)))
    rest.sort(key=lambda r: order.get(r["family"], 99))
    return done + rest


def rank_results_regression(results: list[dict]) -> list[dict]:
    """Finished models by CV RMSE, lowest first; ties keep family order. Skipped/failed go last."""
    order = {f: i for i, f in enumerate(FAMILY_ORDER)}
    done = [r for r in results if r["status"] == "done"]
    rest = [r for r in results if r["status"] != "done"]
    done.sort(key=lambda r: (r["cv"]["rmse"], order.get(r["family"], 99)))
    rest.sort(key=lambda r: order.get(r["family"], 99))
    return done + rest


def too_good_regression(results: list[dict], findings: list[dict]) -> dict:
    """Regression's "too good to be true": CV R² ≥ 0.99, or a leakage finding with holdout R² ≥ 0.90."""
    models = [r for r in results if r["status"] == "done" and r["family"] != "baseline"]
    leak = next((f for f in findings if f["check"] == "leakage"), None)
    related = {"relatedFinding": leak["title"]} if leak else {}
    leak_hint = (f' The pre-flight checks already found a likely cause: {leak["title"]}.' if leak else
                 " The pre-flight checks found no leaking column, so also look for duplicate rows or a "
                 "column that is only known after the outcome.")
    for r in models:
        if r["cv"]["r2"] >= TOO_GOOD_R2:
            return {"flagged": True,
                    "reason": f"{r['label']} explains {100 * r['cv']['r2']:.1f}% of the variation in the target "
                              f"(R² {r['cv']['r2']:.3f}) in cross-validation: its guesses are almost exactly right. "
                              "Real-world numbers are rarely this easy to predict; usually some column gives the "
                              "answer away." + leak_hint,
                    **related}
    if leak:
        best = max((r for r in models if r.get("holdout")), key=lambda r: r["holdout"]["r2"], default=None)
        if best and best["holdout"]["r2"] >= LEAK_HOLDOUT_R2:
            return {"flagged": True,
                    "reason": f"{best['label']} explains {100 * best['holdout']['r2']:.0f}% of the variation on the "
                              f"test rows (R² {best['holdout']['r2']:.2f}), and the pre-flight checks found a column "
                              f"that may give the answer away: {leak['title']}. The score may come from that "
                              "column rather than from real patterns.",
                    **related}
    return {"flagged": False, "reason": ""}


def too_good(results: list[dict], findings: list[dict]) -> dict:
    done = {r["modelId"]: r for r in results if r["status"] == "done"}
    base = done.get("baseline")
    models = [r for r in done.values() if r["family"] != "baseline"]
    leak = next((f for f in findings if f["check"] == "leakage"), None)
    related = {"relatedFinding": leak["title"]} if leak else {}
    leak_hint = (f' The pre-flight checks already found a likely cause: {leak["title"]}.' if leak else
                 " The pre-flight checks found no leaking column, so also look for duplicate rows or a "
                 "column that is only known after the outcome.")

    base_acc = base["cv"]["accuracy"] if base else 0.0
    for r in models:
        cv = r["cv"]
        why = None
        if cv["f1"] >= TOO_GOOD_F1:
            why = f"an F1 score of {cv['f1']:.3f}"
        elif cv["accuracy"] >= TOO_GOOD_ACCURACY and base_acc < TOO_GOOD_BASELINE_MAX:
            why = f"{100 * cv['accuracy']:.1f}% accuracy"
        if why:
            return {"flagged": True,
                    "reason": f"{r['label']} gets {why} in cross-validation. Real-world data is rarely this easy "
                              "to predict; usually some column gives the answer away." + leak_hint,
                    **related}

    if leak and base and base.get("holdout"):
        best = max((r for r in models if r.get("holdout")), key=lambda r: r["holdout"]["f1"], default=None)
        if best and best["holdout"]["f1"] - base["holdout"]["f1"] >= LEAK_HOLDOUT_GAIN:
            return {"flagged": True,
                    "reason": f"{best['label']} scores far above the baseline on the test rows (F1 "
                              f"{best['holdout']['f1']:.2f} vs {base['holdout']['f1']:.2f}), and the pre-flight "
                              f"checks found a column that may give the answer away: {leak['title']}. "
                              "The score may come from that column rather than from real patterns.",
                    **related}
    return {"flagged": False, "reason": ""}


# ---------------------------------------------------------------- the search


def _svm_splits(y: np.ndarray, folds: int, seed: int, reg: bool) -> list:
    """CV folds over the SVM's capped rows: as many as the search uses, or fewer if a class is too small."""
    if reg:
        return regression_folds(y, fold_count(len(y), folds), seed)
    n = min(folds, int(pd.Series(y).value_counts().min()))
    if n < 2:
        return []
    return list(StratifiedKFold(n_splits=n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def _noop(*_args, **_kwargs) -> None:
    pass


def run_search(state: dict, models: list[str], cv_folds: int, budget_seconds: float,
               on_progress: Progress | None = None, clock: Callable[[], float] = time.perf_counter) -> dict:
    """Run the search. `on_progress(stage, pct, partial=None)`; `partial` is one finished ModelResult."""
    on_progress = on_progress or _noop
    for key in ("df", "target", "seed", "split", "transformer"):
        if key not in state:
            raise SearchError("Run the pre-flight checks first, then train models.")
    cv_folds = int(cv_folds)
    if cv_folds < 2:
        raise SearchError("Cross-validation needs at least 2 folds.")
    t0 = clock()
    df, target, seed = state["df"], state["target"], int(state["seed"])
    reg = is_regression(state)
    task = "regression" if reg else "classification"
    names = labels_for(task)
    train_idx, test_idx = state["split"]
    y_all = df[target].to_numpy(dtype=np.float64) if reg else labels(df[target])
    X_all = df.drop(columns=[target])

    if reg:
        rows = regression_rows(np.asarray(train_idx), y_all, seed, SEARCH_MAX_ROWS)
    else:
        rows = search_rows(np.asarray(train_idx), y_all, seed)
    X, y = X_all.iloc[rows], y_all[rows]
    X_hold, y_hold = X_all.iloc[np.asarray(test_idx)], y_all[np.asarray(test_idx)]
    source = state.get("source_rows")
    hold_ids = (np.asarray(source) if source is not None else np.arange(len(df)))[np.asarray(test_idx)] + 1

    if reg:
        if len(np.unique(y)) < 2:
            raise SearchError("Every training row has the same target value, so there is nothing to learn.")
        folds_used = fold_count(len(rows), cv_folds)
        if folds_used < 2:
            raise SearchError(f"Only {len(rows)} training rows: too few to cross-validate. Add rows.")
        splits = regression_folds(y, folds_used, seed)
    else:
        counts = pd.Series(y).value_counts()
        if len(counts) < 2:
            raise SearchError("The training rows contain only one class, so there is nothing to compare.")
        folds_used = min(cv_folds, int(counts.min()))
        if folds_used < 2:
            raise SearchError(f'Class "{counts.idxmin()}" has only {int(counts.min())} training row, too few to '
                              "cross-validate. Merge it with another class or add rows.")
        splitter = StratifiedKFold(n_splits=folds_used, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y))
    shared = fitted_preprocessor(state)
    Xt = shared.transform(X)  # search rows in the shared feature space, for every final refit

    requested = list(dict.fromkeys(models))
    bad = [m for m in requested if m not in OFFERED and m not in NOT_OFFERED]
    if bad:
        raise SearchError(f'Unknown model family "{bad[0]}".')
    families = ["baseline"] + [f for f in FAMILY_ORDER if f in requested and f in OFFERED]
    unknown = [m for m in requested if m in NOT_OFFERED]
    units_total = len(families) * (folds_used + 1)
    units_done = 0
    results: list[dict] = []
    state["models"] = {}

    def emit(stage: str, partial: dict | None = None) -> None:
        on_progress(stage, round(100 * units_done / units_total, 1), partial)

    score_fn = reg_scores if reg else score
    train_key = "r2" if reg else "f1"
    tag = {"task": "regression"} if reg else {}  # classification results stay exactly as before M10

    for family in families:
        est = make_regressor(family, seed) if reg else make_estimator(family, seed)
        pipe = Pipeline([("prep", state["transformer"]), ("est", est)])
        result = {**tag, "modelId": family, "family": family, "label": names[family],
                  "params": shown_params(family, est, task)}
        # The rows and folds this family uses: the search's, except for the SVM's row cap (M11).
        fX, fy, fXt, fsplits = X, y, Xt, splits
        if family == "svm":
            result["params"]["maxRows"] = SVM_MAX_ROWS
            if reg:
                result["params"].update(C="from the target (Cherkassky–Ma rule)", epsilon="0.1 × target std")
            if len(rows) > SVM_MAX_ROWS:
                sub = svm_rows(rows, y_all, seed, task)
                at = np.searchsorted(rows, sub)  # positions of the sample within the search rows
                fX, fy, fXt = X.iloc[at], y[at], Xt[at]
                fsplits = _svm_splits(fy, folds_used, seed, reg)
        nf = len(fsplits)
        m0 = clock()
        left = budget_seconds - (m0 - t0)
        if family != "baseline" and left <= 0:
            result.update(status="skipped_budget",
                          note="Skipped: the time budget was used up before this model could start.")
            units_done += folds_used + 1
            results.append(result)
            emit(f"{names[family]}: skipped (time budget)", result)
            continue
        try:
            if nf < 2:
                raise SearchError(f"A class has too few of the {len(fy):,} rows the support vector machine trains "
                                  "on to cross-validate.")
            fold_scores, train_f1 = [], []  # train_f1 holds train R² for regression
            skipped = False
            for k, (tr, va) in enumerate(fsplits):
                emit(f"{names[family]}: fold {k + 1} of {nf}")
                f0 = clock()
                fold_pipe = clone(pipe)
                fold_pipe.set_params(**{f"est__{n}": v for n, v in fit_params(family, task, fy[tr]).items()})
                fitted = fold_pipe.fit(fX.iloc[tr], fy[tr])
                fold_scores.append(score_fn(fitted, fX.iloc[va], fy[va]))
                train_f1.append(score_fn(fitted, fX.iloc[tr], fy[tr])[train_key])
                units_done += 1
                if k == 0 and family != "baseline":
                    fold_s = clock() - f0
                    # Remaining folds, plus a refit on all search rows (about folds/(folds-1) of a fold).
                    estimate = fold_s * (nf - 1 + nf / (nf - 1))
                    left = budget_seconds - (clock() - t0)
                    if estimate > left:
                        result.update(status="skipped_budget",
                                      note=f"Skipped to stay within the time budget: one fold took {fold_s:.1f} s, "
                                           f"so finishing would need about {estimate:.0f} s more, and only "
                                           f"{max(left, 0):.0f} s were left. Raise the budget to include it.")
                        units_done += folds_used  # the rest of this model's units
                        skipped = True
                        break
            if skipped:
                results.append(result)
                emit(f"{names[family]}: skipped (time budget)", result)
                continue
            units_done += folds_used - nf  # an SVM with fewer folds still counts as a whole model
            emit(f"{names[family]}: final fit on all search rows")
            final_params = fit_params(family, task, fy)
            final = Pipeline([("prep", shared), ("est", clone(est).set_params(**final_params).fit(fXt, fy))])
            units_done += 1
            state["models"][family] = final
            result["params"].update({n: round(float(v), 6) for n, v in final_params.items()})  # SVR's C, epsilon
            if reg:
                cv = mean_reg_scores(fold_scores)
                tr2 = float(np.mean(train_f1))
                result.update(status="done", cv=_round(cv),
                              cvRmseStd=round(float(np.std([f["rmse"] for f in fold_scores])), 6),
                              trainR2=round(tr2, 6), overfitGap=round(tr2 - cv["r2"], 6),
                              holdout=_round(reg_scores(final, X_hold, y_hold)),
                              errors=reg_error_summary(family, final, X_hold, y_hold, hold_ids),
                              fitSeconds=round(clock() - m0, 3))
                results.append(result)
                emit(f"{names[family]}: done", result)
                continue
            cv = _mean_scores(fold_scores)
            tf1 = float(np.mean(train_f1))
            result.update(status="done", cv=_round(cv),
                          cvF1Std=round(float(np.std([f["f1"] for f in fold_scores])), 6),
                          trainF1=round(tf1, 6), overfitGap=round(tf1 - cv["f1"], 6),
                          holdout=_round(score(final, X_hold, y_hold)),
                          errors=error_summary(family, final, X_hold, y_hold, hold_ids),
                          fitSeconds=round(clock() - m0, 3))
            if family == "svm":
                result["probaMismatch"] = proba_mismatch(final, X_hold)
        except Exception as e:  # one family failing must not stop the others
            units_done = len(results) * (folds_used + 1) + folds_used + 1
            result.update(status="failed", note=f"This model failed to train: {type(e).__name__}: {e}"[:300])
        results.append(result)
        emit(f"{names[family]}: done", result)

    for m in unknown:
        results.append({**tag, "modelId": m, "family": m, "label": m, "params": {}, "status": "failed",
                        "note": NOT_OFFERED[m]})

    findings = state.get("findings", [])
    if reg:
        ranked = rank_results_regression(results)
        head = {"task": "regression", "results": ranked, "rankedBy": "rmse"}
        verdict = too_good_regression(ranked, findings)
    else:
        ranked = rank_results(results)
        head = {"results": ranked, "rankedBy": "f1_macro"}
        verdict = too_good(ranked, findings)
    state["results"] = {r["modelId"]: r for r in ranked}  # the export's model card reads these (M7a)
    state["search_rows"] = int(len(rows))
    return {**head, "cvFolds": folds_used, "searchRows": int(len(rows)),
            "holdoutRows": int(len(test_idx)), "seconds": round(clock() - t0, 2), "tooGood": verdict}
