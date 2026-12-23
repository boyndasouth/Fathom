"""Error explorer (M6a): why did a model predict what it did for one row, and where does it go wrong?

Everything here works in the FULL feature space (the shared preprocessor's output), never in the
PCA view: the 3D picture agrees with the real models on only about 56–66% of points (M5).

- `explain_row(state, model_id, row, row_id=None)` mirrors PredictRowPayload in
  src/worker/protocol.ts.
  - Prediction: the full pipeline on the row's original values.
  - Neighbours: NearestNeighbors over the TRAINING split in the shared preprocessor's space (cached
    per dataset). The row itself is left out when its row id is known. Holdout rows are never
    neighbours.
  - Why this prediction:
    - logistic regression: coef × scaled value for the predicted class, one-hot parts summed back
      into their original column ("linear_contribution", exact for this model);
    - every other model: replace one original column at a time with its typical training value
      (median for numbers, most common value otherwise), predict again with the full pipeline, and
      report how much the predicted class's probability drops ("typical_value_swap", approximate).
  - Global context: permutation importance on held-out rows (at most IMPORTANCE_MAX_ROWS), cached
    per fitted model.
- `error_summary(...)`: holdout confusion matrix and the holdout mistakes, most confident first.
  search.py attaches it to every finished model as ModelResult.errors.

M10b, regression (state["task"] == "regression"): the prediction is a number, with its percentile among
the training targets. Neighbours carry actual and predicted values, and the summary gives their range
and median. Ridge gets the exact linear contribution in target units (coef × scaled value, one-hot
parts summed; the contributions plus the intercept rebuild the prediction). Every other model gets the
typical-value swap as the change in the predicted value (prediction − prediction with that column
typical). Permutation importance is the increase in RMSE (target units) when a column is shuffled.
Classification is unchanged.
"""

from __future__ import annotations

import math
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import NearestNeighbors

from .preflight import labels
from .preprocess import fitted_preprocessor
from .project import ProjectError, _json_value, is_regression, project

NEIGHBOURS = 5
# Columns shown per neighbour: the ones that differ most from the clicked row.
NEIGHBOUR_COLUMNS = 6
# Contributions returned: the largest by absolute effect.
TOP_CONTRIBUTIONS = 6
# Permutation importance: repeats and the most held-out rows it uses (a seeded sample beyond that).
IMPORTANCE_REPEATS = 5
IMPORTANCE_MAX_ROWS = 2_000
# Global importance bars returned at most.
IMPORTANCE_MAX_COLUMNS = 30
# Holdout mistakes kept per model (most confident first).
MISTAKES_MAX = 200
# Reserved key in `row` that carries the row id.
ROW_ID_KEY = "__rowId"

METHOD_LABELS = {
    "linear_contribution": "Linear contribution (exact for this model)",
    "typical_value_swap": "Change when this value is replaced by a typical one (approximate)",
}
IMPORTANCE_LABEL = "Permutation importance on held-out rows"
REG_IMPORTANCE_LABEL = "Permutation importance on held-out rows (increase in RMSE)"


# ---------------------------------------------------------------- helpers


def _classes(est) -> list[str]:
    return [str(c) for c in est.classes_]


def _row_positions(state: dict) -> np.ndarray:
    """Row id (data row of the CSV, from 1) of every DataFrame row."""
    source = state.get("source_rows")
    n = len(state["df"])
    return (np.asarray(source) + 1) if source is not None else (np.arange(n) + 1)


def position_of_row_id(state: dict, row_id: int) -> int | None:
    ids = _row_positions(state)
    i = int(np.searchsorted(ids, row_id))
    return i if i < len(ids) and int(ids[i]) == int(row_id) else None


def feature_owners(prep) -> list[str]:
    """For every output feature of the fitted ColumnTransformer, the original column it came from."""
    owners: list[str] = []
    for name, pipe, cols in prep.transformers_:
        if name == "remainder" or pipe == "drop" or len(cols) == 0:
            continue
        n_out = len(pipe.get_feature_names_out(cols))
        if n_out == len(cols):
            owners.extend(str(c) for c in cols)
            continue
        enc = getattr(pipe, "named_steps", {}).get("onehot")
        if enc is not None and hasattr(enc, "_n_features_outs"):
            for c, k in zip(cols, enc._n_features_outs):
                owners.extend([str(c)] * int(k))
        elif n_out % len(cols) == 0:  # e.g. date parts: the same number of outputs per column
            per = n_out // len(cols)
            for c in cols:
                owners.extend([str(c)] * per)
        else:
            raise ValueError(f"Can't tell which column each of the {name} features came from.")
    return owners


def used_columns(prep) -> list[str]:
    return list(dict.fromkeys(feature_owners(prep)))


def _sum_by_owner(values: np.ndarray, owners: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for v, c in zip(values, owners):
        out[c] = out.get(c, 0.0) + float(v)
    return out


def typical_category(s: pd.Series):
    """Most common present value; ties go to the smallest as text, so the choice is stable."""
    vc = s.dropna().value_counts()
    if vc.empty:
        return np.nan
    top = [v for v, n in vc.items() if n == vc.max()]
    return min(top, key=str)


def _set(frame: pd.DataFrame, i: int, col: str, value) -> None:
    """Put one value into a cell (the column becomes `object` first, so any value fits)."""
    if frame[col].dtype != object:
        frame[col] = frame[col].astype(object)
    frame.iloc[i, frame.columns.get_loc(col)] = value


def _round(x: float, digits: int = 6) -> float:
    return round(float(x), digits) if math.isfinite(float(x)) else 0.0


# ---------------------------------------------------------------- per-dataset cache


def _context(state: dict) -> dict:
    """Training rows in feature space, their NearestNeighbors index and typical values (cached)."""
    prep = fitted_preprocessor(state)
    ctx = state.get("explain")
    if ctx is not None and ctx.get("prep") is prep:
        return ctx
    df, target = state["df"], state["target"]
    train_idx = np.asarray(state["split"][0])
    X_all = df.drop(columns=[target])
    X_train = X_all.iloc[train_idx]
    Xt_train = np.asarray(prep.transform(X_train), dtype=np.float64)
    if Xt_train.shape[1] == 0:
        raise ProjectError("No columns are left after preprocessing (every column was left out).")
    nn = NearestNeighbors(n_neighbors=min(NEIGHBOURS + 1, len(train_idx))).fit(Xt_train)
    owners = feature_owners(prep)
    typical = {}
    for c in dict.fromkeys(owners):
        s = X_train[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            med = s.median()
            typical[c] = float(med) if pd.notna(med) else np.nan
        else:
            typical[c] = typical_category(s)
    y_all = df[target].to_numpy(dtype=np.float64) if is_regression(state) else labels(df[target])
    ctx = {"prep": prep, "train_idx": train_idx, "Xt_train": Xt_train, "nn": nn, "owners": owners,
           "typical": typical, "y_all": y_all, "importance": {}}
    state["explain"] = ctx
    return ctx


# ---------------------------------------------------------------- the row


def build_row(state: dict, row: dict, pos: int | None) -> pd.DataFrame:
    """One-row DataFrame of original values: the stored row when its id is known, with any sent value
    that differs from it applied on top; otherwise only the sent values (missing ones stay empty)."""
    df, target = state["df"], state["target"]
    X_cols = [c for c in df.columns if c != target]
    if pos is not None:
        out = df[X_cols].iloc[[pos]].copy()
    else:
        out = pd.DataFrame({c: pd.Series([np.nan], dtype=object) for c in X_cols})
    for k, v in row.items():
        if k == ROW_ID_KEY or k == target or k not in out.columns:
            continue
        if pos is not None and _json_value(out[k].iloc[0]) == _json_value(v):
            continue
        _set(out, 0, k, np.nan if v is None else v)
    return out.reset_index(drop=True)


def linear_contributions(est, xt: np.ndarray, owners: list[str], cls: int) -> tuple[dict[str, float], float]:
    """Per original column: coef × scaled value for class index `cls` (one-hot parts summed), and the
    intercept. Their sum is that class's decision value; for binary, class 0's is minus class 1's."""
    coef = np.asarray(est.coef_, dtype=np.float64)
    intercept = np.asarray(est.intercept_, dtype=np.float64)
    if coef.shape[0] == 1:  # binary: one row, for classes_[1]
        sign = 1.0 if cls == 1 else -1.0
        w, b = sign * coef[0], sign * intercept[0]
    else:
        w, b = coef[cls], intercept[cls]
    return _sum_by_owner(w * xt, owners), float(b)


def _top(effects: dict[str, float], values: dict[str, object]) -> list[dict]:
    order = sorted(effects.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:TOP_CONTRIBUTIONS]
    return [{"column": c, "effect": _round(e), "value": _json_value(values.get(c))} for c, e in order]


def _proba(pipe, X) -> np.ndarray | None:
    return np.asarray(pipe.predict_proba(X), dtype=np.float64) if hasattr(pipe, "predict_proba") else None


def global_importance(state: dict, model_id: str) -> list[dict]:
    """Permutation importance (drop in accuracy) on at most IMPORTANCE_MAX_ROWS held-out rows."""
    ctx = _context(state)
    pipe = state["models"][model_id]
    hit = ctx["importance"].get(model_id)
    if hit is not None and hit[0] is pipe:
        return hit[1]
    df, target, seed = state["df"], state["target"], int(state["seed"])
    test_idx = np.asarray(state["split"][1])
    if len(test_idx) > IMPORTANCE_MAX_ROWS:
        rng = np.random.default_rng(seed)
        test_idx = np.sort(rng.choice(test_idx, IMPORTANCE_MAX_ROWS, replace=False))
    X = df.drop(columns=[target]).iloc[test_idx]
    y = ctx["y_all"][test_idx]
    used = set(ctx["owners"])
    out: list[dict] = []
    if len(test_idx) >= 2:
        # Regression: the score is minus the RMSE, so a drop in score is the increase in RMSE.
        scoring = "neg_root_mean_squared_error" if is_regression(state) else None
        res = permutation_importance(pipe, X, y, n_repeats=IMPORTANCE_REPEATS, random_state=seed, scoring=scoring)
        out = [{"column": str(c), "mean": _round(m), "std": _round(s)}
               for c, m, s in zip(X.columns, res.importances_mean, res.importances_std) if str(c) in used]
        out.sort(key=lambda d: (-d["mean"], d["column"]))
        out = out[:IMPORTANCE_MAX_COLUMNS]
    ctx["importance"][model_id] = (pipe, out, int(len(test_idx)))
    return out


def explain_row(state: dict, model_id: str, row: dict, row_id: int | None = None) -> dict:
    t0 = time.perf_counter()
    models = state.get("models") or {}
    if not models:
        raise ProjectError("Train some models first, then explore their mistakes.")
    if model_id not in models:
        raise ProjectError(f'There is no trained model called "{model_id}". Pick one from the leaderboard.')
    if row_id is None and row.get(ROW_ID_KEY) is not None:
        row_id = row[ROW_ID_KEY]
    pos = None
    if row_id is not None:
        if isinstance(row_id, bool) or not float(row_id).is_integer():
            raise ProjectError(f"Row id {row_id!r} is not a whole number.")
        row_id = int(row_id)
        pos = position_of_row_id(state, row_id)
        if pos is None:
            raise ProjectError(f"Row {row_id} isn't in the loaded data.")

    ctx = _context(state)
    pipe = models[model_id]
    prep, est = pipe.named_steps["prep"], pipe.named_steps["est"]
    if prep is not ctx["prep"]:
        raise ProjectError("This model was trained with different preprocessing. Run the checks and training again.")
    if is_regression(state):
        return _explain_regression(state, ctx, model_id, est, prep, row, row_id, pos, t0)
    classes = _classes(est)
    owners = ctx["owners"]

    X_row = build_row(state, row, pos)
    xt = np.asarray(prep.transform(X_row), dtype=np.float64)
    pred = str(est.predict(xt)[0])
    cls = classes.index(pred)
    proba_row = _proba(est, xt)
    proba = {c: _round(p) for c, p in zip(classes, proba_row[0])} if proba_row is not None else None
    values = {c: X_row[c].iloc[0] for c in X_row.columns}

    # Neighbours among training rows (the row itself left out).
    train_idx, Xt_train, y_all = ctx["train_idx"], ctx["Xt_train"], ctx["y_all"]
    k_query = min(NEIGHBOURS + 1, len(train_idx))
    dist, nbr = ctx["nn"].kneighbors(xt, n_neighbors=k_query)
    cand = sorted(zip(dist[0], nbr[0]), key=lambda t: (round(float(t[0]), 12), int(train_idx[t[1]])))
    picked = [(d, j) for d, j in cand if pos is None or int(train_idx[j]) != pos][:NEIGHBOURS]
    nbr_j = np.asarray([j for _, j in picked], dtype=int)
    nbr_pos = train_idx[nbr_j]
    nbr_pred = [str(p) for p in est.predict(Xt_train[nbr_j])] if len(nbr_j) else []
    # Columns that differ most from the row, over all neighbours (squared gaps in feature space).
    gaps = ((Xt_train[nbr_j] - xt) ** 2).sum(axis=0) if len(nbr_j) else np.zeros(xt.shape[1])
    col_gap = _sum_by_owner(gaps, owners)
    shown_cols = [c for c, _ in sorted(col_gap.items(), key=lambda kv: (-kv[1], kv[0]))[:NEIGHBOUR_COLUMNS]]

    proj = state.get("projection") or {}
    if "pca" not in proj:
        project(state, "pca")
        proj = state["projection"]
    pca, kc = proj["pca"], int(proj["components"])

    def pca3(X: np.ndarray) -> list[list[float]]:
        out = np.zeros((len(X), 3))
        if len(X):
            out[:, :kc] = pca.transform(X)
        return [[_round(v) for v in r] for r in out]

    row_ids = _row_positions(state)
    df = state["df"]
    nbr_pca = pca3(Xt_train[nbr_j])
    neighbours = [{
        "rowId": int(row_ids[p]),
        "distance": _round(d),
        "actual": str(y_all[p]),
        "predicted": nbr_pred[i],
        "pca": nbr_pca[i],
        "values": {c: _json_value(df[c].iloc[p]) for c in shown_cols},
    } for i, ((d, _), p) in enumerate(zip(picked, nbr_pos))]
    if neighbours:
        counts = Counter(n["actual"] for n in neighbours)
        top_label, top_n = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        summary = f"{top_n} of {len(neighbours)} similar training rows are labelled {top_label}"
    else:
        summary = "There are no training rows to compare with"

    # Why this prediction.
    if isinstance(est, LogisticRegression):
        method = "linear_contribution"
        effects, _ = linear_contributions(est, xt[0], owners, cls)
    else:
        method = "typical_value_swap"
        cols = list(dict.fromkeys(owners))
        swapped = pd.concat([X_row] * len(cols), ignore_index=True)
        for i, c in enumerate(cols):
            _set(swapped, i, c, ctx["typical"][c])
        Xs = prep.transform(swapped)
        if proba_row is not None:
            p_new = np.asarray(est.predict_proba(Xs), dtype=np.float64)[:, cls]
            base = proba_row[0, cls]
        else:  # no probabilities: 1 when the class stays, 0 when it changes
            p_new = np.asarray([1.0 if str(p) == pred else 0.0 for p in est.predict(Xs)])
            base = 1.0
        effects = {c: float(base - p) for c, p in zip(cols, p_new)}

    actual = None
    if pos is not None:
        actual = str(y_all[pos])
    payload = {
        "modelId": str(model_id),
        "predicted": pred,
        "neighbours": neighbours,
        "neighbourSummary": summary,
        "contributions": _top(effects, values),
        "method": method,
        "methodLabel": METHOD_LABELS[method],
        "globalImportance": global_importance(state, model_id),
        "rowPca": pca3(xt)[0],
        "rowValues": {c: _json_value(v) for c, v in values.items()},
        "ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    if row_id is not None:
        payload["rowId"] = row_id
    if actual is not None:
        payload["actual"] = actual
    if proba is not None:
        payload["proba"] = proba
    return payload


# ---------------------------------------------------------------- regression


def fmt_amount(x: float) -> str:
    """A target value in plain digits, like the leaderboard (src/data/leaderboard.ts fmtAmount):
    whole numbers with commas from 1,000, otherwise about 4 significant digits."""
    x = float(x)
    if not math.isfinite(x):
        return "–"
    a = abs(x)
    if a >= 1000:
        return f"{x:,.0f}"
    if a == 0:
        return "0"
    decimals = min(10, max(0, 3 - math.floor(math.log10(a))))
    return f"{x:,.{decimals}f}"


def percentile_of(value: float, y_train: np.ndarray) -> float:
    """Share of training targets (0–100) strictly below `value`: "higher than 64% of training rows"."""
    y = np.asarray(y_train, dtype=np.float64)
    return float(np.mean(y < float(value)) * 100) if len(y) else 0.0


def ridge_contributions(est, xt: np.ndarray, owners: list[str]) -> tuple[dict[str, float], float]:
    """Per original column: coef × scaled value (one-hot parts summed), and the intercept. Their sum is
    the prediction, in target units."""
    coef = np.asarray(est.coef_, dtype=np.float64).ravel()
    return _sum_by_owner(coef * xt, owners), float(np.asarray(est.intercept_, dtype=np.float64).ravel()[0])


def neighbour_summary_regression(actuals: list[float]) -> str:
    if not actuals:
        return "There are no training rows to compare with"
    lo, hi, med = min(actuals), max(actuals), float(np.median(actuals))
    span = fmt_amount(lo) if lo == hi else f"{fmt_amount(lo)}–{fmt_amount(hi)}"
    return f"Similar rows have actual values {span} (median {fmt_amount(med)})"


def _explain_regression(state: dict, ctx: dict, model_id: str, est, prep, row: dict, row_id, pos, t0) -> dict:
    owners = ctx["owners"]
    X_row = build_row(state, row, pos)
    xt = np.asarray(prep.transform(X_row), dtype=np.float64)
    pred = float(est.predict(xt)[0])
    values = {c: X_row[c].iloc[0] for c in X_row.columns}
    train_idx, Xt_train, y_all = ctx["train_idx"], ctx["Xt_train"], ctx["y_all"]

    k_query = min(NEIGHBOURS + 1, len(train_idx))
    dist, nbr = ctx["nn"].kneighbors(xt, n_neighbors=k_query)
    cand = sorted(zip(dist[0], nbr[0]), key=lambda t: (round(float(t[0]), 12), int(train_idx[t[1]])))
    picked = [(d, j) for d, j in cand if pos is None or int(train_idx[j]) != pos][:NEIGHBOURS]
    nbr_j = np.asarray([j for _, j in picked], dtype=int)
    nbr_pos = train_idx[nbr_j]
    nbr_pred = [float(p) for p in est.predict(Xt_train[nbr_j])] if len(nbr_j) else []
    gaps = ((Xt_train[nbr_j] - xt) ** 2).sum(axis=0) if len(nbr_j) else np.zeros(xt.shape[1])
    col_gap = _sum_by_owner(gaps, owners)
    shown_cols = [c for c, _ in sorted(col_gap.items(), key=lambda kv: (-kv[1], kv[0]))[:NEIGHBOUR_COLUMNS]]

    proj = state.get("projection") or {}
    if "pca" not in proj:
        project(state, "pca")
        proj = state["projection"]
    pca, kc = proj["pca"], int(proj["components"])

    def pca3(X: np.ndarray) -> list[list[float]]:
        out = np.zeros((len(X), 3))
        if len(X):
            out[:, :kc] = pca.transform(X)
        return [[_round(v) for v in r] for r in out]

    row_ids = _row_positions(state)
    df = state["df"]
    nbr_pca = pca3(Xt_train[nbr_j])
    neighbours = [{
        "rowId": int(row_ids[p]),
        "distance": _round(d),
        "actual": _round(y_all[p]),
        "predicted": _round(nbr_pred[i]),
        "pca": nbr_pca[i],
        "values": {c: _json_value(df[c].iloc[p]) for c in shown_cols},
    } for i, ((d, _), p) in enumerate(zip(picked, nbr_pos))]

    payload_extra = {}
    if isinstance(est, Ridge):
        method = "linear_contribution"
        effects, intercept = ridge_contributions(est, xt[0], owners)
        payload_extra["intercept"] = _round(intercept)
    else:
        method = "typical_value_swap"
        cols = list(dict.fromkeys(owners))
        swapped = pd.concat([X_row] * len(cols), ignore_index=True)
        for i, c in enumerate(cols):
            _set(swapped, i, c, ctx["typical"][c])
        p_new = np.asarray(est.predict(prep.transform(swapped)), dtype=np.float64)
        effects = {c: float(pred - p) for c, p in zip(cols, p_new)}

    payload = {
        "task": "regression",
        "modelId": str(model_id),
        "predicted": _round(pred),
        "percentile": round(percentile_of(pred, y_all[train_idx]), 3),
        "neighbours": neighbours,
        "neighbourSummary": neighbour_summary_regression([n["actual"] for n in neighbours]),
        "contributions": _top(effects, values),
        "method": method,
        "methodLabel": METHOD_LABELS[method],
        "globalImportance": global_importance(state, model_id),
        "importanceLabel": REG_IMPORTANCE_LABEL,
        **payload_extra,
        "rowPca": pca3(xt)[0],
        "rowValues": {c: _json_value(v) for c, v in values.items()},
        "ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    if row_id is not None:
        payload["rowId"] = row_id
    if pos is not None:
        payload["actual"] = _round(y_all[pos])
    return payload


# ---------------------------------------------------------------- mistakes summary


def error_summary(model_id: str, pipe, X_hold: pd.DataFrame, y_hold: np.ndarray, row_ids: np.ndarray,
                  max_mistakes: int = MISTAKES_MAX) -> dict:
    """Holdout confusion matrix ([actual][predicted]) and the holdout mistakes, most confident first
    (ties by row id), at most `max_mistakes`."""
    est = pipe.named_steps["est"] if hasattr(pipe, "named_steps") else pipe
    classes = _classes(est)
    y_hold = np.asarray([str(v) for v in y_hold])
    extra = sorted(set(y_hold.tolist()) - set(classes))
    all_classes = classes + extra
    if len(y_hold) == 0:
        return {"modelId": str(model_id), "classes": all_classes,
                "confusion": [[0] * len(all_classes) for _ in all_classes], "mistakes": []}
    # The model's own predictions (as on the leaderboard); confidence = probability of that class.
    pred = np.asarray([str(p) for p in pipe.predict(X_hold)])
    proba = _proba(pipe, X_hold)
    if proba is not None:
        index = {c: i for i, c in enumerate(classes)}
        conf = proba[np.arange(len(pred)), [index[p] for p in pred]]
    else:
        conf = np.ones(len(pred))
    cm = confusion_matrix(y_hold, pred, labels=all_classes)
    wrong = np.flatnonzero(pred != y_hold)
    order = sorted(wrong, key=lambda i: (-round(float(conf[i]), 9), int(row_ids[i])))[:max_mistakes]
    mistakes = [{"rowId": int(row_ids[i]), "actual": str(y_hold[i]), "predicted": str(pred[i]),
                 "confidence": _round(conf[i])} for i in order]
    return {"modelId": str(model_id), "classes": all_classes, "confusion": cm.astype(int).tolist(),
            "mistakes": mistakes}
