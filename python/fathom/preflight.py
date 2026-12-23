"""Pre-flight checks: catch common beginner mistakes before any model is trained.

`run_preflight(df, target, seed)` returns a list of Finding dicts:
{check, severity, columns, title, explanation, fix, evidence}. Nothing is changed in the data;
the checks only suggest fixes.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .preprocess import is_id_like, plan_column, to_datetime
from .regression import regression_folds, regression_rows

THRESHOLDS = {
    # Target leakage: one feature alone, a small tree, balanced accuracy across folds.
    "leakage_high": 0.98,
    "leakage_warning": 0.95,
    "leakage_sample_rows": 10_000,
    "leakage_cv_folds": 3,
    "leakage_max_depth": 3,
    # Duplicates: share of all rows. Above this it's a warning, below it info.
    "duplicates_warning_share": 0.01,
    "conflicts_warning_share": 0.01,
    # Class imbalance: share of rows in the smallest class.
    "imbalance_warning_share": 0.10,
    "imbalance_high_share": 0.02,
    "min_class_rows": 5,
    # Train/test overlap: share of holdout rows also found in training.
    "holdout_share": 0.2,
    "overlap_warning_share": 0.01,
    # Regression (M10a). Leakage: one feature alone, a tree of depth 6, cross-validated R²; plus
    # |Spearman rho| (rank correlation) for number and date columns.
    "reg_leakage_high_r2": 0.95,
    "reg_leakage_warning_r2": 0.90,
    "reg_leakage_high_rho": 0.99,
    "reg_leakage_max_depth": 6,
    # Target shape: skewness above this is info; far outliers (beyond 3 × IQR) above this share warn.
    "target_skew_info": 2.0,
    "target_outlier_iqr": 3.0,
    "target_outlier_warning_share": 0.01,
}

SEVERITY_ORDER = {"high": 0, "warning": 1, "info": 2}
CHECK_ORDER = {"leakage": 0, "imbalance": 1, "target_shape": 1, "duplicates": 2, "overlap": 3, "id_column": 4}

Progress = Callable[[str, float], None]


def _noop(_stage: str, _pct: float) -> None:
    pass


def _finding(check, severity, columns, title, explanation, fix, evidence) -> dict:
    return {"check": check, "severity": severity, "columns": list(columns), "title": title,
            "explanation": explanation, "fix": fix, "evidence": evidence}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def labels(y: pd.Series) -> np.ndarray:
    """Target values as strings, so mixed types never break sklearn."""
    return y.astype(str).to_numpy()


# ---------------------------------------------------------------- holdout split


def make_holdout_split(y: pd.Series, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Seeded, stratified 80/20 split of row positions. M3 reuses it for the final score.

    Falls back to an unstratified split when a class is too small to stratify.
    """
    idx = np.arange(len(y))
    try:
        train, test = train_test_split(idx, test_size=THRESHOLDS["holdout_share"], random_state=seed,
                                       stratify=labels(y))
    except ValueError:
        train, test = train_test_split(idx, test_size=THRESHOLDS["holdout_share"], random_state=seed)
    return np.sort(train), np.sort(test)


# ---------------------------------------------------------------- helpers


def id_columns(df: pd.DataFrame, target: str) -> list[str]:
    return [c for c in df.columns if c != target and is_id_like(c, df[c])]


def _row_hashes(X: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(X, index=False).to_numpy()


def _encode_one(s: pd.Series, kind: str) -> np.ndarray:
    """One feature as a float column for a tree. Missing stays NaN (trees handle it)."""
    if kind == "numeric":
        return s.astype("float64").to_numpy()
    if kind == "date":
        d = to_datetime(s)
        out = d.astype("int64").astype("float64").to_numpy(copy=True)
        out[d.isna().to_numpy()] = np.nan
        return out
    present = s.dropna().astype(str)
    cats = sorted(present.unique())
    codes = pd.Categorical(present, categories=cats).codes.astype("float64")
    out = np.full(len(s), np.nan)
    out[s.notna().to_numpy()] = codes
    return out


# ---------------------------------------------------------------- checks


def check_imbalance(y: pd.Series) -> list[dict]:
    t = THRESHOLDS
    counts = pd.Series(labels(y)).value_counts()
    counts = counts.sort_index(kind="stable").sort_values(ascending=True, kind="stable")
    n = int(counts.sum())
    if len(counts) < 2:
        only = counts.index[0] if len(counts) else "(none)"
        return [_finding(
            "imbalance", "high", [y.name],
            "The target has only one value",
            f'Every row has the same target value ("{only}"). There is nothing for a model to learn to tell apart.',
            "Pick a different target column, or add rows from the other classes.",
            {"classes": int(len(counts)), "rows": n},
        )]
    smallest, small_n = str(counts.index[0]), int(counts.iloc[0])
    share = small_n / n
    evidence = {"smallest_class": smallest, "smallest_rows": small_n, "smallest_share": round(share, 4),
                "classes": int(len(counts)), "rows": n}
    if small_n < t["min_class_rows"]:
        return [_finding(
            "imbalance", "high", [y.name],
            f'Class "{smallest}" has only {small_n} row{"s" if small_n != 1 else ""}',
            f"Fathom tests models by splitting the data into parts, and every part needs a few rows of each "
            f"class. With fewer than {t['min_class_rows']} rows, that test fails for this class.",
            "Collect more rows of this class, or merge it with a similar class.",
            evidence,
        )]
    if share < t["imbalance_warning_share"]:
        sev = "high" if share < t["imbalance_high_share"] else "warning"
        return [_finding(
            "imbalance", sev, [y.name],
            f'Class "{smallest}" is rare ({_pct(share)} of rows)',
            "A model can look accurate by almost always guessing the common class and still miss nearly every "
            f'"{smallest}" row. Plain accuracy will hide this.',
            "Judge models by balanced accuracy or F1 rather than plain accuracy, and collect more rare rows "
            "if you can.",
            evidence,
        )]
    return []


def check_duplicates(df: pd.DataFrame, target: str, ids: list[str]) -> list[dict]:
    t = THRESHOLDS
    features = [c for c in df.columns if c != target and c not in ids]
    if not features:
        return []
    n = len(df)
    full = _row_hashes(df[features + [target]])
    exact = int(pd.Series(full).duplicated().sum())
    feat = pd.Series(_row_hashes(df[features]))
    groups = pd.DataFrame({"f": feat, "y": labels(df[target])})
    per_group = groups.groupby("f", sort=True)["y"].nunique()
    conflict_keys = per_group[per_group > 1].index
    conflicting = int(groups["f"].isin(conflict_keys).sum())
    ignored = f" (ignoring the ID column{'s' if len(ids) > 1 else ''} {', '.join(ids)})" if ids else ""
    out = []
    if exact:
        share = exact / n
        sev = "warning" if share >= t["duplicates_warning_share"] else "info"
        out.append(_finding(
            "duplicates", sev, features,
            f"{exact:,} duplicate row{'s' if exact != 1 else ''} ({_pct(share)})",
            f"Some rows are exact copies of other rows{ignored}. Copies can land on both sides of a train/test "
            "split, so the model is partly tested on rows it has already seen, and the score looks better than it is.",
            "Remove the duplicate rows unless each copy is a genuinely separate record.",
            {"duplicate_rows": exact, "share": round(share, 4), "rows": n},
        ))
    if conflicting:
        share = conflicting / n
        sev = "warning" if share >= t["conflicts_warning_share"] else "info"
        out.append(_finding(
            "duplicates", sev, features + [target],
            f"{conflicting:,} rows have identical features but different targets",
            f"These rows look the same to a model{ignored} but have different answers, so no model can get all "
            "of them right. This is often a data-entry mistake or a missing column.",
            "Check these rows for errors, or add the column that tells them apart.",
            {"conflicting_rows": conflicting, "share": round(share, 4), "rows": n},
        ))
    return out


def check_id_columns(ids: list[str], df: pd.DataFrame) -> list[dict]:
    out = []
    for c in ids:
        ratio = df[c].nunique(dropna=True) / max(len(df), 1)
        out.append(_finding(
            "id_column", "warning", [c],
            f'"{c}" looks like an ID column',
            "Almost every row has a different value, like a row number or customer number. A model can memorise "
            "IDs instead of learning real patterns, and that fails on new rows.",
            f'Fathom will leave "{c}" out of training. If you build your own model, leave it out there too.',
            {"unique_ratio": round(float(ratio), 4)},
        ))
    return out


def check_overlap(df: pd.DataFrame, target: str, ids: list[str], split) -> list[dict]:
    t = THRESHOLDS
    features = [c for c in df.columns if c != target and c not in ids]
    if not features:
        return []
    train, test = split
    h = _row_hashes(df[features])
    in_train = np.isin(h[test], h[train])
    overlap = int(in_train.sum())
    if not overlap:
        return []
    share = overlap / max(len(test), 1)
    sev = "warning" if share >= t["overlap_warning_share"] else "info"
    return [_finding(
        "overlap", sev, features,
        f"{overlap:,} test rows ({_pct(share)}) also appear in the training rows",
        f"Fathom keeps {_pct(t['holdout_share'])} of rows aside to test the final model. Some of those test rows "
        "have exactly the same feature values as training rows, so the test is partly a memory test and the "
        "final score will look better than it should.",
        "Remove duplicate rows first. If the repeats are real (for example, many identical customers), "
        "this is expected and you can ignore it.",
        {"overlapping_rows": overlap, "holdout_rows": int(len(test)), "share": round(share, 4)},
    )]


def check_leakage(df: pd.DataFrame, target: str, seed: int, plan: list[dict], progress: Progress) -> list[dict]:
    t = THRESHOLDS
    usable = [p for p in plan if p["action"] != "drop"]
    sample = df
    if len(df) > t["leakage_sample_rows"]:
        sample = df.sample(n=t["leakage_sample_rows"], random_state=seed)
    y = labels(sample[target])
    counts = pd.Series(y).value_counts()
    if len(counts) < 2 or int(counts.min()) < t["leakage_cv_folds"]:
        return []  # the imbalance check explains why
    cv = StratifiedKFold(n_splits=t["leakage_cv_folds"], shuffle=True, random_state=seed)
    out = []
    for i, p in enumerate(usable):
        progress(f'Checking "{p["column"]}" for leakage', 10 + 60 * i / max(len(usable), 1))
        x = _encode_one(sample[p["column"]], p["kind"]).reshape(-1, 1)
        tree = DecisionTreeClassifier(max_depth=t["leakage_max_depth"], random_state=seed)
        score = float(np.mean(cross_val_score(tree, x, y, cv=cv, scoring="balanced_accuracy")))
        if score < t["leakage_warning"]:
            continue
        sev = "high" if score >= t["leakage_high"] else "warning"
        c = p["column"]
        out.append(_finding(
            "leakage", sev, [c],
            f'"{c}" alone predicts the target almost perfectly',
            f'Using only "{c}", a tiny decision tree gets {_pct(score)} balanced accuracy. Real features are '
            "rarely this good alone. Often the column was filled in after the outcome was known, or is a copy "
            "of the target in disguise. A model trained with it will look great here and fail in real use.",
            f'Ask whether "{c}" would really be known before the outcome. If not, remove it from the CSV.',
            {"balanced_accuracy": round(score, 4), "rows_used": int(len(sample))},
        ))
    return out


# ---------------------------------------------------------------- regression checks (M10a)


def _fmt(x: float) -> str:
    return f"{x:,.4g}"


def check_target_shape(y: pd.Series) -> list[dict]:
    """Regression's replacement for the imbalance check: a single value, a long tail, far outliers."""
    t = THRESHOLDS
    v = y.astype("float64")
    n = int(len(v))
    if v.nunique() < 2:
        return [_finding(
            "target_shape", "high", [y.name],
            "The target has only one value",
            f'Every row has the same target value ({_fmt(float(v.iloc[0])) if n else "none"}). There is nothing for a '
            "model to learn.",
            "Pick a different target column.",
            {"unique_values": int(v.nunique()), "rows": n},
        )]
    out = []
    q1, q3 = float(v.quantile(0.25)), float(v.quantile(0.75))
    iqr = q3 - q1
    if iqr > 0:
        k = t["target_outlier_iqr"]
        far = int(((v < q1 - k * iqr) | (v > q3 + k * iqr)).sum())
        share = far / n
        if share > t["target_outlier_warning_share"]:
            out.append(_finding(
                "target_shape", "warning", [y.name],
                f"{far:,} target values ({_pct(share)}) are far from the rest",
                f'Most values of "{y.name}" lie between {_fmt(q1)} and {_fmt(q3)}, but {far:,} are more than {k:g} times '
                "that range beyond it. Errors are squared when models are scored (RMSE), so a few extreme rows can "
                "dominate the score and pull every model towards them.",
                "Check whether these values are real or typing mistakes. If they are real, expect large errors on "
                "them and compare models by MAE too.",
                {"far_outliers": far, "share": round(share, 4), "q1": round(q1, 6), "q3": round(q3, 6), "rows": n},
            ))
    skew = float(v.skew())
    if np.isfinite(skew) and abs(skew) > t["target_skew_info"]:
        side = "large" if skew > 0 else "small"
        out.append(_finding(
            "target_shape", "info", [y.name],
            f'"{y.name}" is lopsided: a few rows have very {side} values',
            f"Most rows sit in a narrow range and a long tail stretches out to very {side} values (skewness "
            f"{skew:.1f}). Models then spend most of their effort on the few rows in the tail.",
            "Consider predicting the log of the target; Fathom doesn't do this for you. You can add a log column "
            "to the CSV and pick it as the target.",
            {"skewness": round(skew, 3), "rows": n},
        ))
    return out


def check_leakage_regression(df: pd.DataFrame, target: str, seed: int, plan: list[dict],
                             progress: Progress) -> list[dict]:
    """Per feature: CV R² of a depth-6 tree on that feature alone, and |Spearman rho| with the target."""
    t = THRESHOLDS
    usable = [p for p in plan if p["action"] != "drop"]
    y_all = df[target].to_numpy(dtype=np.float64)
    if len(np.unique(y_all)) < 2:
        return []  # the target-shape check explains why
    rows = regression_rows(np.arange(len(df)), y_all, seed, t["leakage_sample_rows"])
    sample = df.iloc[rows]
    y = y_all[rows]
    folds = min(t["leakage_cv_folds"], len(y) // 2)
    if folds < 2:
        return []
    cv = regression_folds(y, folds, seed)
    out = []
    for i, p in enumerate(usable):
        progress(f'Checking "{p["column"]}" for leakage', 10 + 60 * i / max(len(usable), 1))
        x = _encode_one(sample[p["column"]], p["kind"])
        tree = DecisionTreeRegressor(max_depth=t["reg_leakage_max_depth"], random_state=seed)
        r2 = float(np.mean(cross_val_score(tree, x.reshape(-1, 1), y, cv=cv, scoring="r2")))
        rho = None
        if p["kind"] in ("numeric", "date"):  # category codes have no order, so a rank correlation means nothing
            present = ~np.isnan(x)
            if present.sum() >= 3 and np.nanstd(x) > 0:
                # Spearman rho = Pearson correlation of the ranks (no scipy needed).
                r = pd.Series(x[present]).rank().corr(pd.Series(y[present]).rank())
                rho = float(r) if np.isfinite(r) else None
        high = r2 >= t["reg_leakage_high_r2"] or (rho is not None and abs(rho) >= t["reg_leakage_high_rho"])
        if not high and r2 < t["reg_leakage_warning_r2"]:
            continue
        c = p["column"]
        if r2 >= t["reg_leakage_warning_r2"]:
            how = f'a small decision tree explains {_pct(max(r2, 0))} of the variation in the target (R² {r2:.3f})'
        else:
            how = f"its values rise and fall almost exactly with the target (rank correlation {rho:+.3f})"
        evidence = {"r2": round(r2, 4), "rows_used": int(len(sample))}
        if rho is not None:
            evidence["spearman"] = round(rho, 4)
        out.append(_finding(
            "leakage", "high" if high else "warning", [c],
            f'"{c}" alone predicts the target almost perfectly',
            f'Using only "{c}", {how}. Real features are rarely this good alone. Often the column was filled in after '
            "the outcome was known, or is the target in disguise (for example the same amount in other units). A "
            "model trained with it will look great here and fail in real use.",
            f'Ask whether "{c}" would really be known before the outcome. If not, remove it from the CSV.',
            evidence,
        ))
    return out


# ---------------------------------------------------------------- entry point


def _sort_key(f: dict):
    return (SEVERITY_ORDER[f["severity"]], CHECK_ORDER[f["check"]], f["columns"][:1], f["title"])


def run_preflight(df: pd.DataFrame, target: str, seed: int = 42, progress: Progress | None = None,
                  split=None, task: str = "classification") -> list[dict]:
    """`task` (M10a): for "regression" the target must already be numbers (worker_api converts it).
    Leakage uses R² and rank correlation, the imbalance check is replaced by the target-shape check,
    and the holdout is stratified on target bins. The other checks are the same."""
    progress = progress or _noop
    if target not in df.columns:
        raise KeyError(f'The target column "{target}" is not in the data.')
    if task == "regression":
        return _run_preflight_regression(df, target, seed, progress, split)
    if split is None:
        split = make_holdout_split(df[target], seed)
    progress("Looking at each column", 5)
    plan = [plan_column(c, df[c]) for c in df.columns if c != target]
    ids = id_columns(df, target)
    findings = check_id_columns(ids, df)
    findings += check_leakage(df, target, seed, plan, progress)
    progress("Looking for duplicate rows", 75)
    findings += check_duplicates(df, target, ids)
    progress("Checking class balance", 85)
    findings += check_imbalance(df[target])
    progress("Checking the train/test split", 92)
    findings += check_overlap(df, target, ids, split)
    return sorted(findings, key=_sort_key)


def _run_preflight_regression(df: pd.DataFrame, target: str, seed: int, progress: Progress, split) -> list[dict]:
    from .regression import regression_split

    if split is None:
        split = regression_split(df[target].to_numpy(dtype=np.float64), seed)
    progress("Looking at each column", 5)
    plan = [plan_column(c, df[c]) for c in df.columns if c != target]
    ids = id_columns(df, target)
    findings = check_id_columns(ids, df)
    findings += check_leakage_regression(df, target, seed, plan, progress)
    progress("Looking for duplicate rows", 75)
    findings += check_duplicates(df, target, ids)
    progress("Checking the target's spread", 85)
    findings += check_target_shape(df[target])
    progress("Checking the train/test split", 92)
    findings += check_overlap(df, target, ids, split)
    return sorted(findings, key=_sort_key)
