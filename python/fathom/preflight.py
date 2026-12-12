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
from sklearn.tree import DecisionTreeClassifier

from .preprocess import is_id_like, plan_column, to_datetime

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
}

SEVERITY_ORDER = {"high": 0, "warning": 1, "info": 2}
CHECK_ORDER = {"leakage": 0, "imbalance": 1, "duplicates": 2, "overlap": 3, "id_column": 4}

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


# ---------------------------------------------------------------- entry point


def _sort_key(f: dict):
    return (SEVERITY_ORDER[f["severity"]], CHECK_ORDER[f["check"]], f["columns"][:1], f["title"])


def run_preflight(df: pd.DataFrame, target: str, seed: int = 42, progress: Progress | None = None,
                  split=None) -> list[dict]:
    progress = progress or _noop
    if target not in df.columns:
        raise KeyError(f'The target column "{target}" is not in the data.')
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
