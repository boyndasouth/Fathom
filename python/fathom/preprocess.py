"""Preprocessing plan: decide what happens to each column, and build an UNFITTED transformer.

The transformer is fitted later, inside cross-validation (M3), so no information from the
validation folds or the holdout leaks into preprocessing.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from pandas.api import types as ptypes
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Text columns with more categories than this are treated as free text and left out.
MAX_CATEGORIES = 50
# Categories seen in less than this share of rows are grouped together as "rare".
RARE_CATEGORY_SHARE = 0.01
# A column is ID-like when at least this share of rows have a different value...
ID_UNIQUE_RATIO = 0.95
# ...and the values are an integer sequence, UUIDs, or the name says "id".
ID_SEQUENCE_SPAN = 1.1
# Share of sampled text values that must look like dates for the column to count as a date.
DATE_SHARE = 0.9
DATE_SCAN_ROWS = 200

_ID_TOKENS = {"id", "uuid", "guid"}
_DATE_START = re.compile(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")
_UUID = re.compile(r"^[0-9a-fA-F]{8}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{12}$")


# ---------------------------------------------------------------- column tests


def _name_tokens(name: str) -> list[str]:
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name)).lower()
    return [t for t in re.split(r"[^a-z0-9]+", snake) if t]


def has_id_name(name: str) -> bool:
    """`id`, `customer_id`, `PassengerId`, `uuid`, `Unnamed: 0` (a saved pandas index), ..."""
    tokens = _name_tokens(name)
    if not tokens:
        return False
    return tokens[-1] in _ID_TOKENS or tokens[0] == "unnamed" or tokens == ["index"]


def _is_integer_sequence(s: pd.Series) -> bool:
    if not ptypes.is_numeric_dtype(s) or ptypes.is_bool_dtype(s):
        return False
    v = s.dropna().astype("float64")
    if v.empty or not np.all(np.mod(v.to_numpy(), 1) == 0) or v.nunique() != len(v):
        return False
    if v.is_monotonic_increasing or v.is_monotonic_decreasing:
        return True
    span = float(v.max() - v.min() + 1)
    return span <= ID_SEQUENCE_SPAN * len(v)


def _looks_like_uuids(s: pd.Series) -> bool:
    if ptypes.is_numeric_dtype(s):
        return False
    v = s.dropna().astype(str).iloc[:DATE_SCAN_ROWS]
    return not v.empty and bool(v.str.match(_UUID).all())


def unique_ratio(s: pd.Series) -> float:
    return s.nunique(dropna=True) / max(len(s), 1)


def is_id_like(name: str, s: pd.Series) -> bool:
    if len(s) < 2 or unique_ratio(s) < ID_UNIQUE_RATIO:
        return False
    return has_id_name(name) or _is_integer_sequence(s) or _looks_like_uuids(s)


def is_date_like(s: pd.Series) -> bool:
    if ptypes.is_datetime64_any_dtype(s):
        return True
    if ptypes.is_numeric_dtype(s) or ptypes.is_bool_dtype(s):
        return False
    v = s.dropna().astype(str).iloc[:DATE_SCAN_ROWS]
    if v.empty or v.str.match(_DATE_START).mean() < DATE_SHARE:
        return False
    parsed = pd.to_datetime(v, errors="coerce", format="mixed")
    return bool(parsed.notna().mean() >= DATE_SHARE)


def is_numeric(s: pd.Series) -> bool:
    return ptypes.is_numeric_dtype(s) or ptypes.is_bool_dtype(s)


# ---------------------------------------------------------------- transforms
# Module-level functions (not lambdas) so a fitted pipeline can be pickled later.


def _to_float(X):
    return pd.DataFrame(X).astype("float64")


def _to_object(X):
    """Strings for every present value, np.nan for missing: what the imputer and encoder expect."""
    X = pd.DataFrame(X)
    vals = X.to_numpy(dtype=object)
    missing = pd.isna(X).to_numpy()
    out = np.empty(X.shape, dtype=object)
    out[missing] = np.nan
    out[~missing] = [str(v) for v in vals[~missing]]
    return out


def to_datetime(s: pd.Series) -> pd.Series:
    if ptypes.is_datetime64_any_dtype(s):
        return s
    return pd.to_datetime(s.astype("object"), errors="coerce", format="mixed")


def _date_parts(X):
    X = pd.DataFrame(X)
    out = {}
    for c in X.columns:
        d = to_datetime(X[c])
        out[f"{c}_year"] = d.dt.year.astype("float64")
        out[f"{c}_month"] = d.dt.month.astype("float64")
        out[f"{c}_weekday"] = d.dt.dayofweek.astype("float64")
    return pd.DataFrame(out, index=X.index)


def _date_part_names(_transformer, input_features):
    return np.array([f"{c}_{p}" for c in input_features for p in ("year", "month", "weekday")], dtype=object)


# ---------------------------------------------------------------- the plan


def _pct_missing(s: pd.Series) -> str:
    n = int(s.isna().sum())
    if n == 0:
        return "No missing values."
    return f"{n:,} missing ({100 * n / len(s):.1f}%)."


def plan_column(name: str, s: pd.Series) -> dict:
    """One ColumnPlan row: {column, kind, action, reason}."""
    nunique = int(s.nunique(dropna=True))
    numeric = is_numeric(s)
    date = (not numeric) and is_date_like(s)
    kind = "numeric" if numeric else "date" if date else "categorical"

    if nunique <= 1:
        what = "no values at all" if nunique == 0 else "the same value in every row"
        return {"column": name, "kind": kind, "action": "drop",
                "reason": f"Has {what}, so it can't help a model tell rows apart. Left out."}
    if is_id_like(name, s):
        return {"column": name, "kind": kind, "action": "drop",
                "reason": "Looks like an ID: almost every row has a different value. IDs label rows; "
                          "they don't describe them. Left out."}
    if kind == "numeric":
        return {"column": name, "kind": kind, "action": "impute_scale",
                "reason": "Number. Gaps are filled with the middle value (median), then values are rescaled "
                          f"so every number column has a similar range. {_pct_missing(s)}"}
    if kind == "date":
        return {"column": name, "kind": kind, "action": "date_parts",
                "reason": "Date. Split into year, month and day of the week, which a model can use. "
                          f"{_pct_missing(s)}"}
    if nunique > MAX_CATEGORIES:
        return {"column": name, "kind": "text", "action": "drop",
                "reason": f"Free text or too many categories ({nunique:,} different values, more than "
                          f"{MAX_CATEGORIES}). Fathom doesn't read free text. Left out."}
    return {"column": name, "kind": kind, "action": "impute_onehot",
            "reason": f"Category ({nunique:,} different values). Gaps are filled with the most common value; "
                      f"each category becomes its own yes/no column, and very rare ones are grouped. "
                      f"{_pct_missing(s)}"}


def plan_preprocessing(df: pd.DataFrame, target: str, seed: int = 42):
    """Return (unfitted ColumnTransformer, list of ColumnPlan dicts) for every column except the target.

    `seed` is accepted for a uniform signature; nothing here is random.
    """
    del seed
    if target not in df.columns:
        raise KeyError(f'The target column "{target}" is not in the data.')
    report = [plan_column(c, df[c]) for c in df.columns if c != target]
    by_action: dict[str, list[str]] = {}
    for row in report:
        by_action.setdefault(row["action"], []).append(row["column"])

    numeric = Pipeline([
        ("to_float", FunctionTransformer(_to_float, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("to_text", FunctionTransformer(_to_object, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=RARE_CATEGORY_SHARE,
                                 sparse_output=False)),
    ])
    dates = Pipeline([
        ("parts", FunctionTransformer(_date_parts, feature_names_out=_date_part_names)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    steps = []
    for action, pipe in (("impute_scale", numeric), ("impute_onehot", categorical), ("date_parts", dates)):
        if by_action.get(action):
            steps.append((action, pipe, by_action[action]))
    transformer = ColumnTransformer(steps, remainder="drop", verbose_feature_names_out=False)
    return transformer, report


# ---------------------------------------------------------------- the shared fitted preprocessor (M5)


def fitted_preprocessor(state: dict):
    """The preprocessor fitted ONCE on the whole training split (never the holdout), cached in state.

    Every model's final refit and the PCA projection share it, so a point in PCA space maps back
    (inverse PCA) into exactly the feature space each final model was trained on. Cross-validation
    still clones and refits the preprocessor inside every fold, so validation rows never leak.
    """
    if state.get("fitted_preprocessor") is not None and state.get("fitted_preprocessor_src") is state["transformer"]:
        return state["fitted_preprocessor"]
    from sklearn.base import clone

    df, target = state["df"], state["target"]
    train_idx = np.asarray(state["split"][0])
    prep = clone(state["transformer"]).fit(df.drop(columns=[target]).iloc[train_idx])
    state["fitted_preprocessor"] = prep
    state["fitted_preprocessor_src"] = state["transformer"]
    return prep
