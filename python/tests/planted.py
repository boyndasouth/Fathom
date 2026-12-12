"""Datasets with planted problems, built in code with a fixed seed.

Run directly to save the combined one as a CSV for a browser check:
    python python/tests/planted.py planted.csv
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

SEED = 42
ROWS = 2000


def base(seed: int = SEED, rows: int = ROWS, weights=None, flip_y: float = 0.05) -> pd.DataFrame:
    """A clean, learnable dataset: 6 number columns, a category and a date. Target is "target"."""
    X, y = make_classification(n_samples=rows, n_features=6, n_informative=3, n_redundant=1,
                               flip_y=flip_y, class_sep=1.0, weights=weights, random_state=seed)
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(X.round(4), columns=[f"f{i}" for i in range(X.shape[1])])
    df["colour"] = rng.choice(["red", "green", "blue", "grey"], size=rows)
    df["signup"] = (pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 1500, rows), unit="D")).strftime("%Y-%m-%d")
    df.loc[rng.choice(rows, rows // 20, replace=False), "f1"] = np.nan  # some gaps, which is normal
    df["target"] = np.where(y == 1, "yes", "no")
    return df


def with_leak(seed: int = SEED) -> pd.DataFrame:
    """`leaky` is the target (as 0/1) with 1% of values replaced by random noise."""
    df = base(seed)
    rng = np.random.default_rng(seed + 1)
    leak = (df["target"] == "yes").astype(float).to_numpy(copy=True)
    noisy = rng.choice(len(df), len(df) // 100, replace=False)
    leak[noisy] = rng.random(len(noisy))
    df.insert(0, "leaky", leak.round(3))
    return df


def with_duplicates(seed: int = SEED, share: float = 0.05) -> pd.DataFrame:
    """5% of the final rows are exact copies of other rows."""
    df = base(seed)
    n_dup = int(round(share * len(df) / (1 - share)))
    copies = df.sample(n=n_dup, random_state=seed)
    return pd.concat([df, copies]).sample(frac=1, random_state=seed).reset_index(drop=True)


def with_id(seed: int = SEED) -> pd.DataFrame:
    df = base(seed)
    df.insert(0, "id", np.arange(1, len(df) + 1))
    return df


def with_rare_class(seed: int = SEED) -> pd.DataFrame:
    """Smallest class is 1% of rows (20 of 2000)."""
    df = base(seed, weights=[0.99], flip_y=0.0)
    counts = df["target"].value_counts()
    assert counts.min() / len(df) < 0.02, counts
    return df


def combined(seed: int = SEED) -> pd.DataFrame:
    """Every problem at once: leak, 5% duplicates (with fresh IDs), an id column, 1% minority class."""
    df = base(seed, weights=[0.99], flip_y=0.0)
    rng = np.random.default_rng(seed + 1)
    leak = (df["target"] == "yes").astype(float).to_numpy(copy=True)
    noisy = rng.choice(len(df), len(df) // 100, replace=False)
    leak[noisy] = rng.random(len(noisy))
    df["leaky"] = leak.round(3)
    copies = df.sample(n=int(round(0.05 * len(df) / 0.95)), random_state=seed)
    df = pd.concat([df, copies]).sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "id", np.arange(1, len(df) + 1))
    return df


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "planted.csv"
    combined().to_csv(out, index=False)
    print(f"Wrote {out}")
