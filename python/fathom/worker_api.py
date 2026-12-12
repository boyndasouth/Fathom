"""The functions the Pyodide worker calls. Each returns a JSON string.

State (the DataFrame, target, seed, holdout split, preprocessing plan, preflight findings and
fitted models) lives in this module between calls, so later steps reuse the same split and plan.
"""

from __future__ import annotations

import io
import json
import time

import pandas as pd

from .preflight import make_holdout_split, run_preflight
from .preprocess import plan_preprocessing
from .search import SearchError, run_search


class FathomError(Exception):
    """An error whose message is safe and readable to show a beginner as-is."""


STATE: dict = {}


def _json(obj) -> str:
    return json.dumps(obj, allow_nan=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_csv(csv_text: str, target: str, seed: int) -> str:
    STATE.clear()
    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception as e:  # pandas raises many types; the message is what matters
        raise FathomError(f"Python couldn't read the CSV: {e}") from e
    if target not in df.columns:
        raise FathomError(f'The target column "{target}" was not found in the CSV.')
    missing_target = int(df[target].isna().sum())
    df = df[df[target].notna()].reset_index(drop=True)
    if len(df) < 2:
        raise FathomError("Fewer than 2 rows have a value in the target column.")
    seed = int(seed)
    STATE.update(df=df, target=target, seed=seed, split=make_holdout_split(df[target], seed))
    return _json({"rows": int(len(df)), "columns": int(df.shape[1]), "droppedMissingTarget": missing_target})


def preflight(progress=None) -> str:
    if "df" not in STATE:
        raise FathomError("No data loaded yet. Load a CSV first.")
    t0 = time.perf_counter()
    df, target, seed = STATE["df"], STATE["target"], STATE["seed"]
    report_progress = (lambda stage, pct: progress(stage, float(pct))) if progress else None
    findings = run_preflight(df, target, seed, progress=report_progress, split=STATE["split"])
    transformer, columns = plan_preprocessing(df, target, seed)
    STATE["transformer"] = transformer
    STATE["findings"] = findings
    STATE.pop("models", None)
    ms = (time.perf_counter() - t0) * 1000
    return _json({"findings": findings, "columns": columns, "rows": int(len(df)), "ms": round(ms, 1)})


def search(models_json: str, cv_folds: int, budget_seconds: float, progress=None) -> str:
    """`models_json` is a JSON list of family names. `progress(stage, pct, partial_json_or_None)`."""
    if "transformer" not in STATE:
        raise FathomError("Run the pre-flight checks first, then train models.")
    models = json.loads(models_json)

    def report(stage, pct, partial=None):
        if progress:
            progress(stage, float(pct), None if partial is None else _json(partial))

    try:
        payload = run_search(STATE, models, int(cv_folds), float(budget_seconds), report)
    except SearchError as e:
        raise FathomError(str(e)) from e
    return _json(payload)
