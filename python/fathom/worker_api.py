"""The functions the Pyodide worker calls. Each returns a JSON string (`project` and `boundary` also
return raw bytes for their arrays).

State (the DataFrame, target, seed, holdout split, preprocessing plan, preflight findings, fitted
models and the fitted projection) lives in this module between calls, so later steps reuse the same
split and plan.
"""

from __future__ import annotations

import io
import json
import time

import numpy as np
import pandas as pd

from .boundary import boundary as run_boundary
from . import export
from . import mlp_shell
from .explain import explain_row
from .preflight import make_holdout_split, run_preflight
from .preprocess import plan_preprocessing
from .project import ProjectError
from .project import project as run_project
from .regression import RegressionTargetError, regression_split, target_values
from .search import SearchError, run_search
from .terrain import run_terrain


class FathomError(Exception):
    """An error whose message is safe and readable to show a beginner as-is."""


STATE: dict = {}


def _json(obj) -> str:
    return json.dumps(obj, allow_nan=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))


TASKS = ("classification", "regression")


def load_csv(csv_text: str, target: str, seed: int, task: str = "classification") -> str:
    """`task` (M10a): "classification" (the default, as before M10) or "regression"."""
    STATE.clear()
    task = "classification" if task is None else str(task)
    if task not in TASKS:
        raise FathomError(f'Unknown task "{task}": use "classification" or "regression".')
    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception as e:  # pandas raises many types; the message is what matters
        raise FathomError(f"Python couldn't read the CSV: {e}") from e
    if target not in df.columns:
        raise FathomError(f'The target column "{target}" was not found in the CSV.')
    missing_target = int(df[target].isna().sum())
    keep = df[target].notna().to_numpy()
    df = df[keep].reset_index(drop=True)
    if len(df) < 2:
        raise FathomError("Fewer than 2 rows have a value in the target column.")
    seed = int(seed)
    if task == "regression":
        try:
            y = target_values(df[target])
        except RegressionTargetError as e:
            raise FathomError(str(e)) from e
        df[target] = y  # numbers from here on, so every later step sees the same values
        split = regression_split(y, seed)
    else:
        split = make_holdout_split(df[target], seed)
    # source_rows: each kept row's position among the CSV's data rows, so the cloud can name it.
    STATE.update(df=df, target=target, seed=seed, split=split, task=task,
                 source_rows=np.flatnonzero(keep), csv_rows=int(len(keep)))
    return _json({"rows": int(len(df)), "columns": int(df.shape[1]), "droppedMissingTarget": missing_target,
                  "task": task})


def preflight(progress=None) -> str:
    if "df" not in STATE:
        raise FathomError("No data loaded yet. Load a CSV first.")
    t0 = time.perf_counter()
    df, target, seed = STATE["df"], STATE["target"], STATE["seed"]
    report_progress = (lambda stage, pct: progress(stage, float(pct))) if progress else None
    findings = run_preflight(df, target, seed, progress=report_progress, split=STATE["split"],
                             task=STATE.get("task", "classification"))
    transformer, columns = plan_preprocessing(df, target, seed)
    STATE["transformer"] = transformer
    STATE["findings"] = findings
    STATE["columns"] = columns
    STATE.pop("models", None)
    STATE.pop("results", None)
    STATE.pop("export", None)
    STATE.pop("projection", None)
    STATE.pop("fitted_preprocessor", None)
    STATE.pop("fitted_preprocessor_src", None)
    STATE.pop("explain", None)
    STATE.pop("mlp_matrices", None)
    ms = (time.perf_counter() - t0) * 1000
    return _json({"findings": findings, "columns": columns, "rows": int(len(df)), "ms": round(ms, 1)})


def search(models_json: str, cv_folds: int, budget_seconds: float, progress=None, terrain_json: str | None = None) -> str:
    """`models_json` is a JSON list of family names. `progress(stage, pct, partial_json_or_None)`.

    With `terrain_json` (a JSON object {"gridSize": n}, M6b) this tunes ONE family on a hyperparameter
    grid instead: each finished trial is a partial with kind "trial", and the result is a TerrainPayload.
    """
    if "transformer" not in STATE:
        raise FathomError("Run the pre-flight checks first, then train models.")
    models = json.loads(models_json)
    terrain = json.loads(terrain_json) if terrain_json else None

    def report(stage, pct, partial=None):
        if progress:
            progress(stage, float(pct), None if partial is None else _json(partial))

    if terrain is None:
        STATE.pop("mlp_matrices", None)  # a new search: matrices from an earlier one no longer fit (M12)
    try:
        if terrain is not None:
            if not isinstance(terrain, dict):
                raise FathomError("The terrain request must be an object like {\"gridSize\": 6}.")
            if not isinstance(models, list) or len(models) != 1:
                raise FathomError("Tuning works on exactly one model family at a time.")
            payload = run_terrain(STATE, str(models[0]), terrain.get("gridSize", 6), int(cv_folds),
                                  float(budget_seconds), report)
        else:
            payload = run_search(STATE, models, int(cv_folds), float(budget_seconds), report)
    except SearchError as e:
        raise FathomError(str(e)) from e
    return _json(payload)


def project(method: str, dims: int = 3):
    """Returns (json, bytes): the ProjectPayload without `values`, and `values` as raw float32 bytes.
    Regression (M10b): (json, values bytes, target bytes), both float32.

    The worker turns the bytes into a Float32Array and transfers it, instead of sending nested lists.
    """
    try:
        payload = run_project(STATE, str(method), int(dims))
    except ProjectError as e:
        raise FathomError(str(e)) from e
    values = payload.pop("values")
    if payload.get("task") == "regression":
        target = payload.pop("target")
        return _json(payload), values.tobytes(), target.tobytes()
    return _json(payload), values.tobytes()


def boundary(model_id: str, grid_size: int):
    """Returns (json, cellClass, cellConfidence, pointPred, pointCorrect): the BoundaryPayload without
    its arrays, then each array as raw bytes (uint8, float32, uint8, uint8). The worker turns them into
    typed arrays and transfers them. Regression (M10b): (json, cellValue, pointPred, pointError), all float32."""
    try:
        payload = run_boundary(STATE, str(model_id), int(grid_size))
    except ProjectError as e:
        raise FathomError(str(e)) from e
    keys = (("cellValue", "pointPred", "pointError") if payload.get("task") == "regression"
            else ("cellClass", "cellConfidence", "pointPred", "pointCorrect"))
    arrays = [payload.pop(k) for k in keys]
    return (_json(payload), *(np.ascontiguousarray(a).tobytes() for a in arrays))


def predict_row(model_id: str, row_json: str) -> str:
    """`row_json`: a JSON object of original values; the optional key `__rowId` names a loaded row.
    Returns the PredictRowPayload (M6a; RegPredictRowPayload for regression, M10b) as JSON."""
    try:
        row = json.loads(row_json)
    except ValueError as e:
        raise FathomError("The row to explain wasn't valid JSON.") from e
    if not isinstance(row, dict):
        raise FathomError("The row to explain must be a set of column values.")
    try:
        payload = explain_row(STATE, str(model_id), row)
    except ProjectError as e:
        raise FathomError(str(e)) from e
    return _json(payload)


def export_prepare(model_id: str):
    """Export step 1 (M7a), after the exporter packages are installed: convert the model to ONNX.

    Returns (json, onnx bytes, or b"" when conversion failed). The JSON is the candidate without its
    bytes: {"ok", "reason"?, "inputs", "outputs", "opset", "parity": {"rows", "labels", "proba"}}. The
    worker runs the ONNX file on `parity.rows` with onnxruntime-web and compares, then calls
    `export_finish` with the result. Regression (M10b): `parity` is {"rows", "values", "tolerance"} and
    the worker compares predicted values instead of classes."""
    try:
        try:
            cand = export.onnx_candidate(STATE, str(model_id))
        except ImportError as e:
            cand = {"ok": False, "reason": f"The ONNX converter couldn't be loaded ({e})."}
    except ProjectError as e:
        raise FathomError(str(e)) from e
    STATE["export"] = {"modelId": str(model_id), "candidate": cand}
    return _json({k: v for k, v in cand.items() if k != "onnx"}), cand.get("onnx", b"")


def export_finish(model_id: str, status_json: str, commit: str = "dev"):
    """Export step 2: every file of the bundle. `status_json` is the parity result from the worker
    ({"ok": true, "parityRows", "maxProbaDiff"} or {"ok": false, "reason"}); model.onnx is included only
    when it is ok AND `export_prepare` made a candidate for this model.

    Regression: {"ok": true, "parityRows", "maxAbsDiff", "tolerance"} instead.

    Returns (json {"names": [...], "onnx": {...}}, bytes of each file in that order)."""
    status = json.loads(status_json)
    held = STATE.get("export") or {}
    candidate = held.get("candidate") if held.get("modelId") == str(model_id) else None
    try:
        files = export.bundle_files(STATE, str(model_id), candidate, status, str(commit))
    except ProjectError as e:
        raise FathomError(str(e)) from e
    onnx = json.loads(next(b for n, b in files if n == "metadata.json"))["onnx"]
    return (_json({"names": [n for n, _ in files], "onnx": onnx}), *(b for _, b in files))


def matrices(cv_folds: int, max_rows: int):
    """M12: the network's training data. Returns (json, bytes...): the MatricesPayload head, then float32 bytes
    for each fold's Xtr, ytr, Xva and the final X and y (mlp_shell.matrices). Call it after `search`."""
    if "transformer" not in STATE:
        raise FathomError("Run the pre-flight checks first, then train models.")
    try:
        head, bufs = mlp_shell.matrices(STATE, int(cv_folds), int(max_rows))
    except mlp_shell.ShellError as e:
        raise FathomError(str(e)) from e
    return (_json(head), *bufs)


def register_external(head_json: str, data) -> str:
    """M12: load a network trained in TF.js into its scikit-learn copy and score it. `data`: float32 bytes (a JS
    Uint8Array arrives as a proxy with `to_bytes`). Returns {"result": ModelResult, "tooGood": ...} as JSON."""
    raw = data.to_bytes() if hasattr(data, "to_bytes") else bytes(data)
    try:
        payload = mlp_shell.register_external(STATE, json.loads(head_json), raw)
    except mlp_shell.ShellError as e:
        raise FathomError(str(e)) from e
    return _json(payload)
