"""Export (M7a): a downloadable bundle for one trained model.

Always in the bundle (`export_bundle` / `bundle_files`):
- model.pkl: the fitted Pipeline([("prep", shared preprocessor), ("est", estimator)]), pickled.
- fathom/__init__.py, fathom/preprocess.py: the preprocessing steps the pickle refers to by name
  (`fathom.preprocess._to_float`, ...), so the pickle loads without installing Fathom.
- score.py: `python score.py input.csv > predictions.csv` (predicted class + one probability per
  class); `python score.py --check training.csv` re-scores the held-out rows and compares them with
  the predictions Fathom made in the browser.
- requirements.txt (pinned to the versions that trained the model), metadata.json, README.md (a
  plain model card).

Only when conversion AND the parity check pass:
- model.onnx and onnx_inputs.json (each input's name, type, shape and source column).

ONNX conversion (`onnx_candidate`). The fitted pipeline contains Python-only steps (FunctionTransformer
wrappers and the date-parts step), which skl2onnx can't convert. It converts a MIRROR of the fitted
pipeline instead, built from the same fitted objects:
- one input per used column, shape [N, 1]: numbers as float64 (missing = NaN), categories as strings
  (missing = ""), and each date column as three float64 inputs `<column>__year`, `__month`,
  `__weekday` (Monday = 0), worked out BEFORE the graph by the caller (onnx_inputs.json says so);
- numeric imputation and scaling are re-expressed as IsNaN/Where and Sub/Div in float64, so they
  round exactly like numpy (ONNX's own Imputer has no float64 kernel in onnxruntime, and its Scaler
  multiplies by 1/std, which is off by one unit in the last place often enough to flip a tree split).
  skl2onnx then casts the joined features to float32 for the estimator, as sklearn's trees also do.
The candidate ships only if it agrees with Python on PARITY_ROWS held-out rows: same predicted class
on every row, and every probability within PARITY_PROBA_TOL. M10b, regression: every predicted value
within REG_PARITY_REL_TOL × the training target's standard deviation (no tie rule), the model's single
output is "prediction", score.py writes a `prediction` column, and metadata.json and the model card
carry `task: "regression"` and R², RMSE and MAE. Classification bundles are unchanged. M11: SVR gets the
same float32 cast as tree regressors (onnxruntime has no float64 SVMRegressor); SVC converts as it is
(its ONNX label follows `predict`, like scikit-learn's). In the browser the check runs in
onnxruntime-web, on inputs built by the same TypeScript code the test-a-row form uses
(src/data/onnxFeeds.ts); on desktop it runs in onnxruntime with `feeds_from_records` below, which
follows the same rules.
"""

from __future__ import annotations

import calendar
import copy
import io
import json
import math
import pickle
import platform
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, is_regressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR

from . import preprocess, search
from .preflight import labels
from .project import ProjectError, _json_value, is_regression

PARITY_ROWS = 200
PARITY_PROBA_TOL = 1e-4
# A row is a tie when Python's top two probabilities are equal to within this. Its class is a coin toss
# either engine may call differently, so the class check skips it (and counts it); probabilities are
# still compared on every row.
TIE_TOL = 1e-9
# Regression: largest allowed |ONNX − Python| as a share of the training target's standard deviation.
REG_PARITY_REL_TOL = 1e-4
ONNX_OPSET = 17  # default ONNX domain
ONNX_ML_OPSET = 3  # ai.onnx.ml
# Installed with micropip in the browser on the first export (src/worker/pyodide.worker.ts pins the
# same versions). SPIKE A (M0) found that `packaging` must be installed explicitly.
EXPORTER_PACKAGES = ("packaging", "onnx==1.23.2", "skl2onnx==1.21.0")
DATE_PARTS = ("year", "month", "weekday")
DATE_SEP = "__"

LIMITS_TEXT = [
    "It only knows the columns it was trained on. A column that is missing from new data, or new "
    "categories it never saw, make its answers less reliable (unseen categories are treated as "
    "\"none of the known ones\").",
    "Its scores come from rows like the ones it was trained on. On data from a different time, place "
    "or source it may do worse.",
    "It predicts a class and how sure it is. It does not explain why; Fathom's error explorer does that "
    "in the browser.",
]

REG_LIMITS_TEXT = [
    LIMITS_TEXT[0],
    LIMITS_TEXT[1],
    "It predicts one number per row, with no range or error bar. The held-out RMSE above is the typical size "
    "of its errors. It does not explain why; Fathom's error explorer does that in the browser.",
    "Fathom did not transform the target (for example with a log), so a very skewed target is predicted as it "
    "is; large values may be predicted less well.",
]


class ExportError(ProjectError):
    """A readable problem with an export request."""


# ---------------------------------------------------------------- ONNX-friendly steps


class NanFill(BaseEstimator, TransformerMixin):
    """Fitted SimpleImputer(median) for numbers, re-expressed so it converts to float64 ONNX ops."""

    def __init__(self, statistics=None):
        self.statistics = statistics

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.where(np.isnan(X), np.asarray(self.statistics, dtype=np.float64), X)


class ExactScale(BaseEstimator, TransformerMixin):
    """Fitted StandardScaler as (x - mean) / scale, the same operations numpy does."""

    def __init__(self, mean=None, scale=None):
        self.mean = mean
        self.scale = scale

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean) / self.scale


_REGISTERED = False


def _register_converters() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    from skl2onnx import update_registered_converter
    from skl2onnx.algebra.onnx_ops import OnnxDiv, OnnxIsNaN, OnnxSub, OnnxWhere
    from skl2onnx.common.data_types import FloatTensorType

    def dtype_of(var):
        return np.float32 if isinstance(var.type, FloatTensorType) else np.float64

    def same_shape(n_of):
        def calc(operator):
            operator.outputs[0].type = operator.inputs[0].type.__class__([None, n_of(operator.raw_operator)])
        return calc

    def nan_fill(scope, operator, container):
        X, v = operator.inputs[0], container.target_opset
        stats = np.asarray(operator.raw_operator.statistics, dtype=dtype_of(X)).reshape(1, -1)
        OnnxWhere(OnnxIsNaN(X, op_version=v), stats, X, op_version=v,
                  output_names=operator.outputs[:1]).add_to(scope, container)

    def exact_scale(scope, operator, container):
        X, v, op = operator.inputs[0], container.target_opset, operator.raw_operator
        mean = np.asarray(op.mean, dtype=dtype_of(X)).reshape(1, -1)
        scale = np.asarray(op.scale, dtype=dtype_of(X)).reshape(1, -1)
        OnnxDiv(OnnxSub(X, mean, op_version=v), scale, op_version=v,
                output_names=operator.outputs[:1]).add_to(scope, container)

    update_registered_converter(NanFill, "FathomNanFill", same_shape(lambda o: len(o.statistics)), nan_fill)
    update_registered_converter(ExactScale, "FathomExactScale", same_shape(lambda o: len(o.mean)), exact_scale)
    _REGISTERED = True


def _numeric_steps(steps: list) -> list:
    """Drop the leading Python-only step; swap the imputer and scaler for their exact ONNX forms."""
    out = []
    for name, step in steps[1:]:
        if name == "impute":
            step = NanFill(np.asarray(step.statistics_, dtype=np.float64))
        elif name == "scale":
            mean = np.zeros(step.n_features_in_) if step.mean_ is None else np.asarray(step.mean_, dtype=np.float64)
            scale = np.ones(step.n_features_in_) if step.scale_ is None else np.asarray(step.scale_, dtype=np.float64)
            step = ExactScale(mean, scale)
        out.append((name, step))
    return out


def date_input_name(column: str, part: str) -> str:
    return f"{column}{DATE_SEP}{part}"


def mirror(pipe: Pipeline) -> tuple[Pipeline, list[dict]]:
    """(ONNX-convertible copy of the fitted pipeline, one input description per ONNX input)."""
    prep = copy.deepcopy(pipe.named_steps["prep"])
    est = pipe.named_steps["est"]
    inputs: list[dict] = []
    new_transformers = []
    for name, sub, cols in prep.transformers_:
        if name == "remainder" or isinstance(sub, str):
            new_transformers.append((name, sub, cols))
            continue
        cols = [str(c) for c in cols]
        steps = list(sub.steps)
        if name == "impute_onehot":
            imputer = steps[1][1]
            imputer.missing_values = ""  # ONNX strings can't be NaN: a missing category is sent as ""
            for c in cols:
                inputs.append({"column": c, "kind": "category", "type": "string", "missing": ""})
            new_transformers.append((name, Pipeline(steps[1:]), cols))
        elif name == "impute_scale":
            for c in cols:
                inputs.append({"column": c, "kind": "number", "type": "float64", "missing": "NaN"})
            new_transformers.append((name, Pipeline(_numeric_steps(steps)), cols))
        elif name == "date_parts":
            parts = []
            for c in cols:
                for p in DATE_PARTS:
                    parts.append(date_input_name(c, p))
                    inputs.append({"column": c, "kind": "date_part", "part": p, "type": "float64", "missing": "NaN"})
            new_transformers.append((name, Pipeline(_numeric_steps(steps)), parts))
        else:
            raise ExportError(f'Fathom doesn\'t know how to export the preprocessing step "{name}".')
    prep.transformers_ = new_transformers
    for spec in inputs:
        spec["name"] = date_input_name(spec["column"], spec["part"]) if spec["kind"] == "date_part" else spec["column"]
    names = [s["name"] for s in inputs]
    if len(set(names)) != len(names):
        dup = next(n for n in names if names.count(n) > 1)
        raise ExportError(f'Two ONNX inputs would both be called "{dup}" (a column has the same name as a date part).')
    if not inputs:
        raise ExportError("The model uses no columns, so there is nothing to put in an ONNX file.")
    return Pipeline([("prep", prep), ("est", est)]), inputs


def _is_trees(est) -> bool:
    return hasattr(est, "estimators_") or hasattr(est, "tree_") or hasattr(est, "_predictors")


def plain_reason(e: Exception) -> str:
    """A short, readable reason for a failed conversion."""
    msg = str(e).strip().splitlines()[0] if str(e).strip() else ""
    if isinstance(e, ExportError):
        return str(e)
    if isinstance(e, ImportError) and (e.name or "").split(".")[0] in ("skl2onnx", "onnx"):
        return "The ONNX converter (skl2onnx and onnx) isn't installed."
    if "shape calculator" in msg or "converter" in msg.lower() and "unable to find" in msg.lower():
        m = re.search(r"type '?<?class '([\w.]+)'", msg) or re.search(r"for type '?([\w.]+)'?", msg)
        kind = m.group(1).rsplit(".", 1)[-1] if m else "this kind of model"
        return f"The ONNX converter (skl2onnx) has no converter for {kind}."
    return f"Converting to ONNX failed ({type(e).__name__}: {msg[:200]})."


def _match_output_cast(onx, index: int = 0) -> None:
    """kNN regressor fix (M10b): when the preprocessing hands float32 to the estimator (any category or date
    column), skl2onnx casts the neighbours' targets to float32 before the final ReduceMean but still declares
    a float64 output, and onnxruntime refuses the file. If the output's producer reads a Cast to float32 and
    the output is declared float64, cast to float64 instead (the stored targets are float64, so nothing is
    lost). Any graph without that exact shape is left alone.

    M11: SVC's probabilities (output `index` 1) end in the same Cast-to-float32 under a float64 output
    when a category column is present (Penguins), so it gets the same fix; the probabilities come out of
    the SVMClassifier as float32, so nothing is lost."""
    from onnx import TensorProto

    out = onx.graph.output[index]
    if out.type.tensor_type.elem_type != TensorProto.DOUBLE:
        return
    producer = {o: n for n in onx.graph.node for o in n.output}
    last = producer.get(out.name)
    if last is None or not last.input:
        return
    # kNN: the Cast feeds the output's producer. SVC (index 1): the Cast writes the output itself.
    cast = last if index > 0 else producer.get(last.input[0])
    if cast is None or cast.op_type != "Cast":
        return
    for a in cast.attribute:
        if a.name == "to" and a.i == TensorProto.FLOAT:
            a.i = TensorProto.DOUBLE


def convert(pipe: Pipeline) -> tuple[bytes, list[dict], dict]:
    """(model.onnx bytes, input descriptions with their final names, output description).
    Raises on failure (use `plain_reason` for the message)."""
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import DoubleTensorType, StringTensorType

    _register_converters()
    est = pipe.named_steps["est"]
    model, inputs = mirror(pipe)
    if is_regressor(est) and (_is_trees(est) or isinstance(est, SVR)):
        # Tree regressors: skl2onnx keeps float64 into a TreeEnsembleRegressor, whose float64 output
        # onnxruntime rejects. scikit-learn's trees compare float32 features anyway, so cast first.
        # SVR (M11): onnxruntime has no float64 SVMRegressor at all; the cast costs about 1e-5 of the
        # target's spread, which the parity check measures.
        from skl2onnx.sklapi import CastTransformer

        model = Pipeline([("prep", model.named_steps["prep"]), ("cast", CastTransformer(dtype=np.float32)),
                          ("est", est)])
    initial = [(s["name"], StringTensorType([None, 1]) if s["type"] == "string" else DoubleTensorType([None, 1]))
               for s in inputs]
    reg = is_regressor(est)
    onx = to_onnx(model, initial_types=initial, options=None if reg else {id(est): {"zipmap": False}},
                  target_opset={"": ONNX_OPSET, "ai.onnx.ml": ONNX_ML_OPSET})
    graph_inputs = [i.name for i in onx.graph.input]
    if len(graph_inputs) != len(inputs):
        raise ExportError("The ONNX file has a different number of inputs than the model has columns.")
    for spec, name in zip(inputs, graph_inputs):
        spec["name"] = name
        spec["shape"] = ["N", 1]
    outs = [o.name for o in onx.graph.output]
    if reg:
        if len(outs) < 1:
            raise ExportError("The ONNX file has no output.")
        _match_output_cast(onx)
        return onx.SerializeToString(), inputs, {"prediction": outs[0]}
    if len(outs) < 2:
        raise ExportError("The ONNX file doesn't output class probabilities.")
    classes = [str(c) for c in est.classes_]
    outputs = {"label": outs[0], "probabilities": outs[1], "classes": classes}
    if isinstance(est, SVC):
        _match_output_cast(onx, 1)
        # SVC's probabilities are float64 (onnx_inputs.json says so). Other families keep the doc's
        # "float32", as before M11 (it is float64 for them too on numbers-only data: see docs/spikes.md).
        from onnx import TensorProto

        kind = onx.graph.output[1].type.tensor_type.elem_type
        outputs["probabilitiesType"] = "float64" if kind == TensorProto.DOUBLE else "float32"
    return onx.SerializeToString(), inputs, outputs


# ---------------------------------------------------------------- feeds (same rules as src/data/onnxFeeds.ts)

_ISO = re.compile(r"^\s*(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")
_MDY = re.compile(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})")


def date_parts_of(value) -> tuple[float, float, float]:
    """(year, month, weekday with Monday = 0) for "YYYY-MM-DD..." or "MM/DD/YYYY..." (day first when the
    first number can't be a month); NaN for anything else. Matches pandas for these forms."""
    nan = (math.nan, math.nan, math.nan)
    if value is None or not isinstance(value, str):
        return nan
    m = _ISO.match(value)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m = _MDY.match(value)
        if not m:
            return nan
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        mo, d = (b, a) if a > 12 and b <= 12 else (a, b)
    if not (1 <= mo <= 12) or not (1 <= d <= calendar.monthrange(y, mo)[1]):
        return nan
    return float(y), float(mo), float(calendar.weekday(y, mo, d))


def number_of(value) -> float:
    if value is None:
        return math.nan
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if s.lower() == "true":
        return 1.0
    if s.lower() == "false":
        return 0.0
    try:
        return float(s) if s else math.nan
    except ValueError:
        return math.nan


def feeds_from_records(inputs: list[dict], records: list[dict]) -> dict[str, np.ndarray]:
    """ONNX feeds for rows of original values (JSON-style: str, number or None)."""
    out = {}
    for spec in inputs:
        col = spec["column"]
        vals = [r.get(col) for r in records]
        if spec["kind"] == "category":
            arr = np.array([["" if v is None or v == "" else str(v)] for v in vals], dtype=object)
        elif spec["kind"] == "number":
            arr = np.array([[number_of(v)] for v in vals], dtype=np.float64)
        else:
            k = DATE_PARTS.index(spec["part"])
            arr = np.array([[date_parts_of(v)[k]] for v in vals], dtype=np.float64)
        out[spec["name"]] = arr
    return out


# ---------------------------------------------------------------- the candidate and its parity check


def _model(state: dict, model_id: str) -> Pipeline:
    models = state.get("models") or {}
    if not models:
        raise ExportError("Train some models first, then export one.")
    if model_id not in models:
        raise ExportError(f'There is no trained model called "{model_id}". Pick one from the leaderboard.')
    return models[model_id]


def parity_rows(state: dict) -> tuple[list[int], pd.DataFrame]:
    """At most PARITY_ROWS held-out rows (the first ones of the seeded split): positions and values."""
    df, target = state["df"], state["target"]
    pos = [int(i) for i in np.asarray(state["split"][1])[:PARITY_ROWS]]
    return pos, df.drop(columns=[target]).iloc[pos]


def records_of(X: pd.DataFrame) -> list[dict]:
    return [{str(c): _json_value(v) for c, v in zip(X.columns, row)} for row in X.itertuples(index=False, name=None)]


def onnx_candidate(state: dict, model_id: str) -> dict:
    """{"ok": True, "onnx": bytes, "inputs", "outputs", "opset", "parity": {...}} or {"ok": False, "reason"}.

    `parity` holds the held-out rows' original values and Python's predictions for them; the caller
    runs the ONNX file on the same rows and keeps it only if `parity_result` says they agree."""
    pipe = _model(state, model_id)
    try:
        onnx_bytes, inputs, outputs = convert(pipe)
    except Exception as e:  # skl2onnx raises many types; the reason is what matters
        return {"ok": False, "reason": plain_reason(e)}
    _, X = parity_rows(state)
    trees = hasattr(pipe.named_steps["est"], "estimators_") or hasattr(pipe.named_steps["est"], "tree_") \
        or hasattr(pipe.named_steps["est"], "_predictors")
    if is_regression(state):
        return {"ok": True, "task": "regression", "onnx": onnx_bytes, "inputs": inputs, "outputs": outputs,
                "opset": ONNX_OPSET,
                "parity": {"rows": records_of(X), "values": [float(v) for v in pipe.predict(X)],
                           "tolerance": reg_tolerance(state),
                           "roundsBefore": "the trees" if trees else "the model"}}
    proba = np.asarray(pipe.predict_proba(X), dtype=np.float64)
    return {"ok": True, "onnx": onnx_bytes, "inputs": inputs, "outputs": outputs, "opset": ONNX_OPSET,
            "parity": {"rows": records_of(X), "labels": [str(p) for p in pipe.predict(X)],
                       "proba": [[float(p) for p in r] for r in proba],
                       "roundsBefore": "the trees" if trees else "the model"}}


def reg_tolerance(state: dict) -> float:
    """Largest allowed |ONNX − Python| for a regression model: REG_PARITY_REL_TOL × the training target's
    standard deviation (a tiny fixed floor when every training target is the same)."""
    y = state["df"][state["target"]].to_numpy(dtype=np.float64)[np.asarray(state["split"][0])]
    sd = float(np.std(y)) if len(y) else 0.0
    return float(REG_PARITY_REL_TOL * sd) if sd > 0 else 1e-9


def parity_result_regression(expected: dict, got_values) -> dict:
    """Compare Python's predicted values with the ONNX file's. {"ok", "parityRows", "maxAbsDiff", "tolerance", "reason"?}"""
    want = np.asarray(expected["values"], dtype=np.float64)
    got = np.asarray(got_values, dtype=np.float64).ravel()
    n, tol = len(want), float(expected["tolerance"])
    if len(got) != n:
        return {"ok": False, "parityRows": n, "maxAbsDiff": None, "tolerance": tol,
                "reason": "The ONNX file gave a different number of answers than Python."}
    diff = float(np.max(np.abs(got - want))) if n else 0.0
    if math.isnan(diff):
        diff = math.inf
    out = {"parityRows": n, "maxAbsDiff": diff, "tolerance": tol}
    if not diff <= tol:
        return {**out, "ok": False, "reason": rounding_reason(diff, expected.get("roundsBefore", "the model"))}
    return {**out, "ok": True}


def tied_rows(proba) -> list[int]:
    """Rows where Python's top two class probabilities are equal (within TIE_TOL)."""
    p = np.asarray(proba, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 2 or not len(p):
        return []
    top2 = np.sort(p, axis=1)[:, -2:]
    return [int(i) for i in np.flatnonzero(top2[:, 1] - top2[:, 0] <= TIE_TOL)]


def parity_result(expected: dict, got_labels, got_proba) -> dict:
    """Compare Python's predictions with the ONNX file's. {"ok", "parityRows", "maxProbaDiff", "reason"?}"""
    want_l = [str(x) for x in expected["labels"]]
    got_l = [x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(got_labels).ravel()]
    want_p = np.asarray(expected["proba"], dtype=np.float64)
    got_p = np.asarray(got_proba, dtype=np.float64)
    n = len(want_l)
    if len(got_l) != n or got_p.shape != want_p.shape:
        return {"ok": False, "parityRows": n, "maxProbaDiff": None,
                "reason": "The ONNX file gave a different number of answers than Python."}
    diff = float(np.max(np.abs(got_p - want_p))) if n else 0.0
    ties = set(tied_rows(want_p))
    out = {"parityRows": n, "maxProbaDiff": diff, "tiedRowsSkipped": len(ties)}
    if not diff <= PARITY_PROBA_TOL:
        return {**out, "ok": False, "reason": rounding_reason(diff, expected.get("roundsBefore", "the model"))}
    wrong_rows = [i for i, (a, b) in enumerate(zip(want_l, got_l)) if a != b and i not in ties]
    if wrong_rows:
        return {**out, "ok": False,
                "reason": f"Its predicted class differed from Python's on {len(wrong_rows)} of {n} held-out rows."}
    return {**out, "ok": True}


def rounding_reason(diff: float, before: str) -> str:
    """The plain reason when the ONNX file's probabilities drift past the limit (32-bit rounding)."""
    return (f"The ONNX format rounds numbers to 32-bit before {before}, which changed this model's "
            f"predictions by up to {diff:.2g}. The Python scorer is exact.")


def ties_note(n: int) -> str:
    """'3 tied rows skipped in the label check' (empty when there were none)."""
    return "" if not n else f"{n} tied {'row' if n == 1 else 'rows'} skipped in the label check"


def onnxruntime_check(candidate: dict) -> dict:
    """Desktop parity check with onnxruntime (not available in Pyodide; the browser uses onnxruntime-web)."""
    import onnxruntime as ort

    try:
        sess = ort.InferenceSession(candidate["onnx"], providers=["CPUExecutionProvider"])
        feeds = feeds_from_records(candidate["inputs"], candidate["parity"]["rows"])
        out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds)))
    except Exception as e:  # onnxruntime raises its own types; the reason is what matters
        msg = str(e).strip().splitlines()[0][:200] if str(e).strip() else type(e).__name__
        return {"ok": False, "parityRows": len(candidate["parity"]["rows"]),
                "reason": f"onnxruntime couldn't run the ONNX file ({msg})."}
    o = candidate["outputs"]
    if candidate.get("task") == "regression":
        return parity_result_regression(candidate["parity"], out[o["prediction"]])
    return parity_result(candidate["parity"], out[o["label"]], out[o["probabilities"]])


# ---------------------------------------------------------------- the bundle


def portable_pipeline(pipe: Pipeline) -> Pipeline:
    """A copy of the pipeline whose pickle loads on any computer.

    Nearest neighbours keeps a KD-tree (or ball tree) whose index arrays are sized for the platform
    that built it: 32-bit in the browser, and 64-bit Python refuses them ("Buffer dtype mismatch",
    found in the M7a cross-platform check, docs/spikes.md). The copy leaves the tree out (so a plain
    pickle.load gives a working brute-force model) and records which tree it had; score.py rebuilds
    the identical tree from the stored training rows (same rows + same leaf size = same tree)."""
    est = pipe.named_steps["est"]
    if getattr(est, "_fit_method", None) in ("kd_tree", "ball_tree") and getattr(est, "_tree", None) is not None:
        light = copy.copy(est)
        light._fathom_index = est._fit_method
        light._fit_method = "brute"
        light._tree = None
        return Pipeline([("prep", pipe.named_steps["prep"]), ("est", light)])
    return pipe



def _versions() -> dict:
    import scipy
    import sklearn

    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__}


def _columns(state: dict) -> list[dict]:
    plan = state.get("columns")
    if plan is None:
        plan = preprocess.plan_preprocessing(state["df"], state["target"])[1]
    return [{"name": str(c["column"]), "kind": c["kind"], "action": c["action"], "used": c["action"] != "drop"}
            for c in plan]


def self_check(state: dict, pipe: Pipeline) -> dict:
    """Held-out rows' ids (data rows of the loaded CSV, from 1) and Python's predictions for them."""
    pos, X = parity_rows(state)
    source = state.get("source_rows")
    ids = (np.asarray(source) if source is not None else np.arange(len(state["df"])))[pos] + 1
    if is_regression(state):
        y = state["df"][state["target"]].to_numpy(dtype=np.float64)
        return {"csvRows": int(state.get("csv_rows", len(state["df"]))), "rowIds": [int(i) for i in ids],
                "actual": [float(y[p]) for p in pos], "predicted": [float(v) for v in pipe.predict(X)],
                "tolerance": 1e-6 * max(1.0, float(np.max(np.abs(y))) if len(y) else 1.0)}
    y = labels(state["df"][state["target"]])
    proba = np.asarray(pipe.predict_proba(X), dtype=np.float64)
    return {"csvRows": int(state.get("csv_rows", len(state["df"]))), "rowIds": [int(i) for i in ids],
            "actual": [str(y[p]) for p in pos], "predicted": [str(p) for p in pipe.predict(X)],
            "proba": [[float(v) for v in r] for r in proba]}


def approximate_notes(state: dict, result: dict | None) -> list[str]:
    notes = []
    hold = len(np.asarray(state["split"][1]))
    notes.append(f"The held-out scores come from one split: {hold:,} rows (20%) kept aside and never used for "
                 "training. Another split would give slightly different numbers.")
    rows = state.get("search_rows")
    train = len(np.asarray(state["split"][0]))
    if rows and rows < train:
        notes.append(f"To keep training fast in the browser, the model learned from a seeded sample of {rows:,} of "
                     f"the {train:,} training rows.")
    if result and str(result.get("family", "")).startswith("svm"):
        used = min(rows or train, train)
        if used > search.SVM_MAX_ROWS:
            notes.append(f"Support vector machines get slow on more rows, so this model learned from a seeded sample "
                         f"of {search.SVM_MAX_ROWS:,} of those {used:,} rows.")
    if result and result.get("engine") == "tfjs":  # M12
        diff = result.get("shellMaxDiff")
        notes.append("This neural network was trained in TensorFlow.js in the browser. model.pkl holds an identical "
                     "scikit-learn copy (the same layers and weights)"
                     + (f", which matched TensorFlow.js within {diff:.2g}" if isinstance(diff, (int, float)) else "")
                     + ". Its cross-validation scores come from TensorFlow.js; every other number comes from the copy.")
    if result and result.get("note"):
        notes.append(str(result["note"]))
    return notes


def metadata(state: dict, model_id: str, onnx: dict, commit: str) -> dict:
    pipe = _model(state, model_id)
    est = pipe.named_steps["est"]
    result = (state.get("results") or {}).get(model_id) or {}
    target = state["target"]
    if is_regression(state):
        return _metadata_regression(state, model_id, pipe, est, result, onnx, commit)
    metrics = {k: result[k] for k in ("cv", "cvF1Std", "trainF1", "overfitGap", "holdout", "probaMismatch", "shellMaxDiff") if k in result}
    metrics["rankedBy"] = "f1_macro"
    metrics["holdoutRows"] = int(len(np.asarray(state["split"][1])))
    return {
        "madeWith": "Fathom",
        "fathomCommit": commit,
        "modelId": model_id,
        "label": result.get("label", model_id),
        "family": result.get("family", model_id),
        "estimator": type(est).__name__,
        "params": result.get("params") or {},
        "target": target,
        "classes": [str(c) for c in est.classes_],
        "columns": _columns(state),
        "featureColumns": [str(c) for c in state["df"].columns if c != target],
        "metrics": metrics,
        "seed": int(state["seed"]),
        "preflight": [{"check": f["check"], "severity": f["severity"], "title": f["title"]}
                      for f in state.get("findings", [])],
        "notes": approximate_notes(state, result),
        "versions": _versions(),
        "onnx": onnx,
        "selfCheck": self_check(state, pipe),
    }


def _target_summary(state: dict) -> dict:
    y = state["df"][state["target"]].to_numpy(dtype=np.float64)[np.asarray(state["split"][0])]
    if not len(y):
        return {"min": 0.0, "median": 0.0, "max": 0.0, "std": 0.0}
    return {"min": float(y.min()), "median": float(np.median(y)), "max": float(y.max()), "std": float(np.std(y))}


def _metadata_regression(state: dict, model_id: str, pipe, est, result: dict, onnx: dict, commit: str) -> dict:
    metrics = {k: result[k] for k in ("cv", "cvRmseStd", "trainR2", "overfitGap", "holdout", "shellMaxDiff") if k in result}
    metrics["rankedBy"] = "rmse"
    metrics["holdoutRows"] = int(len(np.asarray(state["split"][1])))
    target = state["target"]
    return {
        "madeWith": "Fathom",
        "fathomCommit": commit,
        "task": "regression",
        "modelId": model_id,
        "label": result.get("label", model_id),
        "family": result.get("family", model_id),
        "estimator": type(est).__name__,
        "params": result.get("params") or {},
        "target": target,
        "targetTraining": _target_summary(state),
        "columns": _columns(state),
        "featureColumns": [str(c) for c in state["df"].columns if c != target],
        "metrics": metrics,
        "seed": int(state["seed"]),
        "preflight": [{"check": f["check"], "severity": f["severity"], "title": f["title"]}
                      for f in state.get("findings", [])],
        "notes": approximate_notes(state, result),
        "versions": _versions(),
        "onnx": onnx,
        "selfCheck": self_check(state, pipe),
    }


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _amount(x) -> str:
    if x is None:
        return "n/a"
    from .explain import fmt_amount
    return fmt_amount(x)


def model_card(meta: dict) -> str:
    if meta.get("task") == "regression":
        return model_card_regression(meta)
    m = meta["metrics"]
    hold, cv = m.get("holdout") or {}, m.get("cv") or {}
    used = [c["name"] for c in meta["columns"] if c["used"]]
    left = [c["name"] for c in meta["columns"] if not c["used"]]
    onnx = meta["onnx"]
    lines = [
        f"# {meta['label']}: predicts \"{meta['target']}\"",
        "",
        "Made with Fathom, in the browser, on the trainer's own computer. No data was uploaded.",
        "",
        "## What it was trained on",
        "",
        f"- Target column: `{meta['target']}`, with classes {', '.join(f'`{c}`' for c in meta['classes'])}.",
        f"- Columns it uses ({len(used)}): {', '.join(f'`{c}`' for c in used)}.",
    ]
    if left:
        lines.append(f"- Columns it leaves out ({len(left)}): {', '.join(f'`{c}`' for c in left)} "
                     "(IDs, free text, or columns with only one value).")
    lines += [
        f"- Seed: {meta['seed']}. The same CSV and seed give the same model.",
        "",
        "## How well it did",
        "",
        f"On {m['holdoutRows']:,} held-out rows (never used for training):",
        "",
        "| Accuracy | F1 (macro) | ROC-AUC |",
        "|---|---|---|",
        f"| {_fmt(hold.get('accuracy'))} | {_fmt(hold.get('f1'))} | {_fmt(hold.get('rocAuc'))} |",
        "",
        f"Cross-validation F1 (macro): {_fmt(cv.get('f1'))}. F1 (macro) treats every class equally.",
        "",
        "## Approximate",
        "",
        *[f"- {n}" for n in meta["notes"]],
        "",
        "## Pre-flight findings when it was trained",
        "",
    ]
    findings = meta["preflight"]
    lines += [f"- {f['severity']}: {f['title']}" for f in findings] or ["- None."]
    lines += [
        "",
        "## Known limits",
        "",
        *[f"- {t}" for t in LIMITS_TEXT],
    ]
    if meta["family"].startswith("knn"):
        lines.append("- Nearest neighbours: model.pkl leaves out its search tree, because the tree's arrays depend on "
                     "the computer that built it (a pickle made in the browser didn't load on 64-bit Python). score.py "
                     "rebuilds the identical tree, so its predictions match the browser's. If you load model.pkl "
                     "yourself without score.py, it searches every row instead (same neighbours, slower; on exact "
                     "distance ties it may pick a different neighbour).")
        lines.append("- Nearest neighbours keeps its training rows (after preprocessing) inside model.pkl"
                     + (" and model.onnx" if onnx.get("ok") else "") + ". Share these files only where sharing that data is OK.")
    if meta["family"].startswith("svm"):
        lines.append("- Support vector machine: model.pkl"
                     + (" and model.onnx keep" if onnx.get("ok") else " keeps") + " its support vectors, which are training "
                     "rows (after preprocessing). Share these files only where sharing that data is OK.")
        lines.append("- Support vector machine: probabilities are estimated by an extra calibration step (Platt "
                     "scaling), so they can disagree slightly with the predicted class"
                     + (f" (on {meta['metrics']['probaMismatch']} of {meta['metrics']['holdoutRows']:,} held-out rows)"
                        if meta["metrics"].get("probaMismatch") else "")
                     + ". The predicted class is the model's own answer.")
    lines += [
        "",
        "## Files",
        "",
        "- `score.py`: `python score.py input.csv > predictions.csv` writes the predicted class and one "
        "probability per class for every row. `python score.py --check training.csv` re-scores the held-out "
        "rows of the CSV you trained on and compares them with what Fathom predicted in the browser.",
        "- `model.pkl`: the fitted scikit-learn pipeline (preprocessing + model). Load it only from a source you "
        "trust: loading a pickle can run code.",
        "- `fathom/`: the preprocessing steps the pickle needs. Keep this folder next to `model.pkl`.",
        "- `requirements.txt`: the library versions that trained the model (`pip install -r requirements.txt`).",
        "- `metadata.json`: columns, classes, scores, settings and versions, for programs to read. For "
        "`score.py --check` it also lists the row numbers, true classes and predictions of up to "
        f"{PARITY_ROWS} held-out rows (no other values from your data).",
    ]
    if onnx.get("ok"):
        lines += [
            f"- `model.onnx`: the same model as an ONNX file (opset {onnx['opset']}), for onnxruntime and other "
            f"ONNX tools. Checked against Python on {onnx['parityRows']} held-out rows: "
            + ("same class every time" if not onnx.get("tiedRowsSkipped") else
               f"same class on every row except exact ties ({ties_note(onnx['tiedRowsSkipped'])}; on those rows "
               "two classes were exactly equally likely, so the ONNX file may pick the other one)")
            + f", probabilities within {onnx['maxProbaDiff']:.1e} on every row.",
            "- `onnx_inputs.json`: what the ONNX file expects. One input per column, shape [N, 1]: numbers as "
            "float64 (NaN when missing), categories as strings (\"\" when missing). Dates are NOT parsed inside "
            "the ONNX file: send each date column as three numbers `<column>__year`, `__month`, `__weekday` "
            "(Monday = 0).",
        ]
    else:
        lines.append(f"- No ONNX file: {onnx.get('reason', 'not available')} Use `score.py` instead.")
    lines += ["", "Made with Fathom.", ""]
    return "\n".join(lines)


def model_card_regression(meta: dict) -> str:
    m = meta["metrics"]
    hold, cv = m.get("holdout") or {}, m.get("cv") or {}
    used = [c["name"] for c in meta["columns"] if c["used"]]
    left = [c["name"] for c in meta["columns"] if not c["used"]]
    onnx = meta["onnx"]
    t = meta["targetTraining"]
    target = meta["target"]
    lines = [
        f"# {meta['label']}: predicts \"{target}\" (a number)",
        "",
        "Made with Fathom, in the browser, on the trainer's own computer. No data was uploaded.",
        "",
        "## What it was trained on",
        "",
        f"- Target column: `{target}`, a number (regression). In the training rows it runs from {_amount(t['min'])} "
        f"to {_amount(t['max'])} (median {_amount(t['median'])}).",
        f"- Columns it uses ({len(used)}): {', '.join(f'`{c}`' for c in used)}.",
    ]
    if left:
        lines.append(f"- Columns it leaves out ({len(left)}): {', '.join(f'`{c}`' for c in left)} "
                     "(IDs, free text, or columns with only one value).")
    lines += [
        f"- Seed: {meta['seed']}. The same CSV and seed give the same model.",
        "",
        "## How well it did",
        "",
        f"On {m['holdoutRows']:,} held-out rows (never used for training):",
        "",
        f"| R² | RMSE (in {target} units) | MAE (in {target} units) |",
        "|---|---|---|",
        f"| {_fmt(hold.get('r2'))} | {_amount(hold.get('rmse'))} | {_amount(hold.get('mae'))} |",
        "",
        "R² is 1 for perfect predictions and 0 for always guessing the average. RMSE is the typical size of an "
        "error (large errors count extra); MAE is the average size of an error.",
        "",
        f"Cross-validation RMSE: {_amount(cv.get('rmse'))} (R² {_fmt(cv.get('r2'))}). Fathom ranked the models by "
        "cross-validation RMSE, lowest first.",
        "",
        "## Approximate",
        "",
        *[f"- {n}" for n in meta["notes"]],
        "",
        "## Pre-flight findings when it was trained",
        "",
    ]
    lines += [f"- {f['severity']}: {f['title']}" for f in meta["preflight"]] or ["- None."]
    lines += ["", "## Known limits", "", *[f"- {x}" for x in REG_LIMITS_TEXT]]
    if meta["family"].startswith("knn"):
        lines.append("- Nearest neighbours: model.pkl leaves out its search tree, because the tree's arrays depend on "
                     "the computer that built it. score.py rebuilds the identical tree, so its predictions match the "
                     "browser's. If you load model.pkl yourself without score.py, it searches every row instead (same "
                     "neighbours, slower; on exact distance ties it may pick a different neighbour).")
        lines.append("- Nearest neighbours keeps its training rows (after preprocessing) inside model.pkl"
                     + (" and model.onnx" if onnx.get("ok") else "") + ". Share these files only where sharing that data is OK.")
    if meta["family"].startswith("svm"):
        lines.append("- Support vector machine: model.pkl"
                     + (" and model.onnx keep" if onnx.get("ok") else " keeps") + " its support vectors, which are training "
                     "rows (after preprocessing). Share these files only where sharing that data is OK.")
    lines += [
        "",
        "## Files",
        "",
        "- `score.py`: `python score.py input.csv > predictions.csv` writes one `prediction` per row, in "
        f"`{target}` units. `python score.py --check training.csv` re-scores the held-out rows of the CSV you "
        "trained on and compares them with what Fathom predicted in the browser.",
        "- `model.pkl`: the fitted scikit-learn pipeline (preprocessing + model). Load it only from a source you "
        "trust: loading a pickle can run code.",
        "- `fathom/`: the preprocessing steps the pickle needs. Keep this folder next to `model.pkl`.",
        "- `requirements.txt`: the library versions that trained the model (`pip install -r requirements.txt`).",
        "- `metadata.json`: columns, scores, settings and versions, for programs to read. For `score.py --check` it "
        f"also lists the row numbers, true values and predictions of up to {PARITY_ROWS} held-out rows (no other "
        "values from your data).",
    ]
    if onnx.get("ok"):
        lines += [
            f"- `model.onnx`: the same model as an ONNX file (opset {onnx['opset']}), for onnxruntime and other ONNX "
            f"tools. Checked against Python on {onnx['parityRows']} held-out rows: every prediction within "
            f"{onnx['maxAbsDiff']:.2g} of Python's (the limit was {onnx['tolerance']:.2g}, 1/10,000 of the target's "
            "spread). Its output `prediction` is a 32-bit number.",
            "- `onnx_inputs.json`: what the ONNX file expects. One input per column, shape [N, 1]: numbers as "
            "float64 (NaN when missing), categories as strings (\"\" when missing). Dates are NOT parsed inside "
            "the ONNX file: send each date column as three numbers `<column>__year`, `__month`, `__weekday` "
            "(Monday = 0).",
        ]
    else:
        lines.append(f"- No ONNX file: {onnx.get('reason', 'not available')} Use `score.py` instead.")
    lines += ["", "Made with Fathom.", ""]
    return "\n".join(lines)


def requirements(versions: dict, with_onnx: bool) -> str:
    lines = [
        f"# The versions that trained this model (Python {versions['python']} in the browser, via Pyodide).",
        "# Newer versions may load the model with a warning, or not at all.",
        f"scikit-learn=={versions['scikit-learn']}",
        f"pandas=={versions['pandas']}",
        f"numpy=={versions['numpy']}",
        f"scipy=={versions['scipy']}",
    ]
    if with_onnx:
        lines += ["# Only to run model.onnx (not needed for score.py):", "# onnxruntime"]
    return "\n".join(lines) + "\n"


SCORE_PY = r'''"""Score new rows with the model in this folder. Made with Fathom.

    python score.py input.csv > predictions.csv
        One output row per input row: the predicted class, then one probability per class (for a model
        that predicts a number: one `prediction` column).
    python score.py --check training.csv
        Re-score the held-out rows of the CSV you trained on in Fathom and compare them with the
        predictions Fathom made in the browser. Use it to check this folder works on this computer.

Needs the libraries in requirements.txt. Keep model.pkl, metadata.json and the fathom/ folder next to
this file. Loading a pickle can run code: only use model files from a source you trust.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # fathom/ (next to this file) holds the preprocessing steps the model uses


def load():
    meta = json.loads((HERE / "metadata.json").read_text(encoding="utf-8"))
    with open(HERE / "model.pkl", "rb") as f:
        model = pickle.load(f)
    restore_neighbour_index(model)
    return model, meta


def restore_neighbour_index(model):
    """Nearest neighbours: rebuild the search tree Fathom left out of model.pkl (its arrays depend on
    the computer that built it). Same training rows and leaf size give the same tree, so predictions
    match the browser's exactly; without this step the model still works (brute force)."""
    est = getattr(model, "named_steps", {}).get("est")
    kind = getattr(est, "_fathom_index", None)
    if kind not in ("kd_tree", "ball_tree"):
        return
    from sklearn.neighbors import BallTree, KDTree

    tree = KDTree if kind == "kd_tree" else BallTree
    est._tree = tree(est._fit_X, est.leaf_size, metric=est.effective_metric_, **est.effective_metric_params_)
    est._fit_method = kind


def read_csv(path, meta):
    """Read like Fathom did: category and date columns as text, number columns as numbers."""
    kinds = {c["name"]: c["kind"] for c in meta["columns"]}
    text = [c for c, k in kinds.items() if k in ("categorical", "date", "text")]
    df = pd.read_csv(path, dtype={c: str for c in text})
    for c, k in kinds.items():
        if k == "numeric" and c in df.columns and not pd.api.types.is_numeric_dtype(df[c]) \
                and not pd.api.types.is_bool_dtype(df[c]):
            low = df[c].astype("string").str.strip().str.lower()
            mapped = low.map({"true": 1.0, "false": 0.0})
            num = pd.to_numeric(df[c], errors="coerce").astype("float64")
            bad = int((num.isna() & mapped.isna() & df[c].notna()).sum())
            if bad:
                print(f"warning: {bad} value(s) in number column {c!r} aren't numbers; treated as missing.",
                      file=sys.stderr)
            df[c] = num.fillna(mapped.astype("float64"))
    return df


def features(df, meta):
    used = {c["name"] for c in meta["columns"] if c["used"]}
    missing = [c for c in meta["featureColumns"] if c not in df.columns and c in used]
    if missing:
        raise SystemExit("These columns are missing from the input CSV: " + ", ".join(missing))
    X = df.copy()
    for c in meta["featureColumns"]:
        if c not in X.columns:  # a column the model leaves out anyway
            X[c] = np.nan
    return X[meta["featureColumns"]]


def predict(model, X, meta=None):
    if meta is not None and meta.get("task") == "regression":
        return pd.DataFrame({"prediction": model.predict(X)})
    out = pd.DataFrame({"predicted": model.predict(X)})
    proba = model.predict_proba(X)
    for i, c in enumerate(model.classes_):
        out[f"proba_{c}"] = proba[:, i]
    return out


def check(path, model, meta):
    sc = meta["selfCheck"]
    df = read_csv(path, meta)
    if len(df) != sc["csvRows"]:
        raise SystemExit(f"This CSV has {len(df):,} data rows, but the one Fathom trained on had {sc['csvRows']:,}. "
                         "Use the same CSV (if Fathom used a sample of a large file, this check isn't possible).")
    rows = df.iloc[[i - 1 for i in sc["rowIds"]]]
    if meta.get("task") == "regression":
        return check_regression(rows, model, meta, sc)
    actual = rows[meta["target"]].astype(str).tolist()
    if actual != sc["actual"]:
        raise SystemExit("The target values of the held-out rows don't match: this isn't the CSV Fathom trained on.")
    out = predict(model, features(rows, meta))
    same = sum(a == b for a, b in zip(out["predicted"].astype(str), sc["predicted"]))
    diff = float(np.max(np.abs(out.iloc[:, 1:].to_numpy(dtype=float) - np.asarray(sc["proba"])))) if len(rows) else 0.0
    n = len(rows)
    print(f"{same} of {n} held-out rows got the same predicted class as in Fathom; "
          f"largest probability difference {diff:.1e}.")
    if same == n and diff <= 1e-6:
        print("OK: this folder works on this computer.")
        return 0
    print("MISMATCH: this computer's predictions differ from the browser's. Check requirements.txt versions.")
    return 1


def check_regression(rows, model, meta, sc):
    """Same held-out rows; predictions within a tolerance (the browser and this computer may round the
    last digits differently)."""
    actual = pd.to_numeric(rows[meta["target"]], errors="coerce").to_numpy(dtype=float)
    want_actual = np.asarray(sc["actual"], dtype=float)
    if len(actual) != len(want_actual) or not np.allclose(actual, want_actual, rtol=1e-9, atol=1e-9):
        raise SystemExit("The target values of the held-out rows don't match: this isn't the CSV Fathom trained on.")
    got = predict(model, features(rows, meta), meta)["prediction"].to_numpy(dtype=float)
    want = np.asarray(sc["predicted"], dtype=float)
    n = len(rows)
    diff = float(np.max(np.abs(got - want))) if n else 0.0
    tol = float(sc["tolerance"])
    close = int(np.sum(np.abs(got - want) <= tol))
    print(f"{close} of {n} held-out rows got the same prediction as in Fathom (within {tol:.1e}); "
          f"largest difference {diff:.1e}.")
    if close == n:
        print("OK: this folder works on this computer.")
        return 0
    print("MISMATCH: this computer's predictions differ from the browser's. Check requirements.txt versions.")
    return 1


def main(argv):
    if len(argv) == 3 and argv[1] == "--check":
        model, meta = load()
        return check(argv[2], model, meta)
    if len(argv) != 2 or argv[1].startswith("-"):
        print(__doc__, file=sys.stderr)
        return 2
    model, meta = load()
    out = predict(model, features(read_csv(argv[1], meta), meta), meta)
    out.to_csv(sys.stdout, index=False, lineterminator="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''

INIT_PY = '"""Preprocessing steps used by model.pkl (copied from Fathom). Keep this folder next to model.pkl."""\n'


def onnx_inputs_doc(candidate: dict) -> dict:
    if candidate.get("task") == "regression":
        return {
            "about": "Inputs of model.onnx. One tensor per input, shape [N, 1]. Numbers: float64, NaN when missing. "
                     "Categories: string, \"\" when missing. Dates are split BEFORE the model: send <column>__year, "
                     "<column>__month and <column>__weekday (Monday = 0) as float64, NaN when the date is missing. "
                     "The output is one predicted number per row.",
            "task": "regression",
            "inputs": [{k: s[k] for k in ("name", "column", "kind", "part", "type", "shape", "missing") if k in s}
                       for s in candidate["inputs"]],
            "outputs": {"prediction": candidate["outputs"]["prediction"], "predictionType": "float32"},
            "opset": candidate["opset"],
        }
    return {
        "about": "Inputs of model.onnx. One tensor per input, shape [N, 1]. Numbers: float64, NaN when missing. "
                 "Categories: string, \"\" when missing. Dates are split BEFORE the model: send <column>__year, "
                 "<column>__month and <column>__weekday (Monday = 0) as float64, NaN when the date is missing.",
        "inputs": [{k: s[k] for k in ("name", "column", "kind", "part", "type", "shape", "missing") if k in s}
                   for s in candidate["inputs"]],
        "outputs": {"label": candidate["outputs"]["label"], "probabilities": candidate["outputs"]["probabilities"],
                    "classes": candidate["outputs"]["classes"],
                    "probabilitiesType": candidate["outputs"].get("probabilitiesType", "float32")},
        "opset": candidate["opset"],
    }


def bundle_files(state: dict, model_id: str, candidate: dict | None, onnx_status: dict,
                 commit: str = "dev") -> list[tuple[str, bytes]]:
    """Every file of the bundle as (name, bytes). `onnx_status` is the parity result ({"ok": True,
    "parityRows", "maxProbaDiff"} or {"ok": False, "reason"}); model.onnx ships only when it is ok."""
    pipe = _model(state, model_id)
    ok = bool(onnx_status.get("ok")) and candidate is not None and candidate.get("ok")
    if is_regression(state):
        onnx = ({"ok": True, "sizeBytes": len(candidate["onnx"]), "parityRows": int(onnx_status["parityRows"]),
                 "maxAbsDiff": float(onnx_status["maxAbsDiff"]), "tolerance": float(onnx_status["tolerance"]),
                 "opset": int(candidate["opset"])}
                if ok else {"ok": False, "reason": str(onnx_status.get("reason") or "Not available.")})
    else:
        onnx = None
    onnx = onnx or ({"ok": True, "sizeBytes": len(candidate["onnx"]), "parityRows": int(onnx_status["parityRows"]),
             "maxProbaDiff": float(onnx_status["maxProbaDiff"]),
             "tiedRowsSkipped": int(onnx_status.get("tiedRowsSkipped", 0)), "opset": int(candidate["opset"])}
            if ok else {"ok": False, "reason": str(onnx_status.get("reason") or "Not available.")})
    meta = metadata(state, model_id, onnx, commit)
    buf = io.BytesIO()
    pickle.dump(portable_pipeline(pipe), buf, protocol=pickle.HIGHEST_PROTOCOL)
    files = [
        ("model.pkl", buf.getvalue()),
        ("score.py", SCORE_PY.encode("utf-8")),
        ("requirements.txt", requirements(meta["versions"], ok).encode("utf-8")),
        ("metadata.json", json.dumps(meta, indent=2, allow_nan=False).encode("utf-8")),
        ("README.md", model_card(meta).encode("utf-8")),
        ("fathom/__init__.py", INIT_PY.encode("utf-8")),
        ("fathom/preprocess.py", Path(preprocess.__file__).read_bytes()),
    ]
    if ok:
        files += [("model.onnx", candidate["onnx"]),
                  ("onnx_inputs.json", json.dumps(onnx_inputs_doc(candidate), indent=2).encode("utf-8"))]
    return files


def export_bundle(state: dict, model_id: str, check=None, commit: str = "dev") -> tuple[list[tuple[str, bytes]], dict]:
    """Desktop entry point: (files, onnx status). `check(candidate) -> parity result`; by default
    onnxruntime when it is installed. Without skl2onnx or a checker, the bundle has no ONNX file."""
    try:
        candidate = onnx_candidate(state, model_id)
    except ImportError:
        candidate = {"ok": False, "reason": "The ONNX converter (skl2onnx and onnx) isn't installed."}
    if not candidate["ok"]:
        status = {"ok": False, "reason": candidate["reason"]}
    else:
        if check is None:
            try:
                import onnxruntime  # noqa: F401
                check = onnxruntime_check
            except ImportError:
                check = None
        status = check(candidate) if check else {"ok": False, "reason": "There was nothing to check the ONNX file with."}
    files = bundle_files(state, model_id, candidate, status, commit)
    return files, json.loads(next(b for n, b in files if n == "metadata.json"))["onnx"]
