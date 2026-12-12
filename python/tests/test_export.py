"""M7a: the export bundle, score.py, metadata, and the ONNX re-test (SPIKE A).

The ONNX tests need `skl2onnx`, `onnx` and `onnxruntime` (prebuilt wheels):
    pip install --only-binary=:all: onnxruntime skl2onnx==1.21.0 onnx==1.23.2
They are skipped when those aren't installed; the bundle tests always run.
"""

import io
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import planted
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from fathom import export, worker_api
from fathom.preflight import make_holdout_split
from fathom.preprocess import plan_preprocessing
from fathom.search import run_search
from fathom.terrain import run_terrain

TITANIC = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "titanic-style.csv"
FAMILIES = ["logreg", "tree", "gboost", "forest", "knn"]
BASE_FILES = ["model.pkl", "score.py", "requirements.txt", "metadata.json", "README.md",
              "fathom/__init__.py", "fathom/preprocess.py"]


def trained(df, target, families=FAMILIES, tune=None):
    transformer, columns = plan_preprocessing(df, target, 42)
    state = {"df": df, "target": target, "seed": 42, "split": make_holdout_split(df[target], 42),
             "transformer": transformer, "columns": columns, "findings": []}
    run_search(state, families, 3, 1e6)
    if tune:
        run_terrain(state, tune, 4, 3, 1e6)
    return state


@pytest.fixture(scope="module")
def titanic():
    return trained(pd.read_csv(TITANIC), "Survived", tune="forest")


@pytest.fixture(scope="module")
def dated():
    return trained(planted.base(), "target")


NOT_CHECKED = "Not checked in this test."
# Without skl2onnx (a bare desktop Python) conversion fails before the check runs.
NOT_INSTALLED = "The ONNX converter (skl2onnx and onnx) isn't installed."


def no_onnx(_candidate):
    return {"ok": False, "reason": NOT_CHECKED}


def test_missing_converter_reason_is_plain():
    err = ModuleNotFoundError("No module named 'skl2onnx'", name="skl2onnx")
    assert export.plain_reason(err) == NOT_INSTALLED


def write(files, folder: Path) -> Path:
    for name, data in files:
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return folder


# ---------------------------------------------------------------- the bundle


def test_bundle_file_list_without_onnx(titanic):
    files, onnx = export.export_bundle(titanic, "logreg", check=no_onnx)
    assert [n for n, _ in files] == BASE_FILES
    assert onnx["ok"] is False and onnx["reason"] in (NOT_CHECKED, NOT_INSTALLED)
    assert all(isinstance(b, bytes) and b for _, b in files)


def test_requirements_pin_the_training_versions(titanic):
    import sklearn

    files, _ = export.export_bundle(titanic, "tree", check=no_onnx)
    req = dict(files)["requirements.txt"].decode()
    assert f"scikit-learn=={sklearn.__version__}" in req
    assert f"pandas=={pd.__version__}" in req and f"numpy=={np.__version__}" in req


def test_metadata_round_trips(titanic):
    files, _ = export.export_bundle(titanic, "forest", check=no_onnx, commit="abc1234")
    meta = json.loads(dict(files)["metadata.json"])
    assert meta == json.loads(json.dumps(meta, allow_nan=False))
    assert meta["fathomCommit"] == "abc1234" and meta["madeWith"] == "Fathom"
    assert meta["target"] == "Survived" and meta["classes"] == ["0", "1"] and meta["seed"] == 42
    assert meta["metrics"]["holdout"] == titanic["results"]["forest"]["holdout"]
    assert meta["params"] == titanic["results"]["forest"]["params"]
    assert {c["name"] for c in meta["columns"]} == set(meta["featureColumns"])
    assert not next(c for c in meta["columns"] if c["name"] == "PassengerId")["used"]
    assert meta["onnx"]["ok"] is False and meta["versions"]["scikit-learn"]
    assert len(meta["selfCheck"]["rowIds"]) == min(export.PARITY_ROWS, len(titanic["split"][1])) == 180
    # Same model, same seed: the same metadata (nothing time-dependent in it).
    again = json.loads(dict(export.export_bundle(titanic, "forest", check=no_onnx, commit="abc1234")[0])["metadata.json"])
    assert again == meta


def test_model_card_is_plain_and_honest(titanic):
    files, _ = export.export_bundle(titanic, "forest_tuned", check=no_onnx)
    card = dict(files)["README.md"].decode()
    assert "Made with Fathom" in card and "## Approximate" in card and "## Known limits" in card
    assert "Tuned with 30 trees, final model uses 50" in card
    assert f"No ONNX file: {NOT_CHECKED}" in card or f"No ONNX file: {NOT_INSTALLED}" in card
    knn = dict(export.export_bundle(titanic, "knn", check=no_onnx)[0])["README.md"].decode()
    assert "keeps its training rows" in knn


@pytest.mark.parametrize("model_id", ["forest", "knn"])
def test_score_py_reproduces_the_in_memory_predictions(titanic, tmp_path, model_id):
    files, _ = export.export_bundle(titanic, model_id, check=no_onnx)
    folder = write(files, tmp_path / "bundle")
    out = subprocess.run([sys.executable, "score.py", str(TITANIC)], cwd=folder, capture_output=True, text=True, check=True)
    got = pd.read_csv(io.StringIO(out.stdout))
    df = pd.read_csv(TITANIC)
    pipe = titanic["models"][model_id]
    X = df.drop(columns=["Survived"])
    assert list(got.columns) == ["predicted", "proba_0", "proba_1"]
    assert got["predicted"].astype(str).tolist() == [str(p) for p in pipe.predict(X)]
    assert np.max(np.abs(got[["proba_0", "proba_1"]].to_numpy() - pipe.predict_proba(X))) < 1e-12
    # The self-check against the training CSV passes...
    chk = subprocess.run([sys.executable, "score.py", "--check", str(TITANIC)], cwd=folder, capture_output=True, text=True)
    assert chk.returncode == 0, chk.stdout + chk.stderr
    assert "180 of 180" in chk.stdout and "OK" in chk.stdout
    # ...and refuses a different CSV.
    other = tmp_path / "other.csv"
    df.iloc[:50].to_csv(other, index=False)
    bad = subprocess.run([sys.executable, "score.py", "--check", str(other)], cwd=folder, capture_output=True, text=True)
    assert bad.returncode != 0 and "Use the same CSV" in bad.stderr


def test_knn_pickle_leaves_out_its_platform_sized_tree(titanic):
    """A KD-tree pickled in 32-bit Pyodide doesn't load on 64-bit Python (M7a check): the bundle's pickle
    has no tree, score.py rebuilds the identical one, and the in-memory model is untouched."""
    import pickle

    files, _ = export.export_bundle(titanic, "knn", check=no_onnx)
    est = pickle.loads(dict(files)["model.pkl"]).named_steps["est"]
    live = titanic["models"]["knn"].named_steps["est"]
    assert est._tree is None and est._fit_method == "brute" and est._fathom_index == live._fit_method == "kd_tree"
    assert live._tree is not None
    X = pd.read_csv(TITANIC).drop(columns=["Survived"])
    brute = pickle.loads(dict(files)["model.pkl"])
    assert (brute.predict(X) == titanic["models"]["knn"].predict(X)).mean() > 0.99  # works even without score.py
    assert "rebuilds the identical tree" in dict(files)["README.md"].decode()


def test_score_py_handles_a_date_column_and_missing_unused_columns(dated, tmp_path):
    files, _ = export.export_bundle(dated, "tree", check=no_onnx)
    folder = write(files, tmp_path / "bundle")
    df = planted.base().drop(columns=["target"]).iloc[:40]
    csv = tmp_path / "new.csv"
    df.to_csv(csv, index=False)
    out = subprocess.run([sys.executable, "score.py", str(csv)], cwd=folder, capture_output=True, text=True, check=True)
    got = pd.read_csv(io.StringIO(out.stdout))
    assert got["predicted"].tolist() == list(dated["models"]["tree"].predict(df))
    missing = tmp_path / "missing.csv"
    df.drop(columns=["colour"]).to_csv(missing, index=False)
    res = subprocess.run([sys.executable, "score.py", str(missing)], cwd=folder, capture_output=True, text=True)
    assert res.returncode != 0 and "colour" in res.stderr


def test_unknown_model_is_a_readable_error(titanic):
    with pytest.raises(export.ExportError, match="no trained model"):
        export.export_bundle(titanic, "nope", check=no_onnx)


# ---------------------------------------------------------------- feeds (same rules as src/data/onnxFeeds.ts)


@pytest.mark.parametrize("text", ["2020-07-26", "2020/7/6", "2021-02-28 13:45:00", "07/26/2020", "26/07/2020", "1/2/2020"])
def test_date_parts_match_pandas(text):
    from fathom.preprocess import to_datetime

    d = to_datetime(pd.Series([text])).iloc[0]
    assert export.date_parts_of(text) == (d.year, d.month, d.dayofweek)


@pytest.mark.parametrize("text", [None, "", "soon", "2020-13-01", "2021-02-29", 20200101])
def test_unreadable_dates_are_nan(text):
    assert all(math.isnan(v) for v in export.date_parts_of(text))


def test_numbers():
    assert export.number_of(None) != export.number_of(None)  # NaN
    assert export.number_of("3.5") == 3.5 and export.number_of(2) == 2.0
    assert export.number_of("True") == 1.0 and export.number_of(False) == 0.0
    assert math.isnan(export.number_of("abc")) and math.isnan(export.number_of(""))


# ---------------------------------------------------------------- ONNX (SPIKE A re-test)


onnx_deps = pytest.mark.skipif(
    any(__import__("importlib").util.find_spec(m) is None for m in ("skl2onnx", "onnx", "onnxruntime")),
    reason="needs skl2onnx, onnx and onnxruntime")


def run_shipped(files: dict, records: list[dict]):
    """Run the shipped model.onnx using only onnx_inputs.json (as an outside user would)."""
    import onnxruntime as ort

    doc = json.loads(files["onnx_inputs.json"])
    sess = ort.InferenceSession(files["model.onnx"], providers=["CPUExecutionProvider"])
    feeds = export.feeds_from_records(doc["inputs"], records)
    out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds)))
    return out[doc["outputs"]["label"]], out[doc["outputs"]["probabilities"]], doc


@onnx_deps
@pytest.mark.parametrize("data", ["titanic", "dated"])
@pytest.mark.parametrize("model_id", FAMILIES + ["baseline", "forest_tuned"])
def test_onnx_parity_for_every_family_that_converts(data, model_id, request):
    state = request.getfixturevalue(data)
    if model_id not in state["models"]:
        pytest.skip("not tuned on this dataset")
    files, onnx = export.export_bundle(state, model_id)
    files = dict(files)
    if not onnx["ok"]:
        # Only gradient boosting may miss: a value exactly on one of its split points can round the
        # other way in 32 bits (the SPIKE A re-test table in docs/spikes.md).
        assert model_id == "gboost", onnx["reason"]
        assert "model.onnx" not in files
        assert onnx["reason"].startswith("The ONNX format rounds numbers to 32-bit before the trees, which changed "
                                         "this model's predictions by up to ")
        assert onnx["reason"].endswith(". The Python scorer is exact.")
        return
    assert onnx["parityRows"] == min(export.PARITY_ROWS, len(state["split"][1])) and onnx["maxProbaDiff"] <= export.PARITY_PROBA_TOL
    assert onnx["sizeBytes"] == len(files["model.onnx"]) and onnx["opset"] == export.ONNX_OPSET
    pos, X = export.parity_rows(state)
    labels, proba, doc = run_shipped(files, export.records_of(X))
    pipe = state["models"][model_id]
    ties = set(export.tied_rows(pipe.predict_proba(X)))
    assert onnx["tiedRowsSkipped"] == len(ties)
    got, want = [str(x) for x in labels.ravel()], [str(p) for p in pipe.predict(X)]
    assert [g for i, g in enumerate(got) if i not in ties] == [w for i, w in enumerate(want) if i not in ties]
    assert np.max(np.abs(proba - pipe.predict_proba(X))) <= export.PARITY_PROBA_TOL
    assert doc["outputs"]["classes"] == [str(c) for c in pipe.classes_]
    kinds = {i["kind"] for i in doc["inputs"]}
    assert kinds >= ({"number", "category", "date_part"} if data == "dated" else {"number", "category"})


@onnx_deps
def test_onnx_handles_missing_and_unseen_values(titanic):
    files, onnx = export.export_bundle(titanic, "logreg")
    assert onnx["ok"]
    pipe = titanic["models"]["logreg"]
    df = pd.read_csv(TITANIC).drop(columns=["Survived"])
    rows = df.iloc[:3].copy()
    rows.loc[rows.index[0], "Age"] = np.nan
    rows.loc[rows.index[1], "Embarked"] = np.nan
    rows.loc[rows.index[2], "Sex"] = "never-seen"
    labels, proba, _ = run_shipped(dict(files), export.records_of(rows))
    assert [str(x) for x in labels.ravel()] == [str(p) for p in pipe.predict(rows)]
    assert np.max(np.abs(proba - pipe.predict_proba(rows))) < 1e-4


class Odd(ClassifierMixin, BaseEstimator):
    """A classifier skl2onnx has no converter for."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.full(len(X), self.classes_[0])

    def predict_proba(self, X):
        return np.tile([1.0] + [0.0] * (len(self.classes_) - 1), (len(X), 1))


@onnx_deps
def test_a_failed_conversion_gives_a_readable_reason(titanic):
    state = dict(titanic)
    prep = titanic["models"]["logreg"].named_steps["prep"]
    df = pd.read_csv(TITANIC)
    state["models"] = {"odd": Pipeline([("prep", prep), ("est", Odd().fit(None, df["Survived"].astype(str)))])}
    state["results"] = {}
    files, onnx = export.export_bundle(state, "odd")
    assert onnx["ok"] is False
    assert "Traceback" not in onnx["reason"] and len(onnx["reason"]) < 300
    assert "Odd" in onnx["reason"] or "Converting to ONNX failed" in onnx["reason"]
    assert [n for n, _ in files] == BASE_FILES


def test_parity_result_rules():
    exp = {"labels": ["a", "b"], "proba": [[0.9, 0.1], [0.2, 0.8]]}
    assert export.parity_result(exp, ["a", "b"], [[0.9, 0.1], [0.2, 0.8]])["ok"]
    assert not export.parity_result(exp, ["a", "a"], [[0.9, 0.1], [0.2, 0.8]])["ok"]
    r = export.parity_result(exp, ["a", "b"], [[0.9, 0.1], [0.2003, 0.7997]])
    assert not r["ok"] and r["reason"] == ("The ONNX format rounds numbers to 32-bit before the model, which changed "
                                           "this model's predictions by up to 0.0003. The Python scorer is exact.")
    gb = export.parity_result({**exp, "roundsBefore": "the trees"}, ["a", "b"], [[0.9, 0.1], [0.214, 0.786]])
    assert gb["reason"] == ("The ONNX format rounds numbers to 32-bit before the trees, which changed this model's "
                            "predictions by up to 0.014. The Python scorer is exact.")
    assert not export.parity_result(exp, ["a"], [[0.9, 0.1]])["ok"]


def test_parity_skips_exact_ties_in_the_class_check_and_counts_them():
    exp = {"labels": ["a", "a", "a"], "proba": [[0.5, 0.5], [0.9, 0.1], [0.5, 0.5]]}
    tie = export.parity_result(exp, ["b", "a", "a"], [[0.5, 0.5], [0.9, 0.1], [0.5, 0.5]])
    assert tie == {"ok": True, "parityRows": 3, "maxProbaDiff": 0.0, "tiedRowsSkipped": 2}
    # Not an exact tie: a different class still fails.
    near = export.parity_result({"labels": ["a"], "proba": [[0.50001, 0.49999]]}, ["b"], [[0.50001, 0.49999]])
    assert not near["ok"] and near["tiedRowsSkipped"] == 0 and near["reason"] == (
        "Its predicted class differed from Python's on 1 of 1 held-out rows.")
    # Probabilities on tied rows are still compared.
    assert not export.parity_result(exp, ["a", "a", "a"], [[0.5, 0.5], [0.9, 0.1], [0.6, 0.4]])["ok"]
    assert export.tied_rows([[0.5, 0.5, 0.0], [1 / 3, 1 / 3, 1 / 3], [0.7, 0.2, 0.1], [0.4, 0.4 + 1e-12, 0.2]]) == [0, 1, 3]
    assert export.tied_rows([[1.0]]) == [] and export.ties_note(1) == "1 tied row skipped in the label check"
    assert export.ties_note(3) == "3 tied rows skipped in the label check" and export.ties_note(0) == ""


def test_model_card_counts_skipped_ties(titanic):
    files, onnx = export.export_bundle(titanic, "logreg", check=lambda c: {
        "ok": True, "parityRows": 180, "maxProbaDiff": 1e-8, "tiedRowsSkipped": 3})
    if not onnx["ok"]:
        pytest.skip("needs skl2onnx to make an ONNX file")
    card = dict(files)["README.md"].decode()
    assert onnx["tiedRowsSkipped"] == 3
    assert "same class on every row except exact ties (3 tied rows skipped in the label check;" in card
    assert json.loads(dict(files)["metadata.json"])["onnx"]["tiedRowsSkipped"] == 3


# ---------------------------------------------------------------- worker API (the browser's two steps)


@onnx_deps
def test_worker_export_prepare_and_finish():
    worker_api.load_csv(TITANIC.read_text(), "Survived", 42)
    worker_api.preflight()
    worker_api.search(json.dumps(["logreg"]), 3, 1e6)
    meta_json, onnx_bytes = worker_api.export_prepare("logreg")
    cand = json.loads(meta_json)
    assert cand["ok"] and len(onnx_bytes) > 100 and len(cand["parity"]["rows"]) == 180
    status = {"ok": True, "parityRows": 180, "maxProbaDiff": 1e-7}
    out = worker_api.export_finish("logreg", json.dumps(status), "abc1234")
    names = json.loads(out[0])["names"]
    assert names == BASE_FILES + ["model.onnx", "onnx_inputs.json"]
    assert len(out) == 1 + len(names) and out[1 + names.index("model.onnx")] == onnx_bytes
    # Without a successful check (or after a failed install) there is no ONNX file.
    out = worker_api.export_finish("logreg", json.dumps({"ok": False, "reason": "offline"}), "abc1234")
    assert json.loads(out[0])["names"] == BASE_FILES
    with pytest.raises(worker_api.FathomError, match="no trained model"):
        worker_api.export_prepare("nope")
