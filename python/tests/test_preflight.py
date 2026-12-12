import json

import numpy as np
import pandas as pd
import planted
import pytest
from sklearn.datasets import load_breast_cancer, load_wine

from fathom import worker_api
from fathom.preflight import make_holdout_split, run_preflight


def by_check(findings, check):
    return [f for f in findings if f["check"] == check]


def sklearn_frame(loader):
    data = loader(as_frame=True)
    df = data.frame.copy()
    df["target"] = df["target"].map(dict(enumerate(data.target_names)))
    return df


# ---------------------------------------------------------------- planted problems


def test_clean_base_has_no_findings():
    assert run_preflight(planted.base(), "target", 42) == []


def test_leaky_column_is_high():
    leaks = by_check(run_preflight(planted.with_leak(), "target", 42), "leakage")
    assert [f["columns"] for f in leaks] == [["leaky"]]
    assert leaks[0]["severity"] == "high"
    assert leaks[0]["evidence"]["balanced_accuracy"] >= 0.98


def test_duplicates_are_flagged():
    df = planted.with_duplicates()
    found = run_preflight(df, "target", 42)
    dups = by_check(found, "duplicates")
    exact = [f for f in dups if "duplicate_rows" in f["evidence"]]
    assert len(exact) == 1 and exact[0]["severity"] == "warning"
    assert exact[0]["evidence"]["duplicate_rows"] == int(df.duplicated().sum())
    assert 0.04 <= exact[0]["evidence"]["share"] <= 0.06
    # Copies on both sides of the 80/20 split show up as overlap too.
    overlap = by_check(found, "overlap")
    assert len(overlap) == 1 and overlap[0]["severity"] == "warning"


def test_conflicting_duplicates_are_flagged():
    df = planted.base()
    clash = df.iloc[:30].copy()
    clash["target"] = np.where(clash["target"] == "yes", "no", "yes")
    df = pd.concat([df, clash], ignore_index=True)
    dups = by_check(run_preflight(df, "target", 42), "duplicates")
    conflicts = [f for f in dups if "conflicting_rows" in f["evidence"]]
    assert len(conflicts) == 1 and conflicts[0]["evidence"]["conflicting_rows"] == 60


def test_id_column_is_flagged():
    ids = by_check(run_preflight(planted.with_id(), "target", 42), "id_column")
    assert [f["columns"] for f in ids] == [["id"]]
    assert ids[0]["severity"] == "warning"


def test_rare_class_is_high():
    imb = by_check(run_preflight(planted.with_rare_class(), "target", 42), "imbalance")
    assert len(imb) == 1 and imb[0]["severity"] == "high"
    assert imb[0]["evidence"]["smallest_share"] < 0.02


def test_class_below_10_percent_is_warning():
    df = planted.base(weights=[0.93])
    imb = by_check(run_preflight(df, "target", 42), "imbalance")
    assert len(imb) == 1 and imb[0]["severity"] == "warning"


def test_tiny_class_is_high():
    df = planted.base()
    df.loc[:2, "target"] = "rare"
    imb = by_check(run_preflight(df, "target", 42), "imbalance")
    assert imb[0]["severity"] == "high" and imb[0]["evidence"]["smallest_rows"] == 3


def test_single_class_is_high():
    df = planted.base()
    df["target"] = "yes"
    imb = by_check(run_preflight(df, "target", 42), "imbalance")
    assert imb[0]["severity"] == "high"


def test_combined_flags_everything():
    found = run_preflight(planted.combined(), "target", 42)
    got = {(f["check"], f["severity"]) for f in found}
    assert ("leakage", "high") in got
    assert ("duplicates", "warning") in got  # IDs are ignored, so copies with fresh IDs still count
    assert ("id_column", "warning") in got
    assert ("imbalance", "high") in got
    assert ("overlap", "warning") in got
    leaks = by_check(found, "leakage")
    assert [f["columns"] for f in leaks] == [["leaky"]]


# ---------------------------------------------------------------- clean data: no false alarms


@pytest.mark.parametrize("loader", [load_breast_cancer, load_wine])
def test_clean_sklearn_datasets(loader):
    found = run_preflight(sklearn_frame(loader), "target", 42)
    assert [f for f in found if f["severity"] == "high"] == []
    assert by_check(found, "leakage") == []


# ---------------------------------------------------------------- determinism and split


def test_same_input_same_output():
    df = planted.combined()
    assert run_preflight(df, "target", 42) == run_preflight(df.copy(), "target", 42)


def test_holdout_split_is_stratified_and_seeded():
    y = planted.base()["target"]
    a = make_holdout_split(y, 42)
    b = make_holdout_split(y, 42)
    assert all(np.array_equal(x, z) for x, z in zip(a, b))
    train, test = a
    assert len(test) == 400 and len(set(train) & set(test)) == 0
    assert abs((y.iloc[test] == "yes").mean() - (y == "yes").mean()) < 0.01


def test_split_falls_back_when_a_class_has_one_row():
    df = planted.base()
    df.loc[0, "target"] = "solo"
    train, test = make_holdout_split(df["target"], 42)
    assert len(train) + len(test) == len(df)


def test_findings_have_the_payload_shape():
    for f in run_preflight(planted.combined(), "target", 42):
        assert set(f) == {"check", "severity", "columns", "title", "explanation", "fix", "evidence"}
        assert f["severity"] in {"high", "warning", "info"}
        assert all(isinstance(v, (int, float, str)) for v in f["evidence"].values())


# ---------------------------------------------------------------- worker API


def test_worker_api_round_trip():
    text = planted.combined().to_csv(index=False)
    loaded = json.loads(worker_api.load_csv(text, "target", 42))
    assert loaded["rows"] == 2105 and loaded["droppedMissingTarget"] == 0
    stages = []
    payload = json.loads(worker_api.preflight(lambda s, p: stages.append((s, p))))
    assert set(payload) == {"findings", "columns", "rows", "ms"}
    assert stages and all(0 <= p <= 100 for _, p in stages)
    again = json.loads(worker_api.preflight())
    assert again["findings"] == payload["findings"] and again["columns"] == payload["columns"]


def test_worker_api_readable_errors():
    with pytest.raises(worker_api.FathomError, match="not found"):
        worker_api.load_csv("a,b\n1,2\n3,4\n", "nope", 42)


def test_worker_api_drops_rows_without_target():
    loaded = json.loads(worker_api.load_csv("a,t\n1,x\n2,\n3,y\n4,x\n", "t", 42))
    assert loaded["rows"] == 3 and loaded["droppedMissingTarget"] == 1
