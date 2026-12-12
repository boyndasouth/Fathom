import numpy as np
import pandas as pd
import planted
from sklearn.base import clone

from fathom.preprocess import has_id_name, is_date_like, plan_preprocessing


def plan_of(report):
    return {r["column"]: (r["kind"], r["action"]) for r in report}


def mixed_frame():
    rng = np.random.default_rng(0)
    n = 300
    return pd.DataFrame({
        "row_id": np.arange(n),
        "age": np.where(rng.random(n) < 0.1, np.nan, rng.integers(18, 80, n)),
        "city": rng.choice(["Paris", "Lima", None], n),
        "joined": pd.Series(pd.date_range("2021-01-01", periods=n, freq="D").strftime("%Y-%m-%d")),
        "constant": "same",
        "comment": [f"free text number {i}" for i in range(n)],
        "flag": rng.random(n) < 0.5,
        "target": rng.choice(["a", "b"], n),
    })


def test_rules_per_column():
    _, report = plan_preprocessing(mixed_frame(), "target", 42)
    assert plan_of(report) == {
        "row_id": ("numeric", "drop"),
        "age": ("numeric", "impute_scale"),
        "city": ("categorical", "impute_onehot"),
        "joined": ("date", "date_parts"),
        "constant": ("categorical", "drop"),
        "comment": ("text", "drop"),
        "flag": ("numeric", "impute_scale"),
    }
    assert all(r["reason"] for r in report)
    assert "target" not in plan_of(report)


def test_transformer_is_unfitted_and_works():
    df = mixed_frame()
    transformer, _ = plan_preprocessing(df, "target", 42)
    assert not hasattr(transformer, "transformers_")  # not fitted
    out = clone(transformer).fit_transform(df.drop(columns="target"))
    names = list(transformer.fit(df.drop(columns="target")).get_feature_names_out())
    assert out.shape[0] == len(df) and not np.isnan(out).any()
    assert "joined_year" in names and "age" in names and "row_id" not in names
    # Unseen category at predict time is ignored, not an error.
    new = df.drop(columns="target").head(2).copy()
    new["city"] = "Tokyo"
    assert transformer.transform(new).shape[0] == 2


def test_id_names():
    for name in ["id", "ID", "customer_id", "PassengerId", "uuid", "Unnamed: 0", "order-guid"]:
        assert has_id_name(name), name
    for name in ["idea", "valid", "paid_amount", "width", "age"]:
        assert not has_id_name(name), name


def test_date_detection():
    assert is_date_like(pd.Series(["2024-01-05", "2023-12-31", None]))
    assert is_date_like(pd.Series(["05/01/2024", "31/12/2023"]))
    assert not is_date_like(pd.Series(["A/5 21171", "PC 17599"]))
    assert not is_date_like(pd.Series(["red", "blue"]))
    assert not is_date_like(pd.Series([20240105, 20231231]))


def test_planted_base_plan():
    _, report = plan_preprocessing(planted.base(), "target", 42)
    plan = plan_of(report)
    assert plan["colour"] == ("categorical", "impute_onehot")
    assert plan["signup"] == ("date", "date_parts")
    assert all(plan[f"f{i}"] == ("numeric", "impute_scale") for i in range(6))


def test_same_input_same_report():
    df = mixed_frame()
    assert plan_preprocessing(df, "target", 42)[1] == plan_preprocessing(df.copy(), "target", 42)[1]
