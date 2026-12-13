"""DuckDB (the profile) and pandas (training) must agree on which text means "missing".

The browser passes NA_STRINGS from src/data/csvShape.ts to DuckDB's read_csv; Python uses
pandas' defaults. This fails if the two lists drift apart (for example after a pandas upgrade).
"""
import io
import json
import re
from pathlib import Path

import pandas as pd
from pandas._libs.parsers import STR_NA_VALUES

CSV_SHAPE_TS = Path(__file__).resolve().parents[2] / "src" / "data" / "csvShape.ts"


def ts_na_strings() -> list[str]:
    src = CSV_SHAPE_TS.read_text(encoding="utf-8")
    body = re.search(r"export const NA_STRINGS[^=]*=\s*\[(.*?)\];", src, re.S).group(1)
    return json.loads("[" + body.strip().rstrip(",") + "]")


def test_na_strings_match_pandas_defaults():
    assert sorted(ts_na_strings()) == sorted(STR_NA_VALUES)


def test_pandas_reads_every_na_string_as_missing():
    values = [v for v in ts_na_strings() if v]
    text = "a,b\n" + "".join(f'"{v}",{i}\n' for i, v in enumerate(values))
    df = pd.read_csv(io.StringIO(text))
    assert df["a"].isna().all()
