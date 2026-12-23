"""M11: default regression runs must not change. Python must still give exactly the payloads `main` gave
for the greenhouse sample (tests/fixtures/regression-baseline.json, made by regression_baseline.py from
`main` at 10674a7, before the SVM family existed)."""

import json

import pytest

from regression_baseline import FIXTURE, capture


@pytest.fixture(scope="module")
def baseline():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["greenhouse"]


@pytest.fixture(scope="module")
def now():
    return json.loads(json.dumps(capture()))  # same JSON round trip as the fixture


@pytest.mark.parametrize("part", ["preflight", "search", "terrain", "cloud"])
def test_greenhouse_matches_main(part, now, baseline):
    assert now[part] == baseline[part], f"greenhouse: {part} changed"
