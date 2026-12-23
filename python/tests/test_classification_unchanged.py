"""M10a: classification must not change. Python must still give exactly the payloads `main` gave for
both samples (tests/fixtures/classification-baseline.json, made by classification_baseline.py at
6dfd374). tests/classificationUnchanged.test.ts checks that the app's check codes for them are the same."""

import json

import pytest

from classification_baseline import FIXTURE, SAMPLES, capture


@pytest.fixture(scope="module")
def baseline():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("sample", list(SAMPLES))
def test_sample_matches_main(sample, baseline):
    now = json.loads(json.dumps(capture(sample)))  # same JSON round trip as the fixture
    want = baseline[sample]
    for part in ("preflight", "search", "terrain", "cloud"):
        assert now[part] == want[part], f"{sample}: {part} changed"
