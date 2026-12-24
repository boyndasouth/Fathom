"""Regression baseline (M11): what `main` gives for the greenhouse sample, so new families can't change it.

`capture()` runs the worker API on the greenhouse sample the way the app does (seed 42; checks, then the
default four families with 5 folds, then tuning the decision tree, then the PCA cloud) and keeps every
field a check code is made from. Timings are dropped; budgets are large so nothing is skipped by the clock.

Like the classification fixture, it holds desktop scikit-learn's numbers on the machine that made it.
Regenerate it ONLY on a commit where regression is known to be right (it was made from `main` at
10674a7, before M11):
    python python/tests/regression_baseline.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from fathom import worker_api  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "regression-baseline.json"
SAMPLE = ("public/samples/greenhouse-yield.csv", "yield_kg_m2")
SEED = 42
DEFAULT_MODELS = ["logreg", "tree", "gboost", "forest"]
# Which of the app's check codes is which, for this sample (JSON has no comments, so they are data).
CHECK_CODES = {
    "_comment": "The app's check codes for this sample on pre-M13 main (c5e227a), seed 42, confirmed in the browser "
                "on 2026-12-23. preflight / leaderboard / terrain (decision tree) / cloud (PCA).",
    "preflight": "88c2071c", "leaderboard": "2ab8234f", "terrain": "fb758c0f", "cloud": "359891db",
}


def _drop_times(result: dict) -> dict:
    """The result without its timing; `errors` (up to 2,200 numbers) as a hash of its JSON."""
    out = {k: v for k, v in result.items() if k != "fitSeconds"}
    if "errors" in out:
        out["errors"] = hashlib.sha1(json.dumps(out["errors"], sort_keys=True).encode()).hexdigest()
    return out


def capture() -> dict:
    path, target = SAMPLE
    # Normalise line endings: a Windows checkout may have turned the sample's LF into CRLF.
    csv_text = (ROOT / path).read_bytes().decode("utf-8").replace("\r\n", "\n")
    worker_api.load_csv(csv_text, target, SEED, "regression")
    pf = json.loads(worker_api.preflight())
    search = json.loads(worker_api.search(json.dumps(DEFAULT_MODELS), 5, 10_000))
    terrain = json.loads(worker_api.search(json.dumps(["tree"]), 3, 10_000, None, json.dumps({"gridSize": 6})))
    meta, values, target_values = worker_api.project("pca", 3)
    meta = json.loads(meta)
    return {
        "preflight": {"findings": pf["findings"], "columns": pf["columns"], "rows": pf["rows"]},
        "search": {"task": search["task"], "results": [_drop_times(r) for r in search["results"]],
                   "rankedBy": search["rankedBy"], "cvFolds": search["cvFolds"], "searchRows": search["searchRows"],
                   "holdoutRows": search["holdoutRows"], "tooGood": search["tooGood"]},
        "terrain": {"family": terrain["family"], "skipped": terrain["skipped"],
                    "trials": [{k: v for k, v in t.items() if k != "seconds"} for t in terrain["trials"]],
                    "best": terrain.get("best"),
                    "tuned": _drop_times(terrain["tuned"]) if terrain.get("tuned") else None},
        # 5,000 points: hashes of the exact float32 bytes keep the fixture small.
        "cloud": {"n": meta["n"], "coordsSha1": hashlib.sha1(values).hexdigest(),
                  "targetSha1": hashlib.sha1(target_values).hexdigest(), "projectionCode": meta.get("projectionCode")},
    }


if __name__ == "__main__":
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps({"_checkCodes": CHECK_CODES, "greenhouse": capture()}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {FIXTURE}")
