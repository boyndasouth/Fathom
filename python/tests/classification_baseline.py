"""Classification baseline (M10a): what `main` gives for both samples, so regression work can't change it.

`capture(sample)` runs the worker API on one sample CSV the way the app does (seed 42; checks, then
the default four families with 5 folds, then tuning the decision tree, then the PCA cloud) and keeps
every field that a check code is made from. Timings are dropped; budgets are large so no model or
trial is skipped because of the clock.

Regenerate the fixture ONLY on a commit where classification is known to be right (it was made on
`main` at 6dfd374, before M10a):
    python python/tests/classification_baseline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from fathom import worker_api  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "classification-baseline.json"
SAMPLES = {"penguins": ("public/samples/penguins.csv", "species"),
           "breast-cancer": ("public/samples/breast-cancer-wisconsin.csv", "diagnosis")}
SEED = 42
DEFAULT_MODELS = ["logreg", "tree", "gboost", "forest"]


def _drop_times(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "fitSeconds"}


def capture(sample: str) -> dict:
    path, target = SAMPLES[sample]
    csv_text = (ROOT / path).read_text(encoding="utf-8")
    worker_api.load_csv(csv_text, target, SEED)
    pf = json.loads(worker_api.preflight())
    search = json.loads(worker_api.search(json.dumps(DEFAULT_MODELS), 5, 10_000))
    terrain = json.loads(worker_api.search(json.dumps(["tree"]), 3, 10_000, None, json.dumps({"gridSize": 6})))
    meta, values = worker_api.project("pca", 3)
    meta = json.loads(meta)
    import numpy as np

    coords = np.frombuffer(values, dtype=np.float32)
    return {
        "preflight": {"findings": pf["findings"], "columns": pf["columns"], "rows": pf["rows"]},
        "search": {"results": [_drop_times(r) for r in search["results"]], "rankedBy": search["rankedBy"],
                   "cvFolds": search["cvFolds"], "searchRows": search["searchRows"],
                   "holdoutRows": search["holdoutRows"], "tooGood": search["tooGood"]},
        "terrain": {"family": terrain["family"], "skipped": terrain["skipped"],
                    "trials": [{k: v for k, v in t.items() if k != "seconds"} for t in terrain["trials"]],
                    "best": terrain.get("best"),
                    "tuned": _drop_times(terrain["tuned"]) if terrain.get("tuned") else None},
        "cloud": {"n": meta["n"], "coords": [float(v) for v in coords], "labels": meta["labels"],
                  "projectionCode": meta["projectionCode"]},
    }


def capture_all() -> dict:
    return {name: capture(name) for name in SAMPLES}


if __name__ == "__main__":
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(capture_all(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {FIXTURE}")
