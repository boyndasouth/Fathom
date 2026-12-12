import json

import numpy as np
import planted
import pytest

from fathom import terrain, worker_api
from fathom.preflight import make_holdout_split
from fathom.preprocess import plan_preprocessing
from fathom.search import SearchError, make_estimator, run_search
from fathom.terrain import TERRAINS, axis_values, clamp_grid, run_terrain, trial_order


def prepared(df=None, target="target", seed=42, search=True):
    df = planted.base() if df is None else df
    transformer, _ = plan_preprocessing(df, target, seed)
    state = {"df": df, "target": target, "seed": seed, "split": make_holdout_split(df[target], seed),
             "transformer": transformer}
    if search:
        run_search(state, ["logreg"], 3, 10_000)
    return state


def strip_seconds(payload):
    out = {k: v for k, v in payload.items() if k not in ("seconds", "tuned")}
    out["trials"] = [{k: v for k, v in t.items() if k != "seconds"} for t in payload["trials"]]
    return out


class FakeClock:
    """Each call advances time by `step` seconds, so trial timing is predictable."""

    def __init__(self, step):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


# ---------------------------------------------------------------- the grid


def test_every_terrain_value_is_accepted_by_sklearn():
    X = np.random.default_rng(0).normal(size=(60, 4))
    y = np.array([0, 1] * 30)
    for family, spec in TERRAINS.items():
        for axis in ("x", "y"):
            for v in spec[axis]["values"]:
                est = make_estimator(family, 0).set_params(**spec["fixed"], **{spec[axis]["name"]: v})
                if family == "forest":
                    est.set_params(n_estimators=3)
                est.fit(X, y)  # raises on an invalid value
        assert len(spec["x"]["values"]) == len(spec["y"]["values"]) == 6


def test_grid_size_caps_and_axis_subsets():
    assert clamp_grid(2) == 4 and clamp_grid(99) == 6 and clamp_grid("5") == 5
    with pytest.raises(SearchError):
        clamp_grid("six")
    vals = [1, 2, 3, 4, 5, 6]
    assert axis_values(vals, 6) == vals
    assert axis_values(vals, 4) == [1, 3, 4, 6]
    assert axis_values(vals, 5)[0] == 1 and axis_values(vals, 5)[-1] == 6 and len(axis_values(vals, 5)) == 5
    state = prepared()
    out = run_terrain(state, "tree", grid_size=2, budget_seconds=1e6)
    assert len(out["x"]["values"]) == len(out["y"]["values"]) == 4
    assert len(out["trials"]) == 16 and out["skipped"] == 0
    out = run_terrain(state, "tree", grid_size=10, budget_seconds=1e6)
    assert len(out["trials"]) == 36


def test_trial_order_is_seeded_and_complete():
    a, b, c = trial_order(6, 6, 42), trial_order(6, 6, 42), trial_order(6, 6, 7)
    assert a == b and a != c
    assert sorted(a) == [(i, j) for i in range(6) for j in range(6)]


# ---------------------------------------------------------------- determinism and budget


def test_same_seed_gives_identical_trials_and_order():
    runs = []
    for _ in range(2):
        partials = []
        out = run_terrain(prepared(), "tree", budget_seconds=1e6, on_trial=lambda s, p, part=None: partials.append(part))
        runs.append((strip_seconds(out), [(t["i"], t["j"]) for t in out["trials"]]))
        assert partials[0]["kind"] == "terrainStart" and partials[0]["total"] == 36
        assert [p for p in partials[1:] if p] == out["trials"]  # streamed in the same order
    assert runs[0] == runs[1]
    assert runs[0][1] == trial_order(6, 6, 42)
    assert runs[0][0]["rows"] == 1600 and runs[0][0]["cvFolds"] == 3


def test_budget_stops_early_with_the_right_skip_count():
    # Every clock call advances 1 s: a trial costs a fixed number of ticks, so the stop point is exact.
    state = prepared()
    out = run_terrain(state, "tree", budget_seconds=40, clock=FakeClock(1.0))
    n = len(out["trials"])
    assert 0 < n < 36
    assert out["skipped"] == 36 - n
    assert "tuned" in out  # the best of the finished trials is still refitted
    full = run_terrain(state, "tree", budget_seconds=1e6)
    assert full["skipped"] == 0 and len(full["trials"]) == 36
    # The finished trials are the first n of the full, seeded order, with the same scores.
    assert [t["cvF1"] for t in out["trials"]] == [t["cvF1"] for t in full["trials"][:n]]


# ---------------------------------------------------------------- the tuned model


def test_tuned_model_uses_best_params_and_never_sees_holdout(monkeypatch):
    state = prepared()
    test_idx = set(int(i) for i in state["split"][1])
    # Rows are picked in two places: the terrain's CV rows and the refit rows. Neither may hold a holdout row.
    used = {"terrain": [], "refit": []}
    real_terrain, real_search = terrain.terrain_rows, terrain.search_rows
    monkeypatch.setattr(terrain, "terrain_rows", lambda *a, **k: used["terrain"].append(real_terrain(*a, **k)) or used["terrain"][-1])
    monkeypatch.setattr(terrain, "search_rows", lambda *a, **k: used["refit"].append(real_search(*a, **k)) or used["refit"][-1])
    out = run_terrain(state, "tree", budget_seconds=1e6)
    assert used["terrain"] and used["refit"]
    for rows in used["terrain"] + used["refit"]:
        assert len(rows) > 0 and not (set(int(i) for i in rows) & test_idx)

    best = next(t for t in out["trials"] if (t["i"], t["j"]) == (out["best"]["i"], out["best"]["j"]))
    assert best["cvF1"] == max(t["cvF1"] for t in out["trials"])
    tuned = out["tuned"]
    assert tuned["modelId"] == "tree_tuned" and tuned["family"] == "tree" and tuned["status"] == "done"
    est = state["models"]["tree_tuned"].named_steps["est"]
    for k, v in best["params"].items():
        assert est.get_params()[k] == v and tuned["params"][k] == v
    assert state["models"]["tree_tuned"].named_steps["prep"] is state["fitted_preprocessor"]
    assert tuned["cv"]["f1"] == pytest.approx(best["cvF1"], abs=1e-6)
    cm = np.array(tuned["errors"]["confusion"])
    assert cm.sum() == len(test_idx)
    assert np.trace(cm) / cm.sum() == pytest.approx(tuned["holdout"]["accuracy"], abs=1e-6)


def test_tuned_model_works_with_boundaries_and_explorer():
    from fathom.boundary import boundary
    from fathom.explain import explain_row
    from fathom.project import project

    state = prepared()
    run_terrain(state, "tree", budget_seconds=1e6)
    project(state, "pca")
    assert boundary(state, "tree_tuned", 6)["modelId"] == "tree_tuned"
    rid = int(state["split"][1][0]) + 1
    assert explain_row(state, "tree_tuned", {"__rowId": rid})["method"] == "typical_value_swap"


def test_terrain_rows_capped(monkeypatch):
    monkeypatch.setattr(terrain, "TERRAIN_MAX_ROWS", 300)
    monkeypatch.setattr(terrain, "terrain_rows", lambda tr, y, seed: terrain.search_rows(tr, y, seed, 300))
    out = run_terrain(prepared(), "tree", grid_size=4, budget_seconds=1e6)
    assert out["rows"] == 300


# ---------------------------------------------------------------- worker API


def test_worker_terrain_request():
    worker_api.load_csv(planted.base().to_csv(index=False), "target", 42)
    worker_api.preflight()
    worker_api.search(json.dumps(["logreg"]), 3, 10_000)
    kinds = []
    out = json.loads(worker_api.search(json.dumps(["tree"]), 3, 10_000,
                                       lambda s, p, j=None: kinds.append(json.loads(j)["kind"] if j else None),
                                       json.dumps({"gridSize": 4})))
    assert out["kind"] == "terrain" and len(out["trials"]) == 16
    assert kinds.count("trial") == 16 and kinds.count("terrainStart") == 1
    assert "tree_tuned" in worker_api.STATE["models"] and "logreg" in worker_api.STATE["models"]
    with pytest.raises(worker_api.FathomError, match="exactly one"):
        worker_api.search(json.dumps(["tree", "forest"]), 3, 10, None, json.dumps({"gridSize": 4}))
    with pytest.raises(worker_api.FathomError, match="not \"logreg\""):
        worker_api.search(json.dumps(["logreg"]), 3, 10, None, json.dumps({"gridSize": 4}))


# ---------------------------------------------------------------- M7a carry-overs


def test_terrain_cv_refits_the_preprocessor_inside_each_fold(monkeypatch):
    """No fold's preprocessor may have seen that fold's validation rows (M6b leaked: it reused the
    preprocessor fitted on the whole training split)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import StratifiedKFold

    from fathom.preflight import labels

    state = prepared()
    fitted_on: list[set[int]] = []
    real = ColumnTransformer.fit_transform

    def recording(self, X, y=None, **kw):
        fitted_on.append(set(int(i) for i in X.index))
        return real(self, X, y, **kw)

    monkeypatch.setattr(ColumnTransformer, "fit_transform", recording)
    fitted_on.clear()
    out = run_terrain(state, "tree", grid_size=4, budget_seconds=1e6)
    df, seed = state["df"], state["seed"]
    y_all = labels(df["target"])
    rows = terrain.terrain_rows(np.asarray(state["split"][0]), y_all, seed)
    X = df.drop(columns=["target"]).iloc[rows]
    splits = list(StratifiedKFold(n_splits=out["cvFolds"], shuffle=True, random_state=seed).split(X, y_all[rows]))
    fold_fits = [f for f in fitted_on if len(f) < len(rows)]
    assert len(fold_fits) == len(splits)  # one preprocessor fit per fold, not one per trial
    for tr, va in splits:
        train_ids, valid_ids = set(int(i) for i in X.index[tr]), set(int(i) for i in X.index[va])
        assert train_ids in fold_fits
        for f in fold_fits:
            if f == train_ids:
                assert not (f & valid_ids)


def test_terrain_scores_change_only_by_the_leak_fix():
    """Per-fold preprocessing gives the same scores as a Pipeline cross-validated by hand."""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline

    from fathom.preflight import labels
    from fathom.search import score

    state = prepared()
    out = run_terrain(state, "tree", grid_size=4, budget_seconds=1e6)
    t = out["trials"][0]
    df, seed = state["df"], state["seed"]
    y_all = labels(df["target"])
    rows = terrain.terrain_rows(np.asarray(state["split"][0]), y_all, seed)
    X, y = df.drop(columns=["target"]).iloc[rows], y_all[rows]
    est = make_estimator("tree", seed).set_params(**t["params"])
    f1s = []
    for tr, va in StratifiedKFold(n_splits=out["cvFolds"], shuffle=True, random_state=seed).split(X, y):
        pipe = Pipeline([("prep", clone(state["transformer"])), ("est", clone(est))]).fit(X.iloc[tr], y[tr])
        f1s.append(score(pipe, X.iloc[va], y[va])["f1"])
    assert t["cvF1"] == pytest.approx(float(np.mean(f1s)), abs=1e-6)


def test_tuned_forest_is_tuned_with_30_trees_and_refitted_with_50():
    state = prepared()
    out = run_terrain(state, "forest", grid_size=4, budget_seconds=1e6)
    final = state["models"]["forest_tuned"].named_steps["est"]
    assert final.n_estimators == 50 == make_estimator("forest", 42).n_estimators
    assert len(final.estimators_) == 50
    assert out["tuned"]["params"]["n_estimators"] == 50
    assert "Tuned with 30 trees, final model uses 50" in out["tuned"]["note"]
    assert TERRAINS["forest"]["fixed"]["n_estimators"] == 30
