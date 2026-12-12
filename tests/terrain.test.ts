import { beforeEach, describe, expect, it } from "vitest";
import { axisTitle, bestTrial, terrainCheckCode, finishedQuads, gapColor, gridPos, heightScale, optimisticNote, skippedNote, TERRAIN_HEIGHT } from "../src/data/terrain";
import { useStore } from "../src/state/store";
import { classifyPartial, isTerrainPayload, isTerrainStart, isTrialResult, type ModelResult, type SearchPayload, type TerrainPayload, type TrialResult } from "../src/worker/protocol";

const axis = (name: string, n = 3, log = false) => ({ name, values: Array.from({ length: n }, (_, k) => k + 1), log });
const trial = (i: number, j: number, cvF1 = 0.8, trainF1 = 0.85): TrialResult => ({
  kind: "trial",
  family: "tree",
  i,
  j,
  params: { max_depth: i + 1, min_samples_leaf: j + 1 },
  cvF1,
  cvF1Std: 0.01,
  trainF1,
  seconds: 0.2,
});
const model = (id: string, f1 = 0.8): ModelResult => ({
  modelId: id,
  family: "tree",
  label: id,
  params: {},
  status: "done",
  cv: { accuracy: f1, f1, rocAuc: null },
  holdout: { accuracy: f1, f1, rocAuc: null },
  overfitGap: 0.02,
});
const terrain = (over: Partial<TerrainPayload> = {}): TerrainPayload => ({
  kind: "terrain",
  family: "tree",
  x: axis("max_depth", 2),
  y: axis("min_samples_leaf", 2),
  trials: [trial(0, 0, 0.8), trial(1, 0, 0.82), trial(0, 1, 0.79)],
  skipped: 1,
  rows: 500,
  cvFolds: 3,
  seconds: 4.2,
  best: { i: 1, j: 0 },
  tuned: model("tree_tuned", 0.82),
  ...over,
});

describe("terrain runtime checks", () => {
  it("accepts valid trials, starts and payloads", () => {
    expect(isTrialResult(trial(0, 0))).toBe(true);
    expect(isTerrainStart({ kind: "terrainStart", family: "gboost", x: axis("a", 6, true), y: axis("b", 6), total: 36, rows: 5000, cvFolds: 3 })).toBe(true);
    expect(isTerrainPayload(terrain())).toBe(true);
    const { best: _b, tuned: _t, ...bare } = terrain({ trials: [], skipped: 4 });
    expect(isTerrainPayload(bare)).toBe(true);
  });

  it("rejects broken trials and payloads", () => {
    expect(isTrialResult({ ...trial(0, 0), kind: undefined })).toBe(false);
    expect(isTrialResult({ ...trial(0, 0), cvF1: 1.2 })).toBe(false);
    expect(isTrialResult({ ...trial(0, 0), params: { a: "x" } })).toBe(false);
    expect(isTrialResult(trial(3, 0), 3, 3)).toBe(false); // index past the axis
    expect(isTerrainPayload(terrain({ skipped: 0 }))).toBe(false); // trials + skipped must cover the grid
    expect(isTerrainPayload(terrain({ trials: [trial(0, 0), trial(0, 0), trial(1, 0)] }))).toBe(false); // a setting twice
    expect(isTerrainPayload(terrain({ best: { i: 1, j: 1 } }))).toBe(false); // best must be a finished trial
    expect(isTerrainPayload(terrain({ tuned: model("tree") }))).toBe(false); // must be "<family>_tuned"
    expect(isTerrainPayload({ ...terrain(), kind: "search" })).toBe(false);
  });
});

describe("classifyPartial", () => {
  it("tells models, starts and trials apart by `kind`", () => {
    expect(classifyPartial(model("logreg")).kind).toBe("model");
    expect(classifyPartial(trial(0, 0)).kind).toBe("trial");
    expect(classifyPartial({ kind: "terrainStart", family: "tree", x: axis("a"), y: axis("b"), total: 9, rows: 10, cvFolds: 3 }).kind).toBe("terrainStart");
    expect(classifyPartial({ ...trial(0, 0), cvF1: "x" }).kind).toBe("invalid");
    expect(classifyPartial({ kind: "other" }).kind).toBe("invalid");
    expect(classifyPartial({ modelId: "x" }).kind).toBe("invalid");
    expect(classifyPartial(null).kind).toBe("invalid");
  });
});

describe("finishedQuads", () => {
  it("draws only quads with all four corners finished", () => {
    expect(finishedQuads([trial(0, 0), trial(1, 0), trial(0, 1)], 3, 3)).toEqual([]);
    expect(finishedQuads([trial(0, 0), trial(1, 0), trial(0, 1), trial(1, 1)], 3, 3)).toEqual([[0, 0]]);
    const all = [];
    for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) all.push(trial(i, j));
    expect(finishedQuads(all, 3, 3)).toEqual([
      [0, 0],
      [1, 0],
      [0, 1],
      [1, 1],
    ]);
    // A hole in the middle removes all four quads around it.
    expect(finishedQuads(all.filter((t) => !(t.i === 1 && t.j === 1)), 3, 3)).toEqual([]);
  });
});

describe("heightScale", () => {
  it("rescales to the observed range and says so with real numbers", () => {
    const hs = heightScale([0.78, 0.81, 0.84]);
    expect(hs.height(0.78)).toBe(0);
    expect(hs.height(0.84)).toBeCloseTo(TERRAIN_HEIGHT);
    expect(hs.height(0.81)).toBeCloseTo(TERRAIN_HEIGHT / 2);
    expect(hs.label).toBe("Height zoomed to 0.78–0.84 F1");
  });
  it("uses 3 decimals when 2 would hide the range, and handles flat and empty input", () => {
    expect(heightScale([0.801, 0.804]).label).toBe("Height zoomed to 0.801–0.804 F1");
    const flat = heightScale([0.7, 0.7]);
    expect(flat.height(0.7)).toBe(TERRAIN_HEIGHT / 2);
    expect(flat.label).toContain("Flat");
    expect(heightScale([]).label).toBeNull();
  });
});

describe("small helpers", () => {
  it("grid positions, colours, labels, best", () => {
    expect([0, 1, 2].map((i) => gridPos(i, 3))).toEqual([-0.5, 0, 0.5]);
    expect(gapColor(0)).toEqual(gapColor(-0.1));
    expect(gapColor(0.15)).toEqual(gapColor(0.5));
    expect(gapColor(0.15)[0]).toBeGreaterThan(gapColor(0)[0]);
    expect(axisTitle({ name: "learning_rate", values: [0.1], log: true })).toBe("learning_rate (log-spaced steps)");
    expect(axisTitle({ name: "max_depth", values: [2], log: false })).toBe("max_depth (steps, not to scale)");
    expect(bestTrial([trial(2, 1, 0.9), trial(0, 2, 0.9), trial(1, 1, 0.9)])).toMatchObject({ i: 1, j: 1 });
    expect(bestTrial([])).toBeNull();
    expect(skippedNote(12)).toBe("12 settings not tried (time budget)");
    expect(skippedNote(0)).toBeNull();
    const slower: TerrainPayload = { ...terrain(), seconds: 99, trials: terrain().trials.map((t) => ({ ...t, seconds: 9 })) };
    expect(terrainCheckCode(terrain())).toBe(terrainCheckCode(slower));
    expect(terrainCheckCode(terrain())).not.toBe(terrainCheckCode(terrain({ trials: [trial(0, 0, 0.81), trial(1, 0, 0.82), trial(0, 1, 0.79)] })));
    expect(optimisticNote(36)).toBe("Best of 36 settings: its CV score is a little optimistic. The held-out score is the fair one.");
  });
});

describe("adding the tuned model", () => {
  const search = (): SearchPayload => ({
    results: [model("tree", 0.8), model("logreg", 0.75)],
    rankedBy: "f1_macro",
    cvFolds: 5,
    searchRows: 100,
    holdoutRows: 20,
    seconds: 1,
    tooGood: { flagged: false, reason: "" },
  });
  beforeEach(() => {
    useStore.getState().setSearch({ kind: "done", payload: search(), checkCode: "x", runId: 7 });
  });

  it("ranks it in, keeps the search run, and adds it once", () => {
    useStore.getState().setTune({ kind: "done", payload: terrain(), runId: 7, added: false });
    expect(useStore.getState().addTunedToLeaderboard()).toBe(true);
    const s = useStore.getState().search;
    expect(s.kind === "done" && s.runId).toBe(7);
    expect(s.kind === "done" && s.payload.results.map((r) => r.modelId)).toEqual(["tree_tuned", "tree", "logreg"]);
    expect(useStore.getState().addTunedToLeaderboard()).toBe(false);
  });

  it("refuses a tune from an earlier search run, and a new search clears the tune", () => {
    useStore.getState().setTune({ kind: "done", payload: terrain(), runId: 6, added: false });
    expect(useStore.getState().addTunedToLeaderboard()).toBe(false);
    useStore.getState().setSearch({ kind: "running", stage: "x", pct: 0, partials: [], startedAt: 8, cvFolds: 5 });
    expect(useStore.getState().tune.kind).toBe("idle");
  });
});
