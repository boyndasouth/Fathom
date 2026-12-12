import { beforeEach, describe, expect, it } from "vitest";
import { isOverfit, mergePartial, rankResults, searchCheckCode } from "../src/data/leaderboard";
import { useStore } from "../src/state/store";
import { isEvt, isModelResult, isSearchPayload, type ModelResult, type SearchPayload } from "../src/worker/protocol";

const scores = (f1: number) => ({ accuracy: f1, f1, rocAuc: 0.9 });

const done = (family: ModelResult["family"], f1: number, extra: Partial<ModelResult> = {}): ModelResult => ({
  modelId: family,
  family,
  label: family,
  params: { random_state: 42, max_depth: 8, early_stopping: false, C: 1.0, weights: "uniform", none: null },
  status: "done",
  cv: scores(f1),
  cvF1Std: 0.01,
  trainF1: Math.min(1, f1 + 0.02),
  overfitGap: 0.02,
  holdout: scores(f1),
  fitSeconds: 1.5,
  ...extra,
});

const skipped = (family: ModelResult["family"]): ModelResult => ({
  modelId: family,
  family,
  label: family,
  params: {},
  status: "skipped_budget",
  note: "Skipped to stay within the time budget.",
});

const payload = (): SearchPayload => ({
  results: [done("logreg", 0.8), done("baseline", 0.4, { cv: { accuracy: 0.6, f1: 0.4, rocAuc: 0.5 } }), skipped("forest")],
  rankedBy: "f1_macro",
  cvFolds: 5,
  searchRows: 1600,
  holdoutRows: 400,
  seconds: 12.3,
  tooGood: { flagged: false, reason: "" },
});

describe("isModelResult", () => {
  it("accepts finished, skipped and failed results", () => {
    expect(isModelResult(done("gboost", 0.9))).toBe(true);
    expect(isModelResult(skipped("forest"))).toBe(true);
    expect(isModelResult({ ...skipped("svm"), status: "failed", note: "Not offered" })).toBe(true);
    expect(isModelResult(done("logreg", 0.9, { cv: { accuracy: 0.9, f1: 0.9, rocAuc: null } }))).toBe(true);
    expect(isModelResult(done("tree", 0.9, { overfitGap: -0.01 }))).toBe(true);
  });

  it("rejects bad shapes", () => {
    for (const x of [null, 1, "x", [], {}]) expect(isModelResult(x)).toBe(false);
    expect(isModelResult({ ...done("logreg", 0.9), family: "xgboost" })).toBe(false);
    expect(isModelResult({ ...done("logreg", 0.9), status: "running" })).toBe(false);
    expect(isModelResult({ ...done("logreg", 0.9), cv: undefined })).toBe(false); // done needs scores
    expect(isModelResult({ ...done("logreg", 0.9), cv: { accuracy: 1.2, f1: 0.9, rocAuc: null } })).toBe(false);
    expect(isModelResult({ ...done("logreg", 0.9), cv: { accuracy: 0.9, f1: Number.NaN, rocAuc: null } })).toBe(false);
    expect(isModelResult({ ...done("logreg", 0.9), params: { x: [1] } })).toBe(false);
    expect(isModelResult({ ...skipped("forest"), note: undefined })).toBe(false); // skipped must say why
    expect(isModelResult({ ...done("logreg", 0.9), fitSeconds: -1 })).toBe(false);
  });
});

describe("isSearchPayload", () => {
  it("accepts a valid payload", () => {
    expect(isSearchPayload(payload())).toBe(true);
    expect(
      isSearchPayload({ ...payload(), tooGood: { flagged: true, reason: "r", relatedFinding: '"leaky" alone…' } }),
    ).toBe(true);
  });

  it("rejects bad payloads", () => {
    expect(isSearchPayload(null)).toBe(false);
    expect(isSearchPayload({ ...payload(), rankedBy: "accuracy" })).toBe(false);
    expect(isSearchPayload({ ...payload(), cvFolds: 1 })).toBe(false);
    expect(isSearchPayload({ ...payload(), results: [{}] })).toBe(false);
    expect(isSearchPayload({ ...payload(), tooGood: { flagged: "no", reason: "" } })).toBe(false);
    const { tooGood: _t, ...noFlag } = payload();
    expect(isSearchPayload(noFlag)).toBe(false);
  });
});

describe("progress events with a partial result", () => {
  it("are valid events", () => {
    expect(isEvt({ type: "progress", id: "search-1", stage: "Random forest: fold 2 of 5", pct: 40 })).toBe(true);
    expect(isEvt({ type: "progress", id: "search-1", stage: "done", pct: 50, partial: done("tree", 0.8) })).toBe(true);
  });
});

describe("rankResults", () => {
  it("ranks by CV F1, ties by family order, skipped and failed last", () => {
    const ranked = rankResults([skipped("knn"), done("forest", 0.8), done("tree", 0.8), skipped("gboost"), done("logreg", 0.9)]);
    expect(ranked.map((r) => r.modelId)).toEqual(["logreg", "tree", "forest", "gboost", "knn"]);
  });

  it("does not change its input", () => {
    const input = [done("tree", 0.5), done("logreg", 0.9)];
    rankResults(input);
    expect(input.map((r) => r.modelId)).toEqual(["tree", "logreg"]);
  });
});

describe("mergePartial", () => {
  it("appends new models and replaces a model with the same id", () => {
    const a = mergePartial([], done("baseline", 0.4));
    const b = mergePartial(a, done("logreg", 0.8));
    const c = mergePartial(b, done("logreg", 0.85));
    expect(c.map((r) => [r.modelId, r.cv?.f1])).toEqual([
      ["baseline", 0.4],
      ["logreg", 0.85],
    ]);
    expect(b).toHaveLength(2); // earlier arrays are untouched
    expect(b[1].cv?.f1).toBe(0.8);
  });
});

describe("overfit badge and check code", () => {
  it("flags a gap over 0.10 only", () => {
    expect(isOverfit(done("tree", 0.8, { overfitGap: 0.2 }))).toBe(true);
    expect(isOverfit(done("tree", 0.8, { overfitGap: 0.1 }))).toBe(false);
    expect(isOverfit(skipped("tree"))).toBe(false);
  });

  it("ignores timings but not scores", () => {
    const p = payload();
    const slower = { ...p, seconds: 99, results: p.results.map((r) => ({ ...r, fitSeconds: r.fitSeconds && 9 })) };
    expect(searchCheckCode(slower)).toBe(searchCheckCode(p));
    const different = { ...p, results: [done("logreg", 0.81), ...p.results.slice(1)] };
    expect(searchCheckCode(different)).not.toBe(searchCheckCode(p));
  });
});

describe("store: live leaderboard", () => {
  beforeEach(() => {
    useStore.setState({ search: { kind: "idle" } });
  });

  it("merges partial results while running and keeps the stage and pct", () => {
    const { setSearch, searchProgress } = useStore.getState();
    setSearch({ kind: "running", stage: "Starting", pct: 0, partials: [], startedAt: 1, cvFolds: 5 });
    searchProgress("Logistic regression: fold 1 of 5", 10);
    searchProgress("Baseline: done", 17, done("baseline", 0.4));
    searchProgress("Logistic regression: done", 33, done("logreg", 0.8));
    const s = useStore.getState().search;
    expect(s.kind).toBe("running");
    if (s.kind !== "running") return;
    expect(s.stage).toBe("Logistic regression: done");
    expect(s.pct).toBe(33);
    expect(s.partials.map((r) => r.modelId)).toEqual(["baseline", "logreg"]);
  });

  it("ignores progress when no search is running", () => {
    useStore.getState().searchProgress("late event", 50, done("tree", 0.7));
    expect(useStore.getState().search).toEqual({ kind: "idle" });
  });

  it("clears the leaderboard when the checks run again", () => {
    useStore.getState().setSearch({ kind: "done", payload: payload(), checkCode: "abc", runId: 1 });
    useStore.getState().setPreflight({ kind: "running", stage: "x", pct: 0 });
    expect(useStore.getState().search).toEqual({ kind: "idle" });
  });
});
