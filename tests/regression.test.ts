// M10a: regression targets: the task override, regression payload checks, ranking. M10b removed the holding
// gate; its tests now check that every stage and every tour step is there for regression.
import { beforeEach, describe, expect, it } from "vitest";
import { familyChoices, fmtAmount, isOverfit, mergePartial, rankResults, searchCheckCode } from "../src/data/leaderboard";
import type { ColumnProfile, DatasetProfile } from "../src/data/profile";
import * as taskModule from "../src/data/task";
import { activeTask, fewValuesWarning, tourStepsFor } from "../src/data/task";
import { bestTrial, heightScale, terrainCheckCode, terrainScoreLabel, trialNums } from "../src/data/terrain";
import { useStore } from "../src/state/store";
import { REGRESSION_STEP_TEXT, TOUR_STEPS } from "../src/ui/tourSteps";
import {
  classifyPartial,
  isLoadCsvResult,
  isModelResult,
  isSearchPayload,
  isTerrainPayload,
  isTerrainStart,
  isTrialResult,
  taskOf,
  type RegModelResult,
  type RegSearchPayload,
  type RegTerrainPayload,
  type RegTrialResult,
} from "../src/worker/protocol";

const reg = (r2: number, rmse: number, mae = rmse * 0.8) => ({ r2, rmse, mae });

const done = (family: RegModelResult["family"], rmse: number, extra: Partial<RegModelResult> = {}): RegModelResult => ({
  task: "regression",
  modelId: family,
  family,
  label: family,
  params: { alpha: 1.0, random_state: 42 },
  status: "done",
  cv: reg(0.5, rmse),
  cvRmseStd: 1.2,
  trainR2: 0.55,
  overfitGap: 0.05,
  holdout: reg(0.45, rmse + 1),
  fitSeconds: 0.4,
  errors: {
    modelId: family,
    mae: rmse * 0.8,
    rmse,
    medianAbsError: rmse * 0.6,
    largest: [
      { rowId: 78, actual: 200, predicted: 72.5, error: -127.5 },
      { rowId: 9, actual: 25, predicted: 145.2, error: 120.2 },
    ],
  },
  ...extra,
});

const payload = (): RegSearchPayload => ({
  task: "regression",
  results: [done("logreg", 53.2), done("forest", 55.4), done("baseline", 77.6, { cv: reg(-0.0003, 77.6) })],
  rankedBy: "rmse",
  cvFolds: 5,
  searchRows: 353,
  holdoutRows: 89,
  seconds: 9.4,
  tooGood: { flagged: false, reason: "" },
});

describe("regression runtime checks", () => {
  it("accepts a regression ModelResult and SearchPayload", () => {
    expect(isModelResult(done("logreg", 53.2))).toBe(true);
    expect(isModelResult({ task: "regression", modelId: "knn", family: "knn", label: "k", params: {}, status: "skipped_budget", note: "x" })).toBe(true);
    expect(isSearchPayload(payload())).toBe(true);
    // R² can be negative (worse than the average), so a bad model still passes.
    expect(isModelResult(done("tree", 90, { cv: reg(-0.4, 90), overfitGap: 1.3 }))).toBe(true);
  });

  it("rejects malformed regression results", () => {
    expect(isModelResult({ ...done("logreg", 53.2), cv: { r2: 0.5, rmse: -1, mae: 1 } })).toBe(false);
    expect(isModelResult({ ...done("logreg", 53.2), cv: { r2: 1.5, rmse: 1, mae: 1 } })).toBe(false);
    expect(isModelResult({ ...done("logreg", 53.2), cv: { accuracy: 0.5, f1: 0.5, rocAuc: null } })).toBe(false);
    expect(isModelResult({ ...done("logreg", 53.2), holdout: undefined })).toBe(false);
    expect(isModelResult({ ...done("logreg", 53.2), errors: { ...done("logreg", 1).errors!, modelId: "tree" } })).toBe(false);
    expect(isModelResult({ ...done("logreg", 53.2), task: "clustering" })).toBe(false);
  });

  it("never mixes tasks in one search", () => {
    const p = payload();
    expect(isSearchPayload({ ...p, rankedBy: "f1_macro" })).toBe(false);
    expect(isSearchPayload({ ...p, task: undefined })).toBe(false); // classification payload with regression results
    const { task: _t, ...cls } = done("logreg", 1);
    expect(isSearchPayload({ ...p, results: [...p.results, cls] })).toBe(false);
  });

  it("treats a missing task as classification (payloads from before M10)", () => {
    expect(taskOf({})).toBe("classification");
    expect(taskOf(payload())).toBe("regression");
    expect(isLoadCsvResult({ rows: 1, columns: 2, droppedMissingTarget: 0 })).toBe(true);
    expect(isLoadCsvResult({ rows: 1, columns: 2, droppedMissingTarget: 0, task: "regression" })).toBe(true);
    expect(isLoadCsvResult({ rows: 1, columns: 2, droppedMissingTarget: 0, task: "numbers" })).toBe(false);
  });
});

describe("regression ranking", () => {
  it("ranks by CV RMSE, lowest first; ties keep family order; skipped last", () => {
    const skipped: RegModelResult = { task: "regression", modelId: "gboost", family: "gboost", label: "g", params: {}, status: "skipped_budget", note: "x" };
    const ranked = rankResults([done("baseline", 77.6), skipped, done("forest", 53.2), done("logreg", 53.2), done("tree", 60)]);
    expect(ranked.map((r) => r.modelId)).toEqual(["logreg", "forest", "tree", "baseline", "gboost"]);
  });

  it("merges streamed results and flags overfitting on the R² gap", () => {
    const merged = mergePartial([done("logreg", 60)], done("logreg", 50));
    expect(merged).toHaveLength(1);
    expect(merged[0].cv!.rmse).toBe(50);
    expect(isOverfit(done("tree", 70, { overfitGap: 0.84 }))).toBe(true);
    expect(isOverfit(done("logreg", 53, { overfitGap: 0.02 }))).toBe(false);
  });

  it("gives a stable check code that ignores timings", () => {
    const p = payload();
    const slower = { ...p, seconds: 99, results: p.results.map((r) => ({ ...r, fitSeconds: 9 })) };
    expect(searchCheckCode(p)).toBe(searchCheckCode(slower));
  });

  it("names the families for regression", () => {
    const choices = familyChoices("regression");
    expect(choices.find((c) => c.family === "logreg")!.label).toBe("Linear regression (ridge)");
    expect(choices.find((c) => c.family === "knn")!.defaultOn).toBe(false);
    expect(familyChoices("classification").find((c) => c.family === "logreg")!.label).toBe("Logistic regression");
  });

  it("formats amounts in target units", () => {
    expect(fmtAmount(53.197435)).toBe("53.20");
    expect(fmtAmount(1234567.8)).toBe("1,234,568");
    expect(fmtAmount(0.0004321)).toBe("0.0004321");
    expect(fmtAmount(0)).toBe("0");
    expect(fmtAmount(undefined)).toBe("–");
  });
});

describe("regression terrain", () => {
  const trial = (i: number, j: number, score: number, trainScore = score + 0.1): RegTrialResult => ({
    kind: "trial",
    task: "regression",
    family: "tree",
    i,
    j,
    params: { max_depth: i + 2, min_samples_leaf: j + 1 },
    score,
    scoreStd: 0.04,
    trainScore,
    scoreLabel: "R²",
    seconds: 0.01,
  });
  const terrain = (trials: RegTrialResult[]): RegTerrainPayload => ({
    kind: "terrain",
    task: "regression",
    scoreLabel: "R²",
    family: "tree",
    x: { name: "max_depth", values: [2, 3], log: false },
    y: { name: "min_samples_leaf", values: [1, 2], log: false },
    trials,
    skipped: 4 - trials.length,
    rows: 353,
    cvFolds: 3,
    seconds: 0.4,
  });

  it("accepts regression trials, starts and payloads", () => {
    expect(isTrialResult(trial(0, 0, -0.2))).toBe(true);
    expect(isTrialResult({ ...trial(0, 0, 0.4), scoreLabel: "F1" })).toBe(false);
    expect(isTrialResult({ ...trial(0, 0, 0.4), cvF1: 0.4, task: undefined })).toBe(false);
    expect(isTerrainPayload(terrain([trial(0, 0, 0.3), trial(1, 0, 0.4)]))).toBe(true);
    expect(isTerrainPayload({ ...terrain([trial(0, 0, 0.3)]), scoreLabel: undefined })).toBe(false);
    const start = { kind: "terrainStart", task: "regression", scoreLabel: "R²", family: "tree", x: terrain([]).x, y: terrain([]).y, total: 4, rows: 353, cvFolds: 3 };
    expect(isTerrainStart(start)).toBe(true);
    expect(classifyPartial(trial(0, 0, 0.3)).kind).toBe("trial");
    expect(classifyPartial(done("logreg", 1)).kind).toBe("model");
  });

  it("uses R² for the height, the best trial and the label", () => {
    const trials = [trial(0, 0, 0.2), trial(1, 0, 0.42), trial(0, 1, 0.42)];
    expect(trialNums(trials[1])).toEqual({ score: 0.42, std: 0.04, train: 0.52, label: "R²" });
    expect(bestTrial(trials)).toMatchObject({ i: 1, j: 0 });
    expect(heightScale(trials.map((t) => t.score), "R²").label).toBe("Height zoomed to 0.20–0.42 R²");
    expect(terrainScoreLabel(terrain(trials))).toBe("R²");
    expect(terrainScoreLabel({})).toBe("F1");
    expect(terrainCheckCode(terrain(trials))).toBe(terrainCheckCode(terrain(trials.map((t) => ({ ...t, seconds: 5 })))));
    expect(terrainCheckCode(terrain(trials))).not.toBe(terrainCheckCode(terrain([trial(0, 0, 0.21), ...trials.slice(1)])));
  });
});

describe("no holding state left (M10b)", () => {
  it("the gate and its message are gone", () => {
    expect("holdingFor" in taskModule).toBe(false);
    expect("REGRESSION_COMING" in taskModule).toBe(false);
    expect("REGRESSION_TOUR_SKIP" in taskModule).toBe(false);
  });

  it("follows the task the checks ran with, else the picker", () => {
    expect(activeTask({ preflight: { kind: "idle" }, taskType: "regression" })).toBe("regression");
    expect(activeTask({ preflight: { kind: "done", task: "classification" }, taskType: "regression" })).toBe("classification");
    expect(activeTask({ preflight: { kind: "done", task: "regression" }, taskType: null })).toBe("regression");
  });

  it("keeps every tour step for regression, in regression wording", () => {
    const steps = tourStepsFor(TOUR_STEPS, "regression");
    expect(steps.map((s) => s.id)).toEqual(TOUR_STEPS.map((s) => s.id));
    for (const s of steps) {
      if (REGRESSION_STEP_TEXT[s.id]) expect(s.body).toBe(REGRESSION_STEP_TEXT[s.id]);
      else expect(s.body).toBe(TOUR_STEPS.find((t) => t.id === s.id)!.body);
    }
    expect(steps.find((s) => s.id === "cloud")!.body).toMatch(/2nd and 98th percentiles/);
    expect(steps.find((s) => s.id === "boundaries")!.body).toMatch(/Bands/);
    expect(steps.find((s) => s.id === "leaderboard")!.body).toMatch(/RMSE/);
    expect(tourStepsFor(TOUR_STEPS, "classification")).toEqual(TOUR_STEPS);
  });

  it("warns when a regression target has few values", () => {
    expect(fewValuesWarning("regression", 5)).toBe(true);
    expect(fewValuesWarning("regression", 10)).toBe(false);
    expect(fewValuesWarning("classification", 5)).toBe(false);
  });
});

describe("task override in the store", () => {
  const col = (name: string, over: Partial<ColumnProfile> = {}): ColumnProfile => ({
    name, type: "number", missingPct: 0, unique: 300, min: 0, max: 1, samples: [], ...over,
  });
  const profile = (columns: ColumnProfile[]): DatasetProfile => ({ rows: 442, columns, sampled: false, ms: 1 });
  const file = { name: "diabetes.csv", bytes: 1000, rows: 442, loadMs: 5 };
  const doneChecks = {
    kind: "done" as const,
    payload: { findings: [], columns: [], rows: 442, ms: 1 },
    checkCode: "x",
    droppedMissingTarget: 0,
    sampled: false,
    task: "classification" as const,
  };

  beforeEach(() => {
    useStore.getState().setLoaded(file, profile([col("bmi"), col("level", { unique: 5 }), col("target", { unique: 214 })]));
  });

  it("detects regression for a number target with many values, and can be overridden both ways", () => {
    const s = useStore.getState();
    expect(s.targetColumn).toBe("target");
    expect(s.detectedTask).toBe("regression");
    expect(s.taskType).toBe("regression");
    s.setTask("classification");
    expect(useStore.getState()).toMatchObject({ taskType: "classification", taskOverride: "classification" });
    useStore.getState().setTask("regression");
    expect(useStore.getState()).toMatchObject({ taskType: "regression", taskOverride: null });
  });

  it("allows regression on a 5-value integer target (with the warning)", () => {
    useStore.getState().setTarget("level");
    expect(useStore.getState().taskType).toBe("classification");
    useStore.getState().setTask("regression");
    const s = useStore.getState();
    expect(s.taskType).toBe("regression");
    expect(fewValuesWarning(s.taskType, 5)).toBe(true);
  });

  it("clears checks and models when the task changes, and the override when the target changes", () => {
    useStore.getState().setPreflight(doneChecks);
    useStore.getState().setTask("classification");
    expect(useStore.getState().preflight.kind).toBe("idle");
    useStore.getState().setTarget("bmi");
    expect(useStore.getState()).toMatchObject({ taskOverride: null, taskType: "regression" });
  });

  it("keeps the override when only the sample changes", () => {
    useStore.getState().setTask("classification");
    useStore.getState().setProfile(profile([col("bmi"), col("target", { unique: 180 })]), "s1");
    expect(useStore.getState()).toMatchObject({ targetColumn: "target", taskType: "classification", taskOverride: "classification" });
  });
});
