// M11: the support vector machine family in the UI: its choice, the leaderboard notes, the terrain axes.
import { describe, expect, it } from "vitest";
import {
  FAMILY_CHOICES,
  FAMILY_ORDER,
  familyChoices,
  isSvmModel,
  PLATT_NOTE,
  probaMismatchNote,
  rankResults,
  rowCapNote,
  SVM_MAX_ROWS,
  SVM_SWAP_NOTE,
} from "../src/data/leaderboard";
import { axisName, axisTitle, settingsText } from "../src/data/terrain";
import { isModelResult, TUNE_FAMILIES, type ModelResult } from "../src/worker/protocol";

const svmResult = (over: Partial<ModelResult> = {}): ModelResult => ({
  modelId: "svm",
  family: "svm",
  label: "Support vector machine (RBF)",
  params: { kernel: "rbf", C: 1, gamma: "scale", probability: true, random_state: 42, maxRows: 5000 },
  status: "done",
  cv: { accuracy: 0.98, f1: 0.97, rocAuc: 0.99 },
  cvF1Std: 0.01,
  trainF1: 0.99,
  overfitGap: 0.02,
  holdout: { accuracy: 0.97, f1: 0.96, rocAuc: 0.99 },
  fitSeconds: 1.2,
  probaMismatch: 1,
  ...over,
});

describe("the SVM choice", () => {
  it("is labelled, off by default and marked slow, like nearest neighbours", () => {
    const svm = FAMILY_CHOICES.find((c) => c.family === "svm")!;
    expect(svm.label).toBe("Support vector machine (RBF)");
    expect(svm.defaultOn).toBe(false);
    expect(svm.slowNote).toBe("Slow in the browser on large data");
    expect(svm.slowNote).toBe(FAMILY_CHOICES.find((c) => c.family === "knn")!.slowNote);
    expect(svm.hint).toContain("5,000 rows");
  });

  it("keeps the same label for regression, with its own hint", () => {
    const reg = familyChoices("regression").find((c) => c.family === "svm")!;
    expect(reg.label).toBe("Support vector machine (RBF)");
    expect(reg.hint).toContain("5,000 rows");
    expect(reg.defaultOn).toBe(false);
  });

  it("leaves the default model set unchanged", () => {
    expect(FAMILY_CHOICES.filter((c) => c.defaultOn).map((c) => c.family)).toEqual(["logreg", "tree", "gboost", "forest"]);
  });

  it("runs last and ranks after the other families on a tie (as search.py)", () => {
    // Last of Python's families; M12's network (trained in TF.js after Python's search) comes after it.
    expect(FAMILY_ORDER.slice(-2)).toEqual(["svm", "mlp_tfjs"]);
    const tied = ["svm", "knn", "logreg"].map((f) => svmResult({ modelId: f, family: f as ModelResult["family"] }));
    expect(rankResults(tied).map((r) => r.family)).toEqual(["logreg", "knn", "svm"]);
  });

  it("can be tuned", () => {
    expect(TUNE_FAMILIES).toContain("svm");
  });
});

describe("leaderboard notes", () => {
  it("names the Platt scaling", () => {
    expect(PLATT_NOTE).toBe(
      "Probabilities are estimated by an extra calibration step (Platt scaling), so they can disagree slightly with the predicted class.",
    );
  });

  it("shows the row cap only when it applied", () => {
    expect(SVM_MAX_ROWS).toBe(5000);
    expect(rowCapNote(svmResult(), 10_000)).toBe("Trained on 5,000 rows (support vector machines get slow on more)");
    expect(rowCapNote(svmResult(), 5000)).toBeNull();
    expect(rowCapNote(svmResult(), 275)).toBeNull();
    expect(rowCapNote(svmResult(), null)).toBeNull(); // still streaming: the search's row count isn't known yet
    expect(rowCapNote(svmResult({ params: { C: 1 } }), 10_000)).toBeNull(); // other families have no cap
  });

  it("counts the rows where the class and the top probability disagree", () => {
    expect(probaMismatchNote(1, 69)).toBe("On 1 of 69 test rows, the predicted class isn't the one with the highest probability.");
    expect(probaMismatchNote(3, null)).toBe("On 3 test rows, the predicted class isn't the one with the highest probability.");
    expect(probaMismatchNote(1, null)).toBe("On 1 test row, the predicted class isn't the one with the highest probability.");
    expect(probaMismatchNote(0, 69)).toBeNull();
    expect(probaMismatchNote(undefined, 69)).toBeNull();
  });

  it("says why the explorer has no exact contributions for an SVM", () => {
    expect(SVM_SWAP_NOTE).toMatch(/no per-column weights/);
    expect(isSvmModel("svm") && isSvmModel("svm_tuned")).toBe(true);
    expect(isSvmModel("knn") || isSvmModel(null)).toBe(false);
  });
});

describe("protocol", () => {
  it("accepts an SVM result with its row cap and mismatch count", () => {
    expect(isModelResult(svmResult())).toBe(true);
    expect(isModelResult(svmResult({ probaMismatch: 0 }))).toBe(true);
  });

  it("rejects a mismatch count that isn't a whole number of rows", () => {
    expect(isModelResult(svmResult({ probaMismatch: -1 }))).toBe(false);
    expect(isModelResult(svmResult({ probaMismatch: 1.5 }))).toBe(false);
  });
});

describe("terrain axis labels", () => {
  const C = { name: "C", values: [0.1, 0.3, 1, 3, 10, 30], log: true };
  const gamma = { name: "gamma", values: [0.1, 0.3, 1, 3, 10, 30], log: true };

  it('labels the SVM\'s gamma "× default"', () => {
    expect(axisTitle(gamma, "svm", "classification")).toBe("gamma × default (log-spaced steps)");
    expect(axisTitle(gamma, "svm", "regression")).toBe("gamma × default (log-spaced steps)");
  });

  it("labels C as a multiplier for regression only", () => {
    expect(axisTitle(C, "svm", "classification")).toBe("C (log-spaced steps)");
    expect(axisTitle(C, "svm", "regression")).toBe("C × rule of thumb (log-spaced steps)");
  });

  it("leaves the other families' axes alone", () => {
    expect(axisTitle({ name: "max_depth", values: [2, 4], log: false })).toBe("max_depth (steps, not to scale)");
    expect(axisName({ name: "gamma" }, "gboost", "regression")).toBe("gamma");
  });

  it("writes settings with their multipliers", () => {
    expect(settingsText({ C: 3, gamma: 0.3 }, "svm", "classification")).toBe("C = 3, gamma = 0.3 × default");
    expect(settingsText({ C: 3, gamma: 0.3 }, "svm", "regression")).toBe("C = 3 × rule of thumb, gamma = 0.3 × default");
    expect(settingsText({ max_depth: 4, min_samples_leaf: 5 }, "tree")).toBe("max_depth = 4, min_samples_leaf = 5");
  });
});
