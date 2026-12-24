// M13a: the one-line answers above the findings and the leaderboard.
import { describe, expect, it } from "vitest";
import { advancedSummary, findingsSummary, resultSummary } from "../src/ui/summary";
import type { Finding, ModelResult, RegModelResult, RegSearchPayload, SearchPayload, Severity } from "../src/worker/protocol";

const model = (family: ModelResult["family"], label: string, cv: number, test: number | null, extra: Partial<ModelResult> = {}): ModelResult => ({
  modelId: family,
  family,
  label,
  params: {},
  status: "done",
  cv: { accuracy: cv, f1: cv, rocAuc: 0.5 },
  cvF1Std: 0.01,
  overfitGap: 0.02,
  ...(test === null ? {} : { holdout: { accuracy: test, f1: test, rocAuc: 0.5 } }),
  fitSeconds: 1,
  ...extra,
});
const base = model("baseline", "Baseline", 0.38, 0.38);
const tree = model("tree", "Decision tree", 0.8, 0.81);
const search = (results: ModelResult[], tooGood: SearchPayload["tooGood"] = { flagged: false, reason: "" }) =>
  ({ results, cvFolds: 5, searchRows: 100, holdoutRows: 25, seconds: 1, tooGood }) as unknown as SearchPayload;

const reg = (family: RegModelResult["family"], label: string, cv: number, test: number, extra: Partial<RegModelResult> = {}) =>
  ({ task: "regression", modelId: family, family, label, params: {}, status: "done", cv: { rmse: cv, mae: cv, r2: 0.5 }, holdout: { rmse: test, mae: test, r2: 0.5 }, overfitGap: 0, ...extra }) as RegModelResult;
const regSearch = (results: RegModelResult[]) => ({ ...search([]), task: "regression", rankedBy: "rmse", results }) as unknown as RegSearchPayload;

describe("resultSummary", () => {
  it("names the top model, how it was picked, and the baseline's score", () => {
    const s = resultSummary(search([base, model("logreg", "Logistic regression", 0.7, 0.9), tree]), "y")!;
    expect(s.tone).toBe("good");
    expect(s.text).toBe(
      "Decision tree came first in cross-validation. On the test rows it gets an F1 (macro) of 0.810, against 0.380 for always guessing the most common class. Higher is better.",
    );
  });

  it("uses errors in the target's units for regression, where lower is better", () => {
    const s = resultSummary(regSearch([reg("baseline", "Baseline", 10, 10), reg("forest", "Random forest", 4, 4.25)]), "price")!;
    expect(s.tone).toBe("good");
    expect(s.text).toContain("Random forest came first");
    expect(s.text).toContain("RMSE) of 4.250 in “price” units, against 10.00 for always guessing the average. Lower is better.");
  });

  it("does not praise a baseline win", () => {
    const s = resultSummary(search([model("baseline", "Baseline", 0.5, 0.5), model("tree", "Decision tree", 0.4, 0.6)]), "y")!;
    expect(s.tone).toBe("caution");
    expect(s.text).toMatch(/^No model beat always guessing the most common class/);
    expect(resultSummary(regSearch([reg("baseline", "Baseline", 3, 3), reg("tree", "Decision tree", 4, 2)]), "y")!.text).toMatch(/^No model beat always guessing the average/);
  });

  it("says so when the winner is no better than the baseline on the test rows", () => {
    for (const test of [0.3, 0.38, 0.3804]) {
      const s = resultSummary(search([base, model("tree", "Decision tree", 0.8, test)]), "y")!;
      expect(s.tone).toBe("caution");
      expect(s.text).toContain("did no better than always guessing");
    }
    expect(resultSummary(regSearch([reg("baseline", "Baseline", 10, 10), reg("tree", "Decision tree", 4, 11)]), "y")!.tone).toBe("caution");
  });

  it("points to the warning instead of a score when results look too good", () => {
    const s = resultSummary(search([base, tree], { flagged: true, reason: "x" }), "y")!;
    expect(s.tone).toBe("caution");
    expect(s.text).toMatch(/too good to be true/);
    expect(s.text).not.toMatch(/0\.8|came first/);
  });

  it("mentions memorising", () => {
    const s = resultSummary(search([base, { ...tree, overfitGap: 0.2 }]), "y")!;
    expect(s.tone).toBe("caution");
    expect(s.text).toMatch(/may be memorising/);
  });

  it("copes with missing models, baselines and test scores", () => {
    const failed: ModelResult = { modelId: "tree", family: "tree", label: "Decision tree", params: {}, status: "failed", note: "x" };
    const cases = [search([base, failed]), search([failed]), search([tree]), search([base, model("tree", "Decision tree", 0.8, null)]), search([model("baseline", "Baseline", 0.3, null), tree])];
    for (const c of cases) {
      const s = resultSummary(c, "y")!;
      expect(s.tone).toBe("caution");
      expect(s.text).not.toMatch(/undefined|NaN|null|–/);
    }
    expect(resultSummary(cases[0], "y")!.text).toMatch(/^No model finished/);
    expect(resultSummary(search([]), "y")).toBeNull();
  });
});

describe("findingsSummary and advancedSummary", () => {
  const f = (severity: Severity) => ({ severity }) as Finding;
  it("counts by severity and leaves out empty groups", () => {
    expect(findingsSummary([f("info"), f("high"), f("warning"), f("warning")])).toBe("1 to fix, 2 to look at, 1 to know");
    expect(findingsSummary([f("info")])).toBe("1 to know");
    expect(findingsSummary([])).toBe("No problems found");
  });
  it("shows the current choices", () => {
    expect(advancedSummary(5, 90, 0)).toBe("5 folds, 90 s");
    expect(advancedSummary(3, 120, 1)).toBe("3 folds, 120 s, 1 extra model");
    expect(advancedSummary(3, 120, 2)).toBe("3 folds, 120 s, 2 extra models");
  });
});
