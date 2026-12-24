// M13b: the short leaderboard, one-line stages, Explore tabs and info tips.
// The repo has no DOM test library, so what needs a page (focus, Esc, outside clicks) is in docs/manual-check.md;
// here the sources are scanned for leftover hover-only explanations and for the tour's targets.
import { readdirSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { preflightCheckCode } from "../src/data/checkCode";
import { overfitWhy, primaryBadge, rowBadges, scoreBar, scoreBarNote, tooGoodModelId } from "../src/data/leaderboard";
import { terrainCheckCode } from "../src/data/terrain";
import { nextStage, type DepthProgress } from "../src/ui/depth";
import { shownTab, tabBlocked, tabForKey, tabLabel } from "../src/ui/exploreState";
import { readFlag, writeFlag } from "../src/ui/sessionFlag";
import { changeWarning, findingLines, surfaceLine } from "../src/ui/stageLines";
import { TOUR_STEPS } from "../src/ui/tourSteps";
import type { AnyModelResult, Finding, ModelResult, RegModelResult } from "../src/worker/protocol";

const cls = (family: string, f1: number, extra: object = {}) =>
  ({ modelId: family, family, label: family, params: {}, status: "done", cv: { f1, accuracy: f1, rocAuc: 0.5 }, trainF1: f1, overfitGap: 0, ...extra }) as unknown as ModelResult;
const reg = (family: string, rmse: number, extra: object = {}) =>
  ({ task: "regression", modelId: family, family, label: family, params: {}, status: "done", cv: { rmse, mae: rmse, r2: 0.5 }, overfitGap: 0, ...extra }) as unknown as RegModelResult;

describe("score bar", () => {
  it("shows F1 on a fixed 0–1 scale for classification, whatever the baseline", () => {
    expect(scoreBar(cls("tree", 0.8), cls("baseline", 0.4))).toEqual({ value: 0.8, label: "0.800" });
    expect(scoreBar(cls("tree", 0.8), undefined).value).toBe(0.8);
  });
  it("shows the share of the guessing error removed for regression", () => {
    const b = scoreBar(reg("tree", 2.5), reg("baseline", 10));
    expect(b.value).toBeCloseTo(0.75);
    expect(b.label).toBe("2.500");
  });
  it("is empty when the baseline does better or is missing", () => {
    expect(scoreBar(reg("tree", 12), reg("baseline", 10)).value).toBe(0);
    expect(scoreBar(reg("baseline", 10), reg("baseline", 10)).value).toBe(0);
    expect(scoreBar(reg("tree", 2), undefined)).toEqual({ value: 0, label: "2.000" });
    expect(scoreBar(reg("tree", 0), reg("baseline", 0)).value).toBe(0);
  });
  it("explains itself", () => {
    expect(scoreBarNote("classification", "y")).toMatch(/0 to 1/);
    expect(scoreBarNote("regression", "price")).toMatch(/“price” units.*guessing error/);
  });
});

describe("row badge", () => {
  const busy = cls("svm", 0.9, { params: { maxRows: 5000 }, overfitGap: 0.3, engine: "tfjs" });
  it("follows the priority order and keeps the rest", () => {
    expect(rowBadges(busy, true, 9000).map((b) => b.kind)).toEqual(["too_good", "overfit", "capped", "tfjs"]);
    expect(primaryBadge(busy, false, 9000)?.kind).toBe("overfit");
    expect(primaryBadge({ ...busy, overfitGap: 0 }, false, 9000)).toEqual({ kind: "capped", text: "Trained on 5,000 rows" });
    expect(primaryBadge({ ...busy, overfitGap: 0 }, false, 3000)?.kind).toBe("tfjs"); // the cap didn't apply
    expect(primaryBadge(cls("tree", 0.5), false, 9000)).toBeNull();
  });
  it("covers models that did not finish", () => {
    expect(rowBadges({ ...busy, status: "failed" }, false, 9000).map((b) => b.kind)).toEqual(["failed"]);
    expect(primaryBadge({ ...busy, status: "skipped_budget" }, false)?.kind).toBe("skipped");
  });
  it("marks the model the verdict names, not every model", () => {
    const all: AnyModelResult[] = [cls("baseline", 0.3), cls("tree", 0.8), cls("forest", 0.95)];
    expect(tooGoodModelId(all, { flagged: true, reason: "tree gets 99.1% accuracy in cross-validation." })).toBe("tree");
    expect(tooGoodModelId(all, { flagged: true, reason: "?" })).toBe("forest");
    expect(tooGoodModelId(all, { flagged: false, reason: "" })).toBeNull();
  });
  it("gives the two scores behind an overfit badge", () => {
    expect(overfitWhy(cls("tree", 0.6, { trainF1: 0.95 }))).toMatch(/F1 0\.950 on training rows against 0\.600/);
  });
});

describe("one-line stages", () => {
  const s = { fileName: "titanic.csv", rows: 900, target: "Survived", task: "classification" as const };
  it("describes the file, target and sample", () => {
    expect(surfaceLine(s)).toBe("titanic.csv · 900 rows · predicting Survived (classification)");
    expect(surfaceLine({ ...s, rows: 120000, sample: { rows: 50000, seed: 42 } })).toBe(
      "titanic.csv · 120,000 rows · sample of 50,000 rows (seed 42) · predicting Survived (classification)",
    );
  });
  it("keeps every High and Warning finding, High first", () => {
    const f = (severity: string, title: string) => ({ severity, title }) as Finding;
    expect(findingLines([f("info", "a"), f("warning", "b"), f("high", "c"), f("warning", "d")]).map((l) => l.title)).toEqual(["c", "b", "d"]);
    expect(findingLines([f("info", "a")])).toEqual([]);
  });
  it("warns only when there is something to lose", () => {
    expect(changeWarning({ checks: false, models: false })).toBeNull();
    expect(changeWarning({ checks: true, models: false })).toMatch(/clears your checks\.$/);
    expect(changeWarning({ checks: true, models: true })).toMatch(/checks and trained models/);
  });
  it("offers the next stage once this one is done", () => {
    const none: DepthProgress = { data: false, target: false, checks: false, models: false };
    expect(nextStage("surface", none)).toBeNull();
    expect(nextStage("surface", { ...none, data: true, target: true })).toEqual({ id: "checks", label: "Next: check the data" });
    const checked = { data: true, target: true, checks: true, models: false };
    expect(nextStage("checks", checked)?.id).toBe("models");
    expect(nextStage("models", checked)).toBeNull();
    expect(nextStage("explore", { ...checked, models: true })?.id).toBe("export");
    expect(nextStage("export", { ...checked, models: true })).toBeNull();
  });
});

describe("Explore tabs", () => {
  const before = { trained: false, training: false };
  const after = { trained: true, training: false };
  it("open the model tabs only after training", () => {
    expect(tabBlocked("data", before)).toBeNull();
    expect(tabBlocked("model", before)).toBe("Train models first");
    expect(tabBlocked("mistakes", { trained: false, training: true })).toMatch(/Wait/);
    expect(tabBlocked("mistakes", after)).toBeNull();
    expect(shownTab("model", before)).toBe("data");
    expect(shownTab("model", after)).toBe("model");
  });
  it("move with the arrow keys, skipping closed tabs", () => {
    expect(tabForKey("ArrowRight", "mistakes", after)).toBe("data");
    expect(tabForKey("ArrowLeft", "data", after)).toBe("mistakes");
    expect(tabForKey("End", "data", after)).toBe("mistakes");
    expect(tabForKey("ArrowRight", "data", before)).toBe("data");
    expect(tabForKey("Enter", "data", after)).toBeNull();
  });
  it("are named for the task", () => {
    expect(tabLabel("model", "classification")).toBe("Model's boundaries");
    expect(tabLabel("model", "regression")).toBe("Model's predictions");
  });
});

describe("Show all metrics", () => {
  it("is remembered in the session, and works without storage", () => {
    const m = new Map<string, string>();
    const store = { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) };
    expect(readFlag("x", store)).toBe(false);
    writeFlag("x", true, store);
    expect(readFlag("x", store)).toBe(true);
    writeFlag("x", false, store);
    expect(readFlag("x", store)).toBe(false);
    const blocked = { getItem: () => { throw new Error("blocked"); }, setItem: () => { throw new Error("blocked"); } };
    expect(() => writeFlag("x", true, blocked)).not.toThrow();
    expect(readFlag("x", blocked)).toBe(false);
  });
});

describe("the sources", () => {
  const files = ["ui", "scenes"].flatMap((d) => readdirSync(new URL(`../src/${d}/`, import.meta.url)).filter((f) => f.endsWith(".tsx")).map((f) => `${d}/${f}`));
  const text = Object.fromEntries(files.map((f) => [f, readFileSync(new URL(`../src/${f}`, import.meta.url), "utf8")]));

  it("explain nothing by hover alone", () => {
    // Left on purpose: each only repeats what is on screen or in the accessible name.
    const left = { "scenes/DataCloud.tsx": 1, "ui/DepthGauge.tsx": 1, "ui/ErrorPanel.tsx": 1 };
    const found = Object.fromEntries(files.map((f) => [f, (text[f].match(/\stitle=/g) ?? []).length] as const).filter(([, n]) => n > 0));
    expect(found).toEqual(left);
  });

  it("contain every tour target", () => {
    const all = Object.values(text).join("\n");
    for (const step of TOUR_STEPS) for (const sel of step.panel.split(", ")) expect(all, sel).toMatch(new RegExp(`className=[^\\n]*\\b${sel.slice(1)}\\b`));
    expect(TOUR_STEPS.filter((s) => s.tab).map((s) => s.tab)).toEqual(["data", "model", "mistakes"]);
  });
});

describe("greenhouse check codes", () => {
  it("are labelled in the fixture; the checks and terrain codes follow from it", () => {
    const f = JSON.parse(readFileSync(new URL("./fixtures/regression-baseline.json", import.meta.url), "utf8"));
    expect(preflightCheckCode({ ...f.greenhouse.preflight, ms: 0 })).toBe(f._checkCodes.preflight);
    expect(terrainCheckCode(f.greenhouse.terrain)).toBe(f._checkCodes.terrain);
  });
});
