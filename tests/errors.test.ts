import { describe, expect, it } from "vitest";
import { LOW_AGREEMENT_NOTE, lowAgreementNote } from "../src/data/boundary";
import { allNoEffect, barShares, confusionCellLabel, mistakeList, neighbourPoints, pctSure, pointFor, rowIndexMap, wrongCount } from "../src/data/errors";
import { isErrorSummary, isModelResult, isPredictRowPayload, type ErrorSummary, type PredictRowPayload } from "../src/worker/protocol";

const payload = (): PredictRowPayload => ({
  modelId: "forest",
  rowId: 12,
  predicted: "yes",
  actual: "no",
  proba: { no: 0.1, yes: 0.9 },
  neighbours: [
    { rowId: 3, distance: 0.5, actual: "yes", predicted: "yes", pca: [0.1, 0.2, 0.3], values: { age: 30, town: "A", fare: null } },
    { rowId: 7, distance: 0.8, actual: "no", predicted: "yes", pca: [1, 2, 3], values: { age: 31, town: "B", fare: 7.25 } },
  ],
  neighbourSummary: "1 of 2 similar training rows are labelled yes",
  contributions: [
    { column: "age", effect: 0.2, value: 30 },
    { column: "town", effect: -0.05, value: "A" },
  ],
  method: "typical_value_swap",
  methodLabel: "Change when this value is replaced by a typical one (approximate)",
  globalImportance: [{ column: "age", mean: 0.1, std: 0.01 }],
  rowPca: [0, 0, 0],
  rowValues: { age: 30, town: "A", fare: null },
  ms: 12.5,
});

describe("isPredictRowPayload", () => {
  it("accepts a full payload and one without optional fields", () => {
    expect(isPredictRowPayload(payload())).toBe(true);
    const { rowId: _r, actual: _a, proba: _p, globalImportance: _g, ...bare } = payload();
    expect(isPredictRowPayload({ ...bare, method: "linear_contribution" })).toBe(true);
  });

  it("rejects broken shapes", () => {
    const bad: [string, unknown][] = [
      ["method", "shap"],
      ["proba", { yes: 1.5 }],
      ["rowId", -1],
      ["rowPca", [0, 0]],
      ["neighbours", [{ ...payload().neighbours[0], pca: [0, 0] }]],
      ["neighbours", [{ ...payload().neighbours[0], distance: -1 }]],
      ["neighbours", [{ ...payload().neighbours[0], values: { a: {} } }]],
      ["contributions", [{ column: "a", effect: Number.NaN, value: 1 }]],
      ["globalImportance", [{ column: "a", mean: "x", std: 0 }]],
      ["methodLabel", undefined],
      ["ms", -1],
    ];
    for (const [k, v] of bad) expect(isPredictRowPayload({ ...payload(), [k]: v }), k).toBe(false);
    for (const x of [null, [], "x", 1]) expect(isPredictRowPayload(x)).toBe(false);
  });
});

const summary = (): ErrorSummary => ({
  modelId: "logreg",
  classes: ["no", "yes"],
  confusion: [
    [5, 2],
    [1, 6],
  ],
  mistakes: [
    { rowId: 9, actual: "no", predicted: "yes", confidence: 0.6 },
    { rowId: 4, actual: "yes", predicted: "no", confidence: 0.95 },
    { rowId: 2, actual: "no", predicted: "yes", confidence: 0.6 },
  ],
});

describe("ErrorSummary on ModelResult", () => {
  const done = {
    modelId: "logreg",
    family: "logreg",
    label: "Logistic regression",
    params: {},
    status: "done",
    cv: { accuracy: 0.8, f1: 0.8, rocAuc: 0.9 },
    holdout: { accuracy: 0.8, f1: 0.8, rocAuc: 0.9 },
    overfitGap: 0.01,
  };
  it("is optional, and checked when present", () => {
    expect(isModelResult(done)).toBe(true);
    expect(isModelResult({ ...done, errors: summary() })).toBe(true);
    expect(isModelResult({ ...done, errors: { ...summary(), modelId: "tree" } })).toBe(false);
    expect(isErrorSummary({ ...summary(), confusion: [[1, 2]] })).toBe(false);
    expect(isErrorSummary({ ...summary(), mistakes: [{ rowId: 1, actual: "a", predicted: "a", confidence: 0.5 }] })).toBe(false);
  });
});

describe("mistakeList", () => {
  const display = {
    rowIds: [2, 4, 5, 8, 11],
    split: ["holdout", "holdout", "train", "train", "train"] as const,
    labels: ["no", "yes", "no", "yes", "yes"],
  };
  const points = { pointCorrect: Uint8Array.from([0, 0, 1, 0, 0]), pointPred: Uint8Array.from([1, 0, 0, 0, 0]), classes: ["no", "yes"] };

  it("puts held-out rows first, most confident first, ties by row id; then training rows by row id", () => {
    const list = mistakeList(summary(), { ...display, split: [...display.split] }, points);
    expect(list.entries.map((m) => [m.rowId, m.seen])).toEqual([
      [4, false],
      [2, false],
      [9, false],
      [8, true],
      [11, true],
    ]);
    expect(list.entries.map((m) => m.index)).toEqual([1, 0, null, 3, 4]);
    expect(list.entries[3]).toMatchObject({ actual: "yes", predicted: "no", confidence: null });
    expect(list.holdoutTotal).toBe(3);
    expect(list.trainTotal).toBe(2);
  });

  it("lists no training rows without a boundary, and caps each group", () => {
    const list = mistakeList(summary(), { ...display, split: [...display.split] }, null, 2);
    expect(list.entries.map((m) => m.rowId)).toEqual([4, 2]);
    expect(list.trainTotal).toBeNull();
    expect(list.holdoutShown).toBe(2);
    expect(mistakeList(undefined, { ...display, split: [...display.split] }, null).entries).toEqual([]);
  });
});

describe("neighbour positions", () => {
  // 3 drawn points; row ids 10, 20, 30.
  const positions = Float32Array.from([0.1, 0.2, 0.3, -0.1, -0.2, -0.3, 0, 0, 0.5]);
  const where = rowIndexMap([10, 20, 30]);

  it("uses a drawn point's own position, and maps undrawn ones like the cloud", () => {
    const pts = neighbourPoints(
      [
        { rowId: 20, pca: [99, 99, 99] },
        { rowId: 77, pca: [3, 4, 5] },
      ],
      where,
      positions,
      3,
      [1, 2, 3],
      0.5,
    );
    expect(pts[0]).toEqual({ rowId: 20, index: 1, xyz: [positions[3], positions[4], positions[5]] });
    expect(pts[1]).toEqual({ rowId: 77, index: null, xyz: [1, 1, 1] });
  });

  it("treats a point past the drawn count (UMAP cap) or without an id as a ghost", () => {
    expect(pointFor(30, [1, 2, 3], where, positions, 2, [1, 2, 3], 1)).toEqual({ rowId: 30, index: null, xyz: [0, 0, 0] });
    expect(pointFor(undefined, [2, 2, 3], where, positions, 3, [1, 2, 3], 1).index).toBeNull();
  });
});

describe("small helpers", () => {
  it("bars, no-effect, labels", () => {
    expect(barShares([{ effect: 0.5 }, { effect: -0.25 }, { effect: 0 }])).toEqual([1, 0.5, 0]);
    expect(barShares([{ effect: 0 }])).toEqual([0]);
    expect(allNoEffect([{ effect: 0 }, { effect: 1e-9 }])).toBe(true);
    expect(allNoEffect([{ effect: 0.01 }])).toBe(false);
    expect(pctSure(0.934)).toBe("93% sure");
    expect(pctSure(0.9999)).toBe(">99% sure");
    expect(wrongCount(summary().confusion)).toBe(3);
    expect(confusionCellLabel("no", "yes", 2)).toBe("Actually no, predicted yes: 2 held-out rows");
    expect(confusionCellLabel("no", "no", 1)).toBe("Actually no, predicted no (correct): 1 held-out row");
  });

  it("adds the rough-guide sentence below 70% agreement only", () => {
    expect(lowAgreementNote(0.56)).toBe(LOW_AGREEMENT_NOTE);
    expect(lowAgreementNote(0.6999)).toBe(LOW_AGREEMENT_NOTE);
    expect(lowAgreementNote(0.7)).toBeNull();
    expect(lowAgreementNote(1)).toBeNull();
  });
});
