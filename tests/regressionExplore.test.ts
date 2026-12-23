// M10b: regression in the 3D cloud, the prediction surface, the error explorer and export (pure parts).
import { existsSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  bandIds,
  bandLabels,
  bandOf,
  errorSentence,
  largestErrors,
  regAgreementNote,
  regCellGrid,
  REGION_LEVELS,
} from "../src/data/boundary";
import { CLIP_NOTE, colorBarGradient, colorScale, rangeMask, rangeNote, valueLabels, VIRIDIS, viridis, VIRIDIS_START } from "../src/data/cloud";
import { percentileText, regMistakeList, SCATTER_MAX, scatterPoints, scatterRange } from "../src/data/errors";
import { onnxStatusLine } from "../src/data/exportBundle";
import { compareRegParity, isOnnxInputsDoc, roundingReason } from "../src/data/onnxFeeds";
import {
  isAnyBoundaryPayload,
  isAnyPredictRowPayload,
  isAnyProjectPayload,
  isBoundaryPayload,
  isExportPayload,
  isPredictRowPayload,
  isProjectPayload,
  isRegBoundaryPayload,
  isRegErrorSummary,
  isRegPredictRowPayload,
  isRegProjectPayload,
  type RegBoundaryPayload,
  type RegErrorSummary,
  type RegPredictRowPayload,
  type RegProjectPayload,
} from "../src/worker/protocol";

// ---------------------------------------------------------------- fixtures

function project(n = 4): RegProjectPayload {
  return {
    task: "regression",
    method: "pca",
    n,
    totalRows: n,
    sampled: false,
    dims: 3,
    values: new Float32Array(n * 3).map((_, i) => i / 10),
    explainedVariance: [0.4, 0.2, 0.1],
    target: Float32Array.from({ length: n }, (_, i) => 100 + 10 * i),
    targetName: "price",
    targetStats: { min: 100, p2: 100.6, median: 115, p98: 129.4, max: 130 },
    split: Array.from({ length: n }, (_, i) => (i % 2 ? "holdout" : "train")),
    rowIds: Array.from({ length: n }, (_, i) => i + 1),
    rows: { a: Array.from({ length: n }, (_, i) => i) },
    projectionCode: "abcd1234",
  };
}

function surface(g = 2, points = 4): RegBoundaryPayload {
  return {
    task: "regression",
    modelId: "logreg",
    gridSize: g,
    projectionCode: "abcd1234",
    bounds: { min: [-1, -1, -1], max: [1, 1, 1] },
    bandEdges: [0, 10, 20, 30, 40, 50, 60],
    cellValue: Float32Array.from({ length: g ** 3 }, (_, i) => i * 7),
    pointPred: Float32Array.from({ length: points }, (_, i) => 105 + i),
    pointError: Float32Array.from({ length: points }, (_, i) => (i % 2 ? -1 : 1) * i),
    agreement: 0.47,
    meanAbsDiff: 23.95,
    ms: 12,
  };
}

function explanation(): RegPredictRowPayload {
  return {
    task: "regression",
    modelId: "logreg",
    rowId: 10,
    predicted: 152.3,
    actual: 210,
    percentile: 64.2,
    neighbours: [{ rowId: 3, distance: 0.5, actual: 150, predicted: 149.5, pca: [0, 0, 0], values: { a: 1 } }],
    neighbourSummary: "Similar rows have actual values 150.0 (median 150.0)",
    contributions: [{ column: "a", effect: 12.3, value: 1 }],
    method: "linear_contribution",
    methodLabel: "Linear contribution (exact for this model)",
    globalImportance: [{ column: "a", mean: 26.5, std: 3.9 }],
    importanceLabel: "Permutation importance on held-out rows (increase in RMSE)",
    intercept: 140,
    rowPca: [0.1, 0.2, 0.3],
    rowValues: { a: 1 },
    ms: 40,
  };
}

const errorsWith = (n: number, scatterN: number): RegErrorSummary => ({
  modelId: "m",
  mae: 1,
  rmse: 2,
  medianAbsError: 0.5,
  largest: Array.from({ length: n }, (_, i) => ({ rowId: 10_000 + i, actual: i, predicted: i + 50 - i, error: 50 - 2 * i })),
  scatter: {
    rowIds: Array.from({ length: scatterN }, (_, i) => i + 1),
    actual: Array.from({ length: scatterN }, (_, i) => i),
    predicted: Array.from({ length: scatterN }, (_, i) => i + 1),
  },
});

// ---------------------------------------------------------------- colour scale and range filter

describe("regression colour scale", () => {
  it("is viridis, starting past its darkest purple", () => {
    expect(viridis(0)).toBe(VIRIDIS[0]);
    expect(viridis(1)).toBe(VIRIDIS[10]);
    expect(viridis(0.5)).toBe(VIRIDIS[5]);
    expect(viridis(0.05)).toMatch(/^#[0-9a-f]{6}$/);
    expect(viridis(-3)).toBe(VIRIDIS[0]);
    expect(viridis(Number.NaN)).toBe(VIRIDIS[0]);
    expect(VIRIDIS_START).toBeGreaterThan(0);
  });

  it("clips at the 2nd and 98th percentiles", () => {
    const s = colorScale({ p2: 10, p98: 20 });
    expect(s.color(-1000)).toBe(s.color(10));
    expect(s.color(1e9)).toBe(s.color(20));
    expect(s.position(15)).toBe(0.5);
    expect(s.color(10)).toBe(viridis(VIRIDIS_START));
    expect(s.color(20)).toBe(viridis(1));
    expect(s.color(12)).not.toBe(s.color(18));
    // A flat target: every point gets the middle colour.
    const flat = colorScale({ p2: 5, p98: 5 });
    expect(flat.color(1)).toBe(flat.color(9));
    expect(CLIP_NOTE).toBe("Colours clipped at the 2nd–98th percentile");
    expect(colorBarGradient()).toMatch(/^linear-gradient\(to right, #/);
  });

  it("filters points to a value range and counts them", () => {
    const v = Float32Array.from([1, 5, 10, 15, 20]);
    expect(Array.from(rangeMask(v, 5, 15))).toEqual([0, 1, 1, 1, 0]);
    expect(Array.from(rangeMask(v, Number.NaN, 5))).toEqual([1, 1, 0, 0, 0]);
    expect(Array.from(rangeMask(v, 0, 100, 3))).toEqual([1, 1, 1]);
    expect(rangeNote(3, 5)).toBe("3 of 5 points shown");
    expect(rangeNote(5, 5)).toBe("5 points");
    expect(valueLabels(Float32Array.from([1.5, 2]))).toEqual(["1.5", "2"]);
  });
});

// ---------------------------------------------------------------- prediction surface

describe("prediction surface helpers", () => {
  const edges = [0, 10, 20, 30, 40, 50, 60];

  it("puts values in bands like Python's band_of", () => {
    expect([-5, 0, 9.99, 10, 25, 59, 60, 99].map((v) => bandOf(v, edges))).toEqual([0, 0, 0, 1, 2, 5, 5, 5]);
    expect(Array.from(bandIds(Float32Array.from([5, 35]), edges))).toEqual([0, 3]);
    expect(bandLabels(edges)).toHaveLength(6);
    expect(bandLabels(edges)[0]).toBe("0 to 10.00");
  });

  it("builds a band grid (Bands) and a value grid (Regions)", () => {
    const p = surface(2);
    const scale = colorScale({ p2: 0, p98: 60 });
    const bands = regCellGrid(p, "boundary", scale);
    expect(Array.from(bands.grid.cellClass)).toEqual([0, 0, 1, 2, 2, 3, 4, 4]);
    expect(bands.colors).toHaveLength(6);
    expect(bands.grid.classes).toHaveLength(6);
    expect(Array.from(bands.grid.cellConfidence).every((c) => c === 1)).toBe(true);
    const regions = regCellGrid(p, "regions", scale);
    expect(regions.colors).toHaveLength(REGION_LEVELS);
    expect(regions.grid.cellClass[0]).toBe(0);
    expect(Math.max(...regions.grid.cellClass)).toBeLessThan(REGION_LEVELS);
    expect(regions.colors[0]).toBe(scale.color(0));
    expect(regions.colors[REGION_LEVELS - 1]).toBe(scale.color(60));
  });

  it("glows the largest 10% of errors among visible points", () => {
    const err = Float32Array.from({ length: 20 }, (_, i) => (i % 2 ? -i : i));
    const all = new Uint8Array(20).fill(1);
    expect(Array.from(largestErrors(err, all))).toEqual([19, 18]);
    const someHidden = all.slice();
    someHidden[19] = 0;
    expect(Array.from(largestErrors(err, someHidden))).toEqual([18, 17]);
    expect(Array.from(largestErrors(err, new Uint8Array(20)))).toEqual([]);
    expect(largestErrors(Float32Array.from([3]), Uint8Array.from([1]))).toHaveLength(1);
  });

  it("says how far off a prediction is, and how faithful the picture is", () => {
    expect(errorSentence(152.3, 210)).toBe("Predicted 152.3, actual 210.0 (57.70 too low)");
    expect(errorSentence(12, 10)).toBe("Predicted 12.00, actual 10.00 (2.000 too high)");
    expect(errorSentence(5, 5)).toBe("Predicted 5.000, actual 5.000 (spot on)");
    expect(regAgreementNote(0.47, 23.95)).toBe("This picture puts 47% of points in the same band as the real model; on average its value is 23.95 off");
  });
});

// ---------------------------------------------------------------- error explorer

describe("regression error explorer helpers", () => {
  it("lists held-out largest errors, then drawn training rows by error", () => {
    const pca = project(4);
    const list = regMistakeList(errorsWith(3, 0), pca, { pointPred: surface().pointPred, pointError: Float32Array.from([1, -9, -5, 2]) });
    expect(list.holdoutShown).toBe(3);
    expect(list.entries.slice(0, 3).map((e) => Math.abs(e.error))).toEqual([50, 48, 46]);
    const train = list.entries.slice(3);
    expect(train.map((e) => e.rowId)).toEqual([3, 1]); // training rows (even indices), |−5| before |1|
    expect(train.every((e) => e.seen)).toBe(true);
    expect(list.trainTotal).toBe(2);
    expect(regMistakeList(undefined, pca, null).trainTotal).toBeNull();
  });

  it("downsamples the scatter to at most 2,000 points, spread over the actual values", () => {
    const pts = scatterPoints(errorsWith(200, 2000));
    expect(pts.actual.length).toBe(SCATTER_MAX);
    expect(new Set(pts.rowIds).size).toBe(pts.rowIds.length);
    expect(Math.min(...pts.actual)).toBe(0); // both ends of the range are kept
    expect(Math.max(...pts.actual)).toBe(1999);
    expect(pts.rowIds).toEqual([...pts.rowIds].sort((a, b) => a - b)); // ordered by row id
    const small = scatterPoints(errorsWith(5, 10));
    expect(small.actual.length).toBe(15); // the largest errors are added to Python's sample
    expect(scatterPoints(undefined).actual).toEqual([]);
    const [lo, hi] = scatterRange({ actual: [0, 10], predicted: [5, 20] });
    expect(lo).toBeLessThan(0);
    expect(hi).toBeGreaterThan(20);
    expect(scatterRange({ actual: [], predicted: [] })).toEqual([0, 1]);
  });

  it("says where a prediction falls among the training rows", () => {
    expect(percentileText(64.2)).toBe("Higher than 64% of training rows");
    expect(percentileText(100)).toBe("Higher than every training row");
    expect(percentileText(0)).toBe("Lower than every training row");
  });
});

// ---------------------------------------------------------------- runtime checks

describe("Reg* payload runtime checks", () => {
  it("projection", () => {
    const p = project();
    expect(isRegProjectPayload(p)).toBe(true);
    expect(isAnyProjectPayload(p)).toBe(true);
    expect(isProjectPayload(p)).toBe(false);
    expect(isRegProjectPayload({ ...p, target: new Float32Array(3) })).toBe(false);
    expect(isRegProjectPayload({ ...p, target: Float32Array.from([1, Number.NaN, 2, 3]) })).toBe(false);
    expect(isRegProjectPayload({ ...p, targetStats: { ...p.targetStats, p2: 200 } })).toBe(false);
    expect(isRegProjectPayload({ ...p, task: undefined })).toBe(false);
  });

  it("surface", () => {
    const s = surface();
    expect(isRegBoundaryPayload(s, 4)).toBe(true);
    expect(isAnyBoundaryPayload(s, 4)).toBe(true);
    expect(isBoundaryPayload(s)).toBe(false);
    expect(isRegBoundaryPayload(s, 5)).toBe(false);
    expect(isRegBoundaryPayload({ ...s, bandEdges: [0, 1, 2] })).toBe(false);
    expect(isRegBoundaryPayload({ ...s, bandEdges: [0, 10, 5, 30, 40, 50, 60] })).toBe(false);
    expect(isRegBoundaryPayload({ ...s, cellValue: new Float32Array(7) })).toBe(false);
    expect(isRegBoundaryPayload({ ...s, agreement: 1.5 })).toBe(false);
    expect(isRegBoundaryPayload({ ...s, meanAbsDiff: -1 })).toBe(false);
  });

  it("explanation", () => {
    const e = explanation();
    expect(isRegPredictRowPayload(e)).toBe(true);
    expect(isAnyPredictRowPayload(e)).toBe(true);
    expect(isPredictRowPayload(e)).toBe(false);
    expect(isRegPredictRowPayload({ ...e, predicted: "152" })).toBe(false);
    expect(isRegPredictRowPayload({ ...e, percentile: 101 })).toBe(false);
    expect(isRegPredictRowPayload({ ...e, neighbours: [{ ...e.neighbours[0], actual: "x" }] })).toBe(false);
    const { actual: _a, rowId: _r, intercept: _i, ...typed } = e;
    expect(isRegPredictRowPayload(typed)).toBe(true);
  });

  it("error summary with its scatter sample", () => {
    expect(isRegErrorSummary(errorsWith(3, 10))).toBe(true);
    const bad = errorsWith(3, 10);
    bad.scatter!.actual.pop();
    expect(isRegErrorSummary(bad)).toBe(false);
    expect(isRegErrorSummary(errorsWith(3, 2001))).toBe(false);
    const { scatter: _s, ...old } = errorsWith(3, 1);
    expect(isRegErrorSummary(old)).toBe(true); // M10a summaries had no scatter
  });

  it("export with regression ONNX parity", () => {
    const enc = (t: string) => new TextEncoder().encode(t);
    const base = ["model.pkl", "score.py", "requirements.txt", "metadata.json", "README.md"].map((name) => ({ name, bytes: enc("x") }));
    const onnx = { ok: true as const, sizeBytes: 3, parityRows: 89, maxAbsDiff: 2.8e-14, tolerance: 7.8e-3, opset: 17 };
    const files = [...base, { name: "model.onnx", bytes: enc("abc") }, { name: "onnx_inputs.json", bytes: enc("{}") }];
    expect(isExportPayload({ modelId: "logreg", files, onnx, ms: 5 })).toBe(true);
    expect(isExportPayload({ modelId: "logreg", files, onnx: { ...onnx, maxAbsDiff: 1 }, ms: 5 })).toBe(false);
    expect(isExportPayload({ modelId: "logreg", files, onnx: { ...onnx, tiedRowsSkipped: 0 }, ms: 5 })).toBe(false);
    expect(onnxStatusLine(onnx)).toBe("Includes ONNX (checked against Python on 89 rows: every prediction within 2.8e-14, limit 0.0078).");
    expect(onnxStatusLine({ ...onnx, maxAbsDiff: 0 })).toContain("every prediction within 0 (identical), limit 0.0078");
    const doc = { task: "regression", inputs: [{ name: "a", column: "a", kind: "number", type: "float64" }], outputs: { prediction: "variable" }, opset: 17 };
    expect(isOnnxInputsDoc(doc)).toBe(true);
    expect(isOnnxInputsDoc({ ...doc, task: undefined })).toBe(false);
  });

  it("compares ONNX predictions with Python's within the tolerance", () => {
    const exp = { values: [100, 200, 300], tolerance: 0.01, roundsBefore: "the trees" };
    expect(compareRegParity(exp, Float32Array.from([100.005, 199.995, 300]))).toMatchObject({ ok: true, parityRows: 3, tolerance: 0.01 });
    const bad = compareRegParity(exp, [100, 200.5, 300]);
    expect(bad.ok).toBe(false);
    expect(bad.reason).toBe(roundingReason(0.5, "the trees"));
    expect(compareRegParity(exp, [1]).ok).toBe(false);
    expect(compareRegParity(exp, [Number.NaN, 200, 300]).ok).toBe(false);
  });
});

describe("the M10a holding panel is gone", () => {
  it("has no component left", () => {
    expect(existsSync("src/ui/RegressionHolding.tsx")).toBe(false);
  });
});
