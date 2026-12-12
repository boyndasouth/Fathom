import { describe, expect, it } from "vitest";
import { isProjectPayload, type ProjectPayload } from "../src/worker/protocol";

function pca(): ProjectPayload {
  return {
    method: "pca",
    n: 3,
    totalRows: 10,
    sampled: true,
    dims: 3,
    values: new Float32Array(9),
    explainedVariance: [0.5, 0.3, 0.1],
    labels: ["yes", "no", "yes"],
    classes: ["no", "yes"],
    split: ["train", "holdout", "train"],
    rowIds: [1, 4, 9],
    rows: { age: [22, null, 30.5], town: ["a", "b", null], survived: ["yes", "no", "yes"] },
    projectionCode: "0a1b2c3d",
  };
}

function umap(): ProjectPayload {
  const p = pca();
  delete p.explainedVariance;
  return { ...p, method: "umap", dims: 5, values: new Float32Array(15) };
}

describe("isProjectPayload", () => {
  it("requires the projection code (M5)", () => {
    const { projectionCode: _drop, ...rest } = pca();
    void _drop;
    expect(isProjectPayload(rest)).toBe(false);
  });

  it("accepts well-formed PCA and UMAP payloads", () => {
    expect(isProjectPayload(pca())).toBe(true);
    expect(isProjectPayload(umap())).toBe(true);
  });

  it("requires a Float32Array of n × dims values", () => {
    expect(isProjectPayload({ ...pca(), values: Array.from({ length: 9 }, () => 0) })).toBe(false);
    expect(isProjectPayload({ ...pca(), values: new Float64Array(9) })).toBe(false);
    expect(isProjectPayload({ ...pca(), values: new Float32Array(8) })).toBe(false);
    expect(isProjectPayload({ ...umap(), values: new Float32Array(9) })).toBe(false);
  });

  it("requires 3 explained-variance shares for PCA and none for UMAP", () => {
    expect(isProjectPayload({ ...pca(), explainedVariance: undefined })).toBe(false);
    expect(isProjectPayload({ ...pca(), explainedVariance: [0.5, 0.3] })).toBe(false);
    expect(isProjectPayload({ ...pca(), explainedVariance: [0.5, 0.3, 1.2] })).toBe(false);
    expect(isProjectPayload({ ...umap(), explainedVariance: [0.5, 0.3, 0.1] })).toBe(false);
    expect(isProjectPayload({ ...pca(), dims: 4, values: new Float32Array(12) })).toBe(false);
  });

  it("requires every per-row array to have n entries", () => {
    expect(isProjectPayload({ ...pca(), labels: ["yes", "no"] })).toBe(false);
    expect(isProjectPayload({ ...pca(), split: ["train", "train"] })).toBe(false);
    expect(isProjectPayload({ ...pca(), rowIds: [1, 2] })).toBe(false);
    expect(isProjectPayload({ ...pca(), rows: { age: [1, 2] } })).toBe(false);
  });

  it("rejects bad values", () => {
    expect(isProjectPayload({ ...pca(), method: "tsne" })).toBe(false);
    expect(isProjectPayload({ ...pca(), labels: ["yes", "no", "maybe"] })).toBe(false); // not in classes
    expect(isProjectPayload({ ...pca(), split: ["train", "test", "train"] })).toBe(false);
    expect(isProjectPayload({ ...pca(), rowIds: [1, -4, 9] })).toBe(false);
    expect(isProjectPayload({ ...pca(), rows: { age: [1, { x: 1 }, 2] } })).toBe(false);
    expect(isProjectPayload({ ...pca(), rows: { age: [1, Number.NaN, 2] } })).toBe(false);
    expect(isProjectPayload({ ...pca(), n: 11 })).toBe(false); // more than totalRows
    expect(isProjectPayload(null)).toBe(false);
  });
});
