import { describe, expect, it } from "vitest";
import {
  agreementNote,
  BOUNDARY_ALPHA,
  boundaryCells,
  cellAlphas,
  cellLayout,
  certainty,
  easeInOutCubic,
  REGIONS_ALPHA,
} from "../src/data/boundary";
import { rowForInstance } from "../src/data/cloud";
import { isBoundaryPayload, type BoundaryPayload } from "../src/worker/protocol";

const idx = (g: number, x: number, y: number, z: number) => x + g * (y + g * z);

describe("boundaryCells", () => {
  it("marks nothing when every cell has the same class", () => {
    expect(Array.from(boundaryCells(new Uint8Array(27), 3)).every((v) => v === 0)).toBe(true);
  });

  it("marks the cells on both sides of a plane, and only those", () => {
    const g = 4;
    const cls = new Uint8Array(g ** 3);
    for (let z = 0; z < g; z++) for (let y = 0; y < g; y++) for (let x = 0; x < g; x++) cls[idx(g, x, y, z)] = x >= 2 ? 1 : 0;
    const edge = boundaryCells(cls, g);
    for (let z = 0; z < g; z++) {
      for (let y = 0; y < g; y++) {
        for (let x = 0; x < g; x++) expect(edge[idx(g, x, y, z)]).toBe(x === 1 || x === 2 ? 1 : 0);
      }
    }
  });

  it("uses x as the fastest axis and only face neighbours", () => {
    const g = 3;
    const cls = new Uint8Array(27);
    cls[idx(g, 1, 1, 1)] = 2; // one odd cell in the middle
    const edge = boundaryCells(cls, g);
    const marked = Array.from(edge).flatMap((v, i) => (v ? [i] : []));
    // The centre plus its 6 face neighbours; no diagonal or corner cells.
    expect(marked.sort((a, b) => a - b)).toEqual(
      [idx(g, 1, 1, 0), idx(g, 1, 0, 1), idx(g, 0, 1, 1), idx(g, 1, 1, 1), idx(g, 2, 1, 1), idx(g, 1, 2, 1), idx(g, 1, 1, 2)].sort((a, b) => a - b),
    );
  });
});

describe("easeInOutCubic", () => {
  it("starts at 0, ends at 1, passes 0.5 in the middle, and clamps", () => {
    expect(easeInOutCubic(0)).toBe(0);
    expect(easeInOutCubic(1)).toBe(1);
    expect(easeInOutCubic(0.5)).toBeCloseTo(0.5);
    expect(easeInOutCubic(-1)).toBe(0);
    expect(easeInOutCubic(3)).toBe(1);
  });

  it("is monotonic and symmetric, slow at the ends", () => {
    let prev = -1;
    for (let t = 0; t <= 1.0001; t += 0.05) {
      const v = easeInOutCubic(t);
      expect(v).toBeGreaterThanOrEqual(prev);
      expect(v + easeInOutCubic(1 - t)).toBeCloseTo(1);
      prev = v;
    }
    expect(easeInOutCubic(0.1)).toBeLessThan(0.1);
    expect(easeInOutCubic(0.9)).toBeGreaterThan(0.9);
  });
});

describe("cell alphas and layout", () => {
  const g = 2;
  const p = {
    gridSize: g,
    classes: ["a", "b"],
    cellClass: Uint8Array.from([0, 0, 0, 0, 0, 0, 0, 1]),
    cellConfidence: Float32Array.from([0.5, 0.5, 0.5, 1, 1, 1, 1, 1]),
    bounds: { min: [0, 0, 0] as [number, number, number], max: [4, 2, 2] as [number, number, number] },
  };

  it("certainty rescales so a coin flip is 0 and certainty is 1", () => {
    expect(certainty(0.5, 2)).toBe(0);
    expect(certainty(1, 2)).toBe(1);
    expect(certainty(0.75, 2)).toBeCloseTo(0.5);
    expect(certainty(1 / 3, 3)).toBeCloseTo(0);
  });

  it("boundary mode draws only boundary cells, stronger where the model is surer", () => {
    const a = cellAlphas(p, "boundary");
    expect(a[0]).toBe(0); // all its neighbours share its class
    expect(a[3]).toBeCloseTo(BOUNDARY_ALPHA[1]); // next to the odd corner, confidence 1
    expect(a[7]).toBeCloseTo(BOUNDARY_ALPHA[1]);
    expect(a[6]).toBeGreaterThan(0);
  });

  it("regions mode draws every cell at a low alpha", () => {
    expect(Array.from(cellAlphas(p, "regions")).every((v) => Math.abs(v - REGIONS_ALPHA) < 1e-6)).toBe(true);
  });

  it("places cell centres in view space the way the cloud places points", () => {
    const { centers, size } = cellLayout(p, [2, 1, 1], 0.25);
    expect(size).toEqual([0.5, 0.25, 0.25]);
    expect(Array.from(centers.subarray(0, 3))).toEqual([-0.25, -0.125, -0.125]);
    expect(Array.from(centers.subarray(3, 6))).toEqual([0.25, -0.125, -0.125]); // x fastest
    expect(Array.from(centers.subarray(21, 24))).toEqual([0.25, 0.125, 0.125]);
  });

  it("agreement note rounds honestly", () => {
    expect(agreementNote(0.873)).toBe("This picture agrees with the real model on 87% of points");
    expect(agreementNote(0.996)).toBe("This picture agrees with the real model on >99% of points");
    expect(agreementNote(1)).toBe("This picture agrees with the real model on 100% of points");
  });
});

describe("rowForInstance (one mapping for tooltip and click)", () => {
  const rowIds = [3, 17, 24030, 1391, 8];

  it("maps an instance to the CSV row of the same display row", () => {
    expect(rowForInstance(2, rowIds, 5)).toBe(24030);
    expect(rowForInstance(3, rowIds, 5)).toBe(1391);
  });

  it("uses the same order in a sampled view that draws only a prefix (UMAP)", () => {
    expect(rowForInstance(1, rowIds, 3)).toBe(17);
    expect(rowForInstance(3, rowIds, 3)).toBeNull();
  });

  it("returns null for hidden points and bad indices", () => {
    const visible = Uint8Array.from([1, 1, 0, 1, 1]);
    expect(rowForInstance(2, rowIds, 5, visible)).toBeNull();
    expect(rowForInstance(3, rowIds, 5, visible)).toBe(1391);
    expect(rowForInstance(-1, rowIds, 5)).toBeNull();
    expect(rowForInstance(1.5, rowIds, 5)).toBeNull();
    expect(rowForInstance(9, rowIds, 10)).toBeNull();
  });
});

describe("isBoundaryPayload", () => {
  const make = (): BoundaryPayload => ({
    modelId: "tree",
    gridSize: 2,
    projectionCode: "0a1b2c3d",
    bounds: { min: [-1, -1, -1], max: [1, 1, 1] },
    classes: ["no", "yes"],
    cellClass: Uint8Array.from([0, 1, 0, 1, 0, 1, 0, 1]),
    cellConfidence: new Float32Array(8).fill(0.8),
    pointPred: Uint8Array.from([0, 1, 1]),
    pointCorrect: Uint8Array.from([1, 0, 1]),
    agreement: 0.87,
    ms: 120,
  });

  it("accepts a well-formed payload, with or without the point count", () => {
    expect(isBoundaryPayload(make())).toBe(true);
    expect(isBoundaryPayload(make(), 3)).toBe(true);
    expect(isBoundaryPayload(make(), 4)).toBe(false);
  });

  it("rejects wrong array types, sizes and values", () => {
    expect(isBoundaryPayload({ ...make(), cellClass: [0, 1, 0, 1, 0, 1, 0, 1] })).toBe(false);
    expect(isBoundaryPayload({ ...make(), cellClass: new Uint8Array(7) })).toBe(false);
    expect(isBoundaryPayload({ ...make(), cellClass: new Uint8Array(8).fill(2) })).toBe(false);
    expect(isBoundaryPayload({ ...make(), cellConfidence: new Float64Array(8) })).toBe(false);
    expect(isBoundaryPayload({ ...make(), cellConfidence: new Float32Array(8).fill(1.5) })).toBe(false);
    expect(isBoundaryPayload({ ...make(), pointCorrect: Uint8Array.from([1, 2, 0]) })).toBe(false);
    expect(isBoundaryPayload({ ...make(), pointCorrect: Uint8Array.from([1, 0]) })).toBe(false);
    expect(isBoundaryPayload({ ...make(), pointPred: Uint8Array.from([0, 5, 1]) })).toBe(false);
  });

  it("rejects bad metadata", () => {
    expect(isBoundaryPayload({ ...make(), agreement: 1.2 })).toBe(false);
    expect(isBoundaryPayload({ ...make(), gridSize: 1 })).toBe(false);
    expect(isBoundaryPayload({ ...make(), bounds: { min: [1, 0, 0], max: [1, 1, 1] } })).toBe(false);
    expect(isBoundaryPayload({ ...make(), classes: [] })).toBe(false);
    const { projectionCode: _drop, ...noCode } = make();
    void _drop;
    expect(isBoundaryPayload(noCode)).toBe(false);
    expect(isBoundaryPayload(null)).toBe(false);
  });
});
