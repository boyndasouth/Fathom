// Pure helpers for decision boundaries in the PCA view (M5). No React, no three.js:
// unit-tested in tests/boundary.test.ts.
import type { BoundaryPayload, RegBoundaryPayload } from "../worker/protocol";
import type { ColorScale } from "./cloud";
import { fmtAmount } from "./leaderboard";

/** Default grid: 20³ = 8,000 cells. */
export const GRID_DEFAULT = 20;
/** Finest grid: 32³ = 32,768 cells, offered in "Boundary" mode only (it draws few of them). */
export const GRID_FINE = 32;
/** Model switches blend colours and transparency over this long. */
export const TRANSITION_MS = 400;

/**
 * Alpha range of "Boundary" cells (scaled by confidence) and the flat alpha of "Regions" cells.
 * Boundary cells are where the model is least sure, so the floor stays high enough to see them.
 */
export const BOUNDARY_ALPHA: readonly [number, number] = [0.3, 0.65];
export const REGIONS_ALPHA = 0.07;
/** Drawn cube size as a share of a cell, per mode. */
export const CELL_FILL = { boundary: 0.55, regions: 0.92 } as const;

export type BoundaryMode = "boundary" | "regions";

/** Smooth start and stop: 0 → 0, 1 → 1, symmetric; t is clamped to [0, 1]. */
export function easeInOutCubic(t: number): number {
  const x = Math.min(1, Math.max(0, t));
  return x < 0.5 ? 4 * x * x * x : 1 - (-2 * x + 2) ** 3 / 2;
}

/**
 * Cells on a boundary: 1 where at least one of the 6 face neighbours (inside the grid) has a
 * different class. Index = x + g·(y + g·z), x fastest (as BoundaryPayload.cellClass).
 */
export function boundaryCells(cellClass: Uint8Array, g: number): Uint8Array {
  const out = new Uint8Array(cellClass.length);
  const at = (x: number, y: number, z: number) => cellClass[x + g * (y + g * z)];
  for (let z = 0; z < g; z++) {
    for (let y = 0; y < g; y++) {
      for (let x = 0; x < g; x++) {
        const c = at(x, y, z);
        if (
          (x > 0 && at(x - 1, y, z) !== c) ||
          (x < g - 1 && at(x + 1, y, z) !== c) ||
          (y > 0 && at(x, y - 1, z) !== c) ||
          (y < g - 1 && at(x, y + 1, z) !== c) ||
          (z > 0 && at(x, y, z - 1) !== c) ||
          (z < g - 1 && at(x, y, z + 1) !== c)
        ) {
          out[x + g * (y + g * z)] = 1;
        }
      }
    }
  }
  return out;
}

/**
 * How sure the model is, rescaled so a coin flip between all classes is 0 and certainty is 1
 * (the top probability is never below 1/k).
 */
export function certainty(confidence: number, classes: number): number {
  const floor = classes > 1 ? 1 / classes : 0;
  return floor >= 1 ? 1 : Math.min(1, Math.max(0, (confidence - floor) / (1 - floor)));
}

/** Per-cell alpha for a mode: 0 = not drawn. */
export function cellAlphas(p: Pick<BoundaryPayload, "cellClass" | "cellConfidence" | "gridSize" | "classes">, mode: BoundaryMode): Float32Array {
  const n = p.cellClass.length;
  const out = new Float32Array(n);
  if (mode === "regions") return out.fill(REGIONS_ALPHA);
  const edge = boundaryCells(p.cellClass, p.gridSize);
  const [lo, hi] = BOUNDARY_ALPHA;
  for (let i = 0; i < n; i++) {
    if (edge[i]) out[i] = lo + (hi - lo) * certainty(p.cellConfidence[i], p.classes.length);
  }
  return out;
}

/** Where the grid sits in the 3D view: the view maps PCA coordinates v to (v − center) · scale. */
export interface CellLayout {
  /** xyz × g³ cell centres in view space. */
  centers: Float32Array;
  /** Cell size on each axis, in view space. */
  size: [number, number, number];
}

export function cellLayout(p: Pick<BoundaryPayload, "bounds" | "gridSize">, center: readonly number[], scale: number): CellLayout {
  const g = p.gridSize;
  const { min, max } = p.bounds;
  const size: [number, number, number] = [0, 1, 2].map((a) => ((max[a] - min[a]) / g) * scale) as [number, number, number];
  const centers = new Float32Array(g * g * g * 3);
  let i = 0;
  for (let z = 0; z < g; z++) {
    for (let y = 0; y < g; y++) {
      for (let x = 0; x < g; x++) {
        const cell = [x, y, z];
        for (let a = 0; a < 3; a++) centers[i * 3 + a] = (min[a] + (cell[a] + 0.5) * ((max[a] - min[a]) / g) - center[a]) * scale;
        i++;
      }
    }
  }
  return { centers, size };
}

/** Colour of each boundary class: the colour its class has in the cloud's legend (grey if unknown). */
export function classColors(classes: readonly string[], colorOfClass: (name: string) => string | undefined, fallback = "#BBBBBB"): string[] {
  return classes.map((c) => colorOfClass(c) ?? fallback);
}

/** "This picture agrees with the real model on 87% of points". */
export function agreementNote(agreement: number): string {
  const pct = agreement * 100;
  const shown = pct > 99 && pct < 100 ? ">99" : pct > 0 && pct < 1 ? "<1" : Math.round(pct).toString();
  return `This picture agrees with the real model on ${shown}% of points`;
}

export const APPROX_NOTE = "Approximate: the model is tested on a 3D squeeze of your data";
export const UMAP_NOTE = "Boundaries need the PCA view; UMAP can't be reversed";

/** Below this agreement the 3D picture is only a rough guide, and the UI says so. */
export const LOW_AGREEMENT = 0.7;
export const LOW_AGREEMENT_NOTE = "The 3D picture is a rough guide for this data; trust the leaderboard and the error explorer for details.";

/** The extra sentence shown under the agreement figure, or null when agreement is high enough. */
export function lowAgreementNote(agreement: number): string | null {
  return agreement < LOW_AGREEMENT ? LOW_AGREEMENT_NOTE : null;
}

// ---------------------------------------------------------------- M10b: regression prediction surface

/** What BoundaryCells draws: one class id per cell, a 0–1 confidence, the class names and the box. */
export type CellGrid = Pick<BoundaryPayload, "cellClass" | "cellConfidence" | "gridSize" | "classes" | "bounds">;

/** Bands the surface is cut into (python/fathom/regression.py BANDS). */
export const BANDS = 6;
/** "Regions" mode colours every cell by its value, in this many steps of the colour scale. */
export const REGION_LEVELS = 32;
/** Share of displayed points whose errors glow: the largest 10% by absolute error. */
export const LARGEST_ERROR_SHARE = 0.1;

/** Band of a value: how many inner edges (edges[1] … edges[5]) it is at or above (regression.py band_of). */
export function bandOf(v: number, edges: readonly number[]): number {
  let b = 0;
  for (let i = 1; i < edges.length - 1; i++) if (v >= edges[i]) b = i;
  return b;
}

export function bandIds(values: ArrayLike<number>, edges: readonly number[]): Uint8Array {
  return Uint8Array.from({ length: values.length }, (_, i) => bandOf(values[i], edges));
}

/** "31.0 to 71.0" for each band, in target units. */
export function bandLabels(edges: readonly number[]): string[] {
  return edges.slice(0, -1).map((lo, i) => `${fmtAmount(lo)} to ${fmtAmount(edges[i + 1])}`);
}

/**
 * The regression surface as a grid BoundaryCells can draw, plus one colour per id.
 * "boundary" (shown as "Bands"): band ids, so only cells where the band changes are drawn, each in the
 * colour of its band's middle value. "regions": every cell, coloured by its own value (REGION_LEVELS steps).
 */
export function regCellGrid(p: RegBoundaryPayload, mode: BoundaryMode, scale: ColorScale): { grid: CellGrid; colors: string[] } {
  const n = p.cellValue.length;
  const cellConfidence = new Float32Array(n).fill(1);
  if (mode === "boundary") {
    const colors = p.bandEdges.slice(0, -1).map((lo, i) => scale.color((lo + p.bandEdges[i + 1]) / 2));
    return { grid: { cellClass: bandIds(p.cellValue, p.bandEdges), cellConfidence, gridSize: p.gridSize, classes: bandLabels(p.bandEdges), bounds: p.bounds }, colors };
  }
  const L = REGION_LEVELS;
  const cellClass = Uint8Array.from({ length: n }, (_, i) => Math.round(scale.position(p.cellValue[i]) * (L - 1)));
  const colors = Array.from({ length: L }, (_, k) => scale.color(scale.lo + ((scale.hi - scale.lo) * k) / (L - 1)));
  return { grid: { cellClass, cellConfidence, gridSize: p.gridSize, classes: colors.map((_, k) => `level ${k + 1}`), bounds: p.bounds }, colors };
}

/**
 * Drawn points whose errors glow: the largest `share` of absolute errors among the visible points
 * (at least one when any is visible), largest first, ties by index.
 */
export function largestErrors(pointError: ArrayLike<number>, visible: ArrayLike<number>, share = LARGEST_ERROR_SHARE): Int32Array {
  const idx: number[] = [];
  for (let i = 0; i < pointError.length; i++) if (visible[i]) idx.push(i);
  if (idx.length === 0) return new Int32Array(0);
  const k = Math.max(1, Math.ceil(idx.length * share));
  idx.sort((a, b) => Math.abs(pointError[b]) - Math.abs(pointError[a]) || a - b);
  return Int32Array.from(idx.slice(0, k));
}

const pctText = (share: number) => {
  const pct = share * 100;
  return pct > 99 && pct < 100 ? ">99" : pct > 0 && pct < 1 ? "<1" : Math.round(pct).toString();
};

/** "This picture puts 47% of points in the same band as the real model; on average it is 24.0 off". */
export function regAgreementNote(agreement: number, meanAbsDiff: number): string {
  return `This picture puts ${pctText(agreement)}% of points in the same band as the real model; on average its value is ${fmtAmount(meanAbsDiff)} off`;
}

/** "Predicted 152.3, actual 210.0 (57.7 too low)". */
export function errorSentence(predicted: number, actual: number): string {
  const err = predicted - actual;
  const how = Math.abs(err) < 1e-9 ? "spot on" : `${fmtAmount(Math.abs(err))} too ${err > 0 ? "high" : "low"}`;
  return `Predicted ${fmtAmount(predicted)}, actual ${fmtAmount(actual)} (${how})`;
}
