// Pure helpers for the hyperparameter terrain (M6b). No React, no three.js: unit-tested in tests/terrain.test.ts.
import type { TerrainAxis, TerrainPayload, TrialResult } from "../worker/protocol";
import { fnv1a } from "./checkCode";

/** Overfit gap (train F1 − CV F1) at which the surface is fully red. */
export const GAP_RED = 0.15;
/** Height of the surface's top in the 3D view (the grid spans −0.5…0.5 on x and z). */
export const TERRAIN_HEIGHT = 0.6;

/** Grid index → position in the 3D view: evenly spaced steps from −0.5 to 0.5. */
export function gridPos(index: number, n: number): number {
  return n <= 1 ? 0 : -0.5 + index / (n - 1);
}

/** Cell key of trial (i, j) on an nx-wide grid. */
export const cellKey = (i: number, j: number, nx: number) => i + nx * j;

/**
 * The quads to draw: (i, j) is the quad between grid points i…i+1 and j…j+1, drawn only when all four
 * corners have finished. Missing trials are never interpolated.
 */
export function finishedQuads(trials: readonly Pick<TrialResult, "i" | "j">[], nx: number, ny: number): [number, number][] {
  const done = new Set(trials.map((t) => cellKey(t.i, t.j, nx)));
  const out: [number, number][] = [];
  for (let j = 0; j < ny - 1; j++) {
    for (let i = 0; i < nx - 1; i++) {
      if (done.has(cellKey(i, j, nx)) && done.has(cellKey(i + 1, j, nx)) && done.has(cellKey(i, j + 1, nx)) && done.has(cellKey(i + 1, j + 1, nx))) {
        out.push([i, j]);
      }
    }
  }
  return out;
}

export interface HeightScale {
  lo: number;
  hi: number;
  /** Score → height in [0, TERRAIN_HEIGHT]. A single value (or no spread) sits halfway up. */
  height(score: number): number;
  /** "Height zoomed to 0.78–0.84 F1", or null before any trial. */
  label: string | null;
}

const f2 = (v: number) => v.toFixed(2);

/** Heights rescaled to the observed score range, so small differences are visible. The label says so. */
export function heightScale(scores: readonly number[]): HeightScale {
  if (scores.length === 0) return { lo: 0, hi: 1, height: () => 0, label: null };
  const lo = Math.min(...scores);
  const hi = Math.max(...scores);
  const span = hi - lo;
  if (span < 1e-9) {
    return { lo, hi, height: () => TERRAIN_HEIGHT / 2, label: `Flat: every finished setting scores ${lo.toFixed(3)} F1` };
  }
  const shown = f2(lo) === f2(hi) ? `${lo.toFixed(3)}–${hi.toFixed(3)}` : `${f2(lo)}–${f2(hi)}`;
  return { lo, hi, height: (s) => ((s - lo) / span) * TERRAIN_HEIGHT, label: `Height zoomed to ${shown} F1` };
}

/** Overfit gap → colour (r, g, b in 0–1): cool blue-green at 0, red at GAP_RED or more. */
export function gapColor(gap: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, gap / GAP_RED));
  const cool: [number, number, number] = [0.34, 0.71, 0.91]; // #56B4E9
  const hot: [number, number, number] = [0.84, 0.15, 0.1];
  return [0, 1, 2].map((k) => cool[k] + (hot[k] - cool[k]) * t) as [number, number, number];
}

export const GAP_LEGEND = "Redder = scores much better on data it has seen";

/** Axis title: its name and how the steps are placed. */
export function axisTitle(axis: TerrainAxis): string {
  return axis.log ? `${axis.name} (log-spaced steps)` : `${axis.name} (steps, not to scale)`;
}

/** Compact tick text: 0.35, 12, 1. */
export function tickText(v: number): string {
  return Number.isInteger(v) ? String(v) : String(Number(v.toPrecision(3)));
}

/** The best trial so far: highest CV F1, ties to the lower j, then lower i (as terrain.py). */
export function bestTrial<T extends Pick<TrialResult, "i" | "j" | "cvF1">>(trials: readonly T[]): T | null {
  let best: T | null = null;
  for (const t of trials) {
    if (!best || t.cvF1 > best.cvF1 || (t.cvF1 === best.cvF1 && (t.j < best.j || (t.j === best.j && t.i < best.i)))) best = t;
  }
  return best;
}

export function skippedNote(skipped: number): string | null {
  if (skipped <= 0) return null;
  return `${skipped} setting${skipped === 1 ? "" : "s"} not tried (time budget)`;
}

export function optimisticNote(tried: number): string {
  return `Best of ${tried} setting${tried === 1 ? "" : "s"}: its CV score is a little optimistic. The held-out score is the fair one.`;
}

/** Code for a terrain's trials (order, settings and scores; timings left out): same data and seed, same code. */
export function terrainCheckCode(p: Pick<TerrainPayload, "family" | "trials" | "skipped">): string {
  return fnv1a(JSON.stringify({ f: p.family, s: p.skipped, t: p.trials.map((t) => [t.i, t.j, t.cvF1, t.cvF1Std, t.trainF1]) }));
}
