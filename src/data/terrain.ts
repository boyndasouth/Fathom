// Pure helpers for the hyperparameter terrain (M6b). No React, no three.js: unit-tested in tests/terrain.test.ts.
import type { AnyTerrainPayload, AnyTrialResult, TerrainAxis, TrialResult } from "../worker/protocol";
import { fnv1a } from "./checkCode";

/** Overfit gap (train F1 − CV F1) at which the surface is fully red. */
export const GAP_RED = 0.15;
/** Height of the surface's top in the 3D view (the grid spans −0.5…0.5 on x and z). */
export const TERRAIN_HEIGHT = 0.6;

/**
 * M10a: one trial's numbers whatever the task. Classification: CV F1 (height), its spread, train F1.
 * Regression: CV R², its spread, train R². `label` names the score ("F1" or "R²").
 */
export function trialNums(t: AnyTrialResult): { score: number; std: number; train: number; label: "F1" | "R²" } {
  return t.task === "regression"
    ? { score: t.score, std: t.scoreStd, train: t.trainScore, label: "R²" }
    : { score: t.cvF1, std: t.cvF1Std, train: t.trainF1, label: "F1" };
}

/** The score a terrain's height shows: "F1", or "R²" for regression (M10a). */
export const terrainScoreLabel = (p: { task?: string } | null | undefined): "F1" | "R²" => (p?.task === "regression" ? "R²" : "F1");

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
export function heightScale(scores: readonly number[], unit: "F1" | "R²" = "F1"): HeightScale {
  if (scores.length === 0) return { lo: 0, hi: 1, height: () => 0, label: null };
  const lo = Math.min(...scores);
  const hi = Math.max(...scores);
  const span = hi - lo;
  if (span < 1e-9) {
    return { lo, hi, height: () => TERRAIN_HEIGHT / 2, label: `Flat: every finished setting scores ${lo.toFixed(3)} ${unit}` };
  }
  const shown = f2(lo) === f2(hi) ? `${lo.toFixed(3)}–${hi.toFixed(3)}` : `${f2(lo)}–${f2(hi)}`;
  return { lo, hi, height: (s) => ((s - lo) / span) * TERRAIN_HEIGHT, label: `Height zoomed to ${shown} ${unit}` };
}

/** Overfit gap → colour (r, g, b in 0–1): cool blue-green at 0, red at GAP_RED or more. */
export function gapColor(gap: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, gap / GAP_RED));
  const cool: [number, number, number] = [0.34, 0.71, 0.91]; // #56B4E9
  const hot: [number, number, number] = [0.84, 0.15, 0.1];
  return [0, 1, 2].map((k) => cool[k] + (hot[k] - cool[k]) * t) as [number, number, number];
}

export const GAP_LEGEND = "Redder = scores much better on data it has seen";

/**
 * M11: what an axis's values mean. The SVM's gamma values multiply scikit-learn's default ("scale"), and
 * for regression its C values multiply the rule-of-thumb C worked out from the target, so they read
 * "gamma × default" and "C × rule of thumb". Every other axis is its setting's own value.
 */
export function axisName(axis: Pick<TerrainAxis, "name">, family?: string, task?: string): string {
  if (family !== "svm") return axis.name;
  if (axis.name === "gamma") return "gamma × default";
  if (axis.name === "C" && task === "regression") return "C × rule of thumb";
  return axis.name;
}

/** Axis title: its name and how the steps are placed. */
export function axisTitle(axis: TerrainAxis, family?: string, task?: string): string {
  const name = axisName(axis, family, task);
  return axis.log ? `${name} (log-spaced steps)` : `${name} (steps, not to scale)`;
}

/** "C = 3, gamma = 0.3 × default": a trial's settings in words (M11: SVM multipliers say so). */
export function settingsText(params: Record<string, number>, family?: string, task?: string): string {
  return Object.entries(params)
    .map(([k, v]) => {
      const name = axisName({ name: k }, family, task);
      return name === k ? `${k} = ${tickText(v)}` : `${k} = ${tickText(v)} ${name.slice(k.length + 1)}`;
    })
    .join(", ");
}

/** Compact tick text: 0.35, 12, 1. */
export function tickText(v: number): string {
  return Number.isInteger(v) ? String(v) : String(Number(v.toPrecision(3)));
}

/** The best trial so far: highest CV F1 (regression: CV R²), ties to the lower j, then lower i (as terrain.py). */
export function bestTrial<T extends AnyTrialResult>(trials: readonly T[]): T | null {
  let best: T | null = null;
  for (const t of trials) {
    const s = trialNums(t).score;
    const b = best ? trialNums(best).score : -Infinity;
    if (!best || s > b || (s === b && (t.j < best.j || (t.j === best.j && t.i < best.i)))) best = t;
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

/** Code for a terrain's trials (order, settings and scores; timings left out): same data and seed, same code.
 *  Classification trials give the same code as before M10. */
export function terrainCheckCode(p: Pick<AnyTerrainPayload, "family" | "skipped"> & { trials: readonly AnyTrialResult[] }): string {
  return fnv1a(
    JSON.stringify({
      f: p.family,
      s: p.skipped,
      t: p.trials.map((t) => {
        const n = trialNums(t);
        return [t.i, t.j, n.score, n.std, n.train];
      }),
    }),
  );
}
