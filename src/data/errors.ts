// Pure helpers for the error explorer (M6a). No React, no three.js: unit-tested in tests/errors.test.ts.
import type { Contribution, ErrorSummary, Neighbour, RegErrorSummary, RowSplit } from "../worker/protocol";

/** Rows listed per group ("held-out" and "seen during training"). */
export const MISTAKES_SHOWN = 200;
/** Effects smaller than this count as "no change". */
export const NO_EFFECT = 1e-6;

export interface MistakeEntry {
  rowId: number;
  actual: string;
  predicted: string;
  /** Probability of the predicted class; null for training rows (taken from the boundary points). */
  confidence: number | null;
  /** true: a training row the model learned from ("seen during training"). */
  seen: boolean;
  /** Index among the drawn points, or null when the row isn't drawn. */
  index: number | null;
}

export interface MistakeList {
  /** Held-out mistakes first (most confident first), then training mistakes (by row id). */
  entries: MistakeEntry[];
  holdoutShown: number;
  /** Held-out mistakes in total (from the confusion matrix). */
  holdoutTotal: number;
  trainShown: number;
  /** Training mistakes among the drawn points; null without a boundary (no predictions for them). */
  trainTotal: number | null;
}

/** Row id → index among the drawn points. */
export function rowIndexMap(rowIds: readonly number[]): Map<number, number> {
  const m = new Map<number, number>();
  rowIds.forEach((id, i) => m.set(id, i));
  return m;
}

/** Wrong predictions in a confusion matrix ([actual][predicted]). */
export function wrongCount(confusion: readonly (readonly number[])[]): number {
  let n = 0;
  confusion.forEach((row, a) => row.forEach((v, p) => (n += a === p ? 0 : v)));
  return n;
}

/**
 * The mistakes list: held-out rows (from ModelResult.errors) sorted by confidence, highest first
 * (ties by row id), then the drawn training rows the model gets wrong (from the boundary's
 * pointCorrect), by row id. Each group is capped at `cap`.
 */
export function mistakeList(
  errors: ErrorSummary | undefined,
  display: { rowIds: readonly number[]; split: readonly RowSplit[]; labels: readonly string[] },
  points: { pointCorrect: ArrayLike<number>; pointPred: ArrayLike<number>; classes: readonly string[] } | null,
  cap = MISTAKES_SHOWN,
): MistakeList {
  const where = rowIndexMap(display.rowIds);
  const holdout: MistakeEntry[] = (errors?.mistakes ?? [])
    .map((m) => ({ ...m, seen: false, index: where.get(m.rowId) ?? null }))
    .sort((a, b) => b.confidence - a.confidence || a.rowId - b.rowId)
    .slice(0, cap);
  const train: MistakeEntry[] = [];
  let trainTotal: number | null = null;
  if (points) {
    trainTotal = 0;
    for (let i = 0; i < display.rowIds.length; i++) {
      if (display.split[i] !== "train" || points.pointCorrect[i] !== 0) continue;
      trainTotal++;
      train.push({
        rowId: display.rowIds[i],
        actual: display.labels[i],
        predicted: points.classes[points.pointPred[i]] ?? "?",
        confidence: null,
        seen: true,
        index: i,
      });
    }
    train.sort((a, b) => a.rowId - b.rowId);
  }
  const shownTrain = train.slice(0, cap);
  return {
    entries: [...holdout, ...shownTrain],
    holdoutShown: holdout.length,
    holdoutTotal: errors ? wrongCount(errors.confusion) : 0,
    trainShown: shownTrain.length,
    trainTotal,
  };
}

export interface LinkPoint {
  rowId: number;
  /** Index among the drawn points, or null: then it is drawn as a faint "ghost" point. */
  index: number | null;
  /** Position in the 3D view. */
  xyz: [number, number, number];
}

/**
 * Where each neighbour sits in the 3D PCA view: a drawn point's own position when it is drawn,
 * otherwise its PCA coordinates mapped like the cloud, (v − center) · scale.
 */
export function neighbourPoints(
  neighbours: readonly Pick<Neighbour, "rowId" | "pca">[],
  where: ReadonlyMap<number, number>,
  positions: Float32Array,
  count: number,
  center: readonly number[],
  scale: number,
): LinkPoint[] {
  return neighbours.map((n) => pointFor(n.rowId, n.pca, where, positions, count, center, scale));
}

export function pointFor(
  rowId: number | undefined,
  pca: readonly number[],
  where: ReadonlyMap<number, number>,
  positions: Float32Array,
  count: number,
  center: readonly number[],
  scale: number,
): LinkPoint {
  const i = rowId === undefined ? undefined : where.get(rowId);
  if (i !== undefined && i < count) {
    return { rowId: rowId!, index: i, xyz: [positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]] };
  }
  return { rowId: rowId ?? -1, index: null, xyz: [0, 1, 2].map((a) => (pca[a] - center[a]) * scale) as [number, number, number] };
}

/** Bar widths (0–1 of the largest effect) for a signed bar list. */
export function barShares(contributions: readonly Pick<Contribution, "effect">[]): number[] {
  const max = Math.max(0, ...contributions.map((c) => Math.abs(c.effect)));
  return contributions.map((c) => (max > 0 ? Math.abs(c.effect) / max : 0));
}

/** True when no column changes the prediction (every effect is about zero). */
export function allNoEffect(contributions: readonly Pick<Contribution, "effect">[]): boolean {
  return contributions.every((c) => Math.abs(c.effect) < NO_EFFECT);
}

/** "93% sure", "<1% sure", ">99% sure". */
export function pctSure(p: number): string {
  const pct = p * 100;
  const shown = pct > 99 && pct < 100 ? ">99" : pct > 0 && pct < 1 ? "<1" : Math.round(pct).toString();
  return `${shown}% sure`;
}

/** Plain label for one confusion-matrix cell. */
export function confusionCellLabel(actual: string, predicted: string, count: number): string {
  const rows = `${count.toLocaleString("en-US")} held-out row${count === 1 ? "" : "s"}`;
  return actual === predicted ? `Actually ${actual}, predicted ${predicted} (correct): ${rows}` : `Actually ${actual}, predicted ${predicted}: ${rows}`;
}

// ---------------------------------------------------------------- M10b: regression

export interface RegMistakeEntry {
  rowId: number;
  actual: number;
  predicted: number;
  /** predicted − actual. */
  error: number;
  /** true: a training row the model learned from ("seen during training"). */
  seen: boolean;
  index: number | null;
}

export interface RegMistakeList {
  /** Held-out rows with the largest errors first, then the drawn training rows with the largest errors. */
  entries: RegMistakeEntry[];
  holdoutShown: number;
  trainShown: number;
  /** Drawn training rows (each has some error); null without a surface (no predictions for them). */
  trainTotal: number | null;
}

/**
 * The regression "largest errors" list: held-out rows from ModelResult.errors.largest (largest |error|
 * first, ties by row id), then the drawn training rows by |error| from the surface's point errors.
 */
export function regMistakeList(
  errors: RegErrorSummary | undefined,
  display: { rowIds: readonly number[]; split: readonly RowSplit[]; target: ArrayLike<number> },
  points: { pointPred: ArrayLike<number>; pointError: ArrayLike<number> } | null,
  cap = MISTAKES_SHOWN,
): RegMistakeList {
  const where = rowIndexMap(display.rowIds);
  const holdout: RegMistakeEntry[] = (errors?.largest ?? [])
    .map((m) => ({ ...m, seen: false, index: where.get(m.rowId) ?? null }))
    .sort((a, b) => Math.abs(b.error) - Math.abs(a.error) || a.rowId - b.rowId)
    .slice(0, cap);
  const train: RegMistakeEntry[] = [];
  let trainTotal: number | null = null;
  if (points) {
    trainTotal = 0;
    for (let i = 0; i < display.rowIds.length; i++) {
      if (display.split[i] !== "train") continue;
      trainTotal++;
      train.push({ rowId: display.rowIds[i], actual: display.target[i], predicted: points.pointPred[i], error: points.pointError[i], seen: true, index: i });
    }
    train.sort((a, b) => Math.abs(b.error) - Math.abs(a.error) || a.rowId - b.rowId);
  }
  const shownTrain = train.slice(0, cap);
  return { entries: [...holdout, ...shownTrain], holdoutShown: holdout.length, trainShown: shownTrain.length, trainTotal };
}

/** At most this many points in the predicted-vs-actual chart. */
export const SCATTER_MAX = 2000;

export interface ScatterPoints {
  rowIds: number[];
  actual: number[];
  predicted: number[];
}

/**
 * Holdout points for the predicted-vs-actual chart: Python's spread sample plus the largest errors (so the
 * worst rows always show), one per row id, then thinned evenly by actual value to at most `max`.
 */
export function scatterPoints(errors: RegErrorSummary | undefined, max = SCATTER_MAX): ScatterPoints {
  const seen = new Map<number, [number, number]>();
  const sc = errors?.scatter;
  if (sc) sc.rowIds.forEach((id, i) => seen.set(id, [sc.actual[i], sc.predicted[i]]));
  for (const m of errors?.largest ?? []) if (!seen.has(m.rowId)) seen.set(m.rowId, [m.actual, m.predicted]);
  let rows = [...seen.entries()].sort((a, b) => a[1][0] - b[1][0] || a[0] - b[0]);
  if (rows.length > max) {
    const picked = new Set<number>();
    for (let k = 0; k < max; k++) picked.add(Math.round((k * (rows.length - 1)) / Math.max(1, max - 1)));
    rows = rows.filter((_, i) => picked.has(i));
  }
  rows.sort((a, b) => a[0] - b[0]);
  return { rowIds: rows.map((r) => r[0]), actual: rows.map((r) => r[1][0]), predicted: rows.map((r) => r[1][1]) };
}

/** One shared range for both axes (so the diagonal is "predicted = actual"), with 4% padding. */
export function scatterRange(p: Pick<ScatterPoints, "actual" | "predicted">): [number, number] {
  const all = [...p.actual, ...p.predicted].filter(Number.isFinite);
  if (all.length === 0) return [0, 1];
  let lo = Math.min(...all);
  let hi = Math.max(...all);
  if (hi === lo) {
    lo -= 0.5;
    hi += 0.5;
  }
  const pad = (hi - lo) * 0.04;
  return [lo - pad, hi + pad];
}

/** "Higher than 64% of training rows". */
export function percentileText(pct: number): string {
  const p = Math.round(pct);
  return p >= 100 ? "Higher than every training row" : p <= 0 ? "Lower than every training row" : `Higher than ${p}% of training rows`;
}
