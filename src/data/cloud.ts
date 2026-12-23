// Pure helpers for the 3D data cloud (M4). No React, no three.js: unit-tested in tests/cloud.test.ts.

/**
 * At most this many points go to UMAP-js. Measured on the laptop (Node 24, same V8 engine as the
 * browser; 25 features): 10k points ≈ 17–18 s, 20k points ≈ 41–44 s, over the 30 s limit.
 */
export const UMAP_MAX_POINTS = 10_000;
/** UMAP settings. Fixed so the same data and seed give the same layout. */
export const UMAP_NEIGHBORS = 15;

/** UMAP-js's own default epoch count for n points, set explicitly so progress can be exact. */
export function umapEpochs(n: number): number {
  if (n <= 2500) return 500;
  if (n <= 5000) return 400;
  if (n <= 7500) return 300;
  return 200;
}

/** Seeded PRNG (mulberry32): same seed, same sequence, values in [0, 1). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function quantile(sorted: Float64Array, q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export interface UnitCube {
  /** xyz × n, centred on the origin; the bulk of the points fits in [-0.5, 0.5]³. */
  positions: Float32Array;
  center: [number, number, number];
  /** Multiply original coordinates (minus center) by this. The same on every axis. */
  scale: number;
}

/**
 * Fit 3D points into a unit cube so the camera works the same for every dataset.
 * One scale for all three axes, so shapes and relative spreads are kept (PCA axes stay honest).
 * `trim` ignores that share of extreme points at each end when sizing the cube (0 = exact
 * min/max); trimmed outliers then sit just outside the cube instead of shrinking everyone else.
 */
export function normalizeToUnitCube(values: Float32Array, n: number, trim = 0.005): UnitCube {
  if (values.length < n * 3) throw new Error("normalizeToUnitCube: expected 3 values per point");
  const center: [number, number, number] = [0, 0, 0];
  let range = 0;
  for (let axis = 0; axis < 3; axis++) {
    const col = new Float64Array(n);
    for (let i = 0; i < n; i++) col[i] = values[i * 3 + axis];
    col.sort();
    const lo = quantile(col, trim);
    const hi = quantile(col, 1 - trim);
    center[axis] = (lo + hi) / 2;
    range = Math.max(range, hi - lo);
  }
  const scale = range > 0 ? 1 / range : 1;
  const positions = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    for (let axis = 0; axis < 3; axis++) positions[i * 3 + axis] = (values[i * 3 + axis] - center[axis]) * scale;
  }
  return { positions, center, scale };
}

/**
 * Okabe–Ito colour-blind-safe palette, reordered for a dark background: its black is replaced by
 * a light grey, used last (8th class, or "Other").
 */
export const OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#BBBBBB"] as const;
export const MAX_GROUPS = 8;
export const OTHER = "Other";

export interface ClassGroup {
  /** Class name, or "Other" for the grouped small classes. */
  name: string;
  count: number;
  color: string;
  /** The classes in this group (one, except for "Other"). */
  members: string[];
}

export interface Grouping {
  groups: ClassGroup[];
  /** Group index of every point. */
  groupOf: Uint8Array;
}

/**
 * Colour groups for the legend: every class when there are at most 8, otherwise the 7 largest
 * plus "Other". Largest first, ties by name, so the same data always gets the same colours.
 */
export function groupClasses(labels: readonly string[], maxGroups = MAX_GROUPS): Grouping {
  const counts = new Map<string, number>();
  for (const l of labels) counts.set(l, (counts.get(l) ?? 0) + 1);
  const ordered = [...counts.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  const keep = ordered.length > maxGroups ? ordered.slice(0, maxGroups - 1) : ordered;
  const groups: ClassGroup[] = keep.map(([name, count], i) => ({ name, count, color: OKABE_ITO[i], members: [name] }));
  const rest = ordered.slice(keep.length);
  if (rest.length > 0) {
    groups.push({
      name: OTHER,
      count: rest.reduce((s, [, c]) => s + c, 0),
      color: OKABE_ITO[OKABE_ITO.length - 1],
      members: rest.map(([name]) => name),
    });
  }
  const index = new Map<string, number>();
  groups.forEach((g, gi) => g.members.forEach((m) => index.set(m, gi)));
  const groupOf = new Uint8Array(labels.length);
  labels.forEach((l, i) => (groupOf[i] = index.get(l) ?? 0));
  return { groups, groupOf };
}

/** "PC1 (34% of spread)". */
export function pcAxisLabel(axis: number, share: number): string {
  const pct = share * 100;
  const shown = pct > 0 && pct < 1 ? "<1" : Math.round(pct).toString();
  return `PC${axis + 1} (${shown}% of spread)`;
}

const fmtInt = (n: number) => n.toLocaleString("en-US");

/** "Showing 20,000 of 50,000 rows (random sample, seed 42)", or null when every row is shown. */
export function samplingNote(shown: number, total: number, seed: number): string | null {
  return shown < total ? `Showing ${fmtInt(shown)} of ${fmtInt(total)} rows (random sample, seed ${seed})` : null;
}

/** "UMAP shows 10,000 of 20,000 points", or null when UMAP gets every point. */
export function umapCapNote(umapPoints: number, shown: number): string | null {
  return umapPoints < shown ? `UMAP shows ${fmtInt(umapPoints)} of ${fmtInt(shown)} points` : null;
}

/**
 * The first `cap` rows of the UMAP feature matrix (rows are already a random sample, so a prefix
 * is a random subset), as plain arrays for UMAP-js.
 */
export function umapInput(values: Float32Array, n: number, dims: number, cap = UMAP_MAX_POINTS): number[][] {
  const m = Math.min(n, cap);
  const out: number[][] = new Array(m);
  for (let i = 0; i < m; i++) out[i] = Array.from(values.subarray(i * dims, (i + 1) * dims));
  return out;
}

/**
 * Index of the visible point nearest to (px, py) on screen, within `maxPx`, or -1.
 * `viewProj` is a column-major 4×4 matrix (three.js `elements`); width/height in CSS pixels.
 * Ties go to the point nearer the camera.
 */
export function pickNearest(
  positions: Float32Array,
  visible: (i: number) => boolean,
  viewProj: ArrayLike<number>,
  width: number,
  height: number,
  px: number,
  py: number,
  maxPx = 8,
): number {
  const m = viewProj;
  const n = positions.length / 3;
  let best = -1;
  let bestD = maxPx * maxPx;
  let bestZ = Infinity;
  for (let i = 0; i < n; i++) {
    if (!visible(i)) continue;
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (w <= 0) continue; // behind the camera
    const cx = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w;
    const cy = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w;
    const cz = (m[2] * x + m[6] * y + m[10] * z + m[14]) / w;
    const sx = ((cx + 1) / 2) * width;
    const sy = ((1 - cy) / 2) * height;
    const d = (sx - px) ** 2 + (sy - py) ** 2;
    if (d < bestD || (d === bestD && cz < bestZ)) {
      best = i;
      bestD = d;
      bestZ = cz;
    }
  }
  return best;
}

/** Calls `fn` at most once per `ms`; the last call in a burst still runs (trailing edge). */
export function throttle<A extends unknown[]>(fn: (...args: A) => void, ms: number, now = () => performance.now()) {
  let last = -Infinity;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let pending: A | null = null;
  const run = () => {
    timer = null;
    last = now();
    const args = pending!;
    pending = null;
    fn(...args);
  };
  const throttled = (...args: A) => {
    pending = args;
    const wait = ms - (now() - last);
    if (wait <= 0) {
      if (timer) clearTimeout(timer);
      run();
    } else if (!timer) timer = setTimeout(run, wait);
  };
  throttled.cancel = () => {
    if (timer) clearTimeout(timer);
    timer = null;
    pending = null;
  };
  return throttled;
}

/**
 * Short code for a cloud: the exact coordinates (float32 bytes) and labels. The same data and seed
 * must give the same code, so a user can see that two runs drew the same cloud.
 */
export function cloudCheckCode(coords: Float32Array, n: number, labels: readonly string[]): string {
  let h = 0x811c9dc5;
  const bytes = new Uint8Array(coords.buffer, coords.byteOffset, n * 3 * 4);
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193);
  }
  for (let i = 0; i < n; i++) {
    const l = labels[i];
    for (let j = 0; j < l.length; j++) {
      h ^= l.charCodeAt(j);
      h = Math.imul(h, 0x01000193);
    }
    h ^= 0x1f;
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, "0");
}

/**
 * The CSV row behind one drawn point. Instance i of the cloud is display row i in every view (the
 * UMAP view draws the first `count` of them), so this is the single place that maps an instance id
 * to a row id; the tooltip and the click both use it. Returns null for an index that isn't drawn
 * right now: outside this view, or hidden (legend or "Show only mistakes").
 */
export function rowForInstance(index: number, rowIds: readonly number[], count: number, visible?: ArrayLike<number>): number | null {
  if (!Number.isInteger(index) || index < 0 || index >= count || index >= rowIds.length) return null;
  if (visible && !visible[index]) return null;
  return rowIds[index];
}

// ---------------------------------------------------------------- M10b: regression colour scale

/**
 * Viridis (matplotlib's sequential, colour-blind-safe scale) at 0, 0.1, …, 1. The darkest purple is
 * hard to see on Fathom's dark background, so the scale used starts at VIRIDIS_START.
 */
export const VIRIDIS = ["#440154", "#482475", "#414487", "#355f8d", "#2a788e", "#21918c", "#22a884", "#44bf70", "#7ad151", "#bddf26", "#fde725"] as const;
export const VIRIDIS_START = 0.12;
export const CLIP_NOTE = "Colours clipped at the 2nd–98th percentile";

const hexToRgb = (h: string): [number, number, number] => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)) as [number, number, number];
const VIRIDIS_RGB = VIRIDIS.map(hexToRgb);

/** Viridis at t in [0, 1] (clamped), linearly blended between the 11 stops, as "#rrggbb". */
export function viridis(t: number): string {
  const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0)) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(x));
  const f = x - i;
  const a = VIRIDIS_RGB[i];
  const b = VIRIDIS_RGB[i + 1];
  return `#${[0, 1, 2].map((k) => Math.round(a[k] + (b[k] - a[k]) * f).toString(16).padStart(2, "0")).join("")}`;
}

export interface ColorScale {
  /** Values at or below `lo` get the first colour, at or above `hi` the last. */
  lo: number;
  hi: number;
  /** 0–1 position of a value on the scale, after clipping. */
  position(v: number): number;
  color(v: number): string;
}

/** The cloud's scale: viridis from VIRIDIS_START, clipped at the drawn values' 2nd and 98th percentiles. */
export function colorScale(stats: { p2: number; p98: number }): ColorScale {
  const lo = stats.p2;
  const hi = stats.p98;
  const position = (v: number) => (hi > lo ? Math.min(1, Math.max(0, (v - lo) / (hi - lo))) : 0.5);
  return { lo, hi, position, color: (v) => viridis(VIRIDIS_START + (1 - VIRIDIS_START) * position(v)) };
}

/** CSS linear-gradient stops for the colour bar (left = low values). */
export function colorBarGradient(steps = 10): string {
  const stops = Array.from({ length: steps + 1 }, (_, i) => viridis(VIRIDIS_START + ((1 - VIRIDIS_START) * i) / steps));
  return `linear-gradient(to right, ${stops.join(", ")})`;
}

/** 1 for every value inside [from, to] (inclusive; NaN bounds mean "no limit"), else 0. */
export function rangeMask(values: ArrayLike<number>, from: number, to: number, count = values.length): Uint8Array {
  const lo = Number.isFinite(from) ? from : -Infinity;
  const hi = Number.isFinite(to) ? to : Infinity;
  const out = new Uint8Array(count);
  for (let i = 0; i < count; i++) out[i] = values[i] >= lo && values[i] <= hi ? 1 : 0;
  return out;
}

/** "1,204 of 5,000 points shown", or "5,000 points" when the range filter hides none. */
export function rangeNote(shown: number, total: number): string {
  return shown < total ? `${shown.toLocaleString("en-US")} of ${total.toLocaleString("en-US")} points shown` : `${total.toLocaleString("en-US")} points`;
}

/** Target values as text for the cloud check code (float32 values, so `String` is exact and stable). */
export function valueLabels(target: Float32Array, n = target.length): string[] {
  const out = new Array<string>(n);
  for (let i = 0; i < n; i++) out[i] = String(target[i]);
  return out;
}
