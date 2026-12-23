// M7a: build onnxruntime inputs ("feeds") for the exported model.onnx from rows of original values,
// and compare the ONNX file's answers with Python's. Pure: no onnxruntime import, so it runs in vitest.
// The rules match python/fathom/export.py (`feeds_from_records`, `date_parts_of`, `number_of`), which
// the desktop tests check against pandas.
import type { CellValue } from "../worker/protocol";

export type OnnxInputKind = "number" | "category" | "date_part";
export type DatePart = "year" | "month" | "weekday";

/** One entry of onnx_inputs.json `inputs`. Every input has shape [N, 1]. */
export interface OnnxInput {
  name: string;
  column: string;
  kind: OnnxInputKind;
  part?: DatePart;
  type: "float64" | "string";
  shape?: (string | number)[];
  missing?: string;
}

export interface ClassOutputs {
  label: string;
  probabilities: string;
  classes: string[];
}

/** M10b, regression: one output, a 32-bit predicted value per row. */
export interface RegOutputs {
  prediction: string;
  predictionType?: string;
}

export type OnnxOutputs = ClassOutputs | RegOutputs;

export const isRegOutputs = (o: OnnxOutputs): o is RegOutputs => "prediction" in o;

/** onnx_inputs.json, as written by export.py `onnx_inputs_doc`. Regression docs also carry `task`. */
export interface OnnxInputsDoc {
  about?: string;
  task?: "regression";
  inputs: OnnxInput[];
  outputs: OnnxOutputs;
  opset: number;
}

export type Feed = { type: "string"; data: string[] } | { type: "float64"; data: Float64Array };

const isRecord = (x: unknown): x is Record<string, unknown> => typeof x === "object" && x !== null && !Array.isArray(x);
const isStr = (x: unknown): x is string => typeof x === "string";

export function isOnnxInputsDoc(x: unknown): x is OnnxInputsDoc {
  if (!isRecord(x) || !Array.isArray(x.inputs) || !isRecord(x.outputs) || typeof x.opset !== "number") return false;
  const okInput = (i: unknown) =>
    isRecord(i) &&
    isStr(i.name) &&
    isStr(i.column) &&
    (i.kind === "number" || i.kind === "category" || (i.kind === "date_part" && (i.part === "year" || i.part === "month" || i.part === "weekday"))) &&
    (i.type === (i.kind === "category" ? "string" : "float64"));
  const o = x.outputs;
  if (!(x.inputs.length > 0 && x.inputs.every(okInput))) return false;
  if (x.task === "regression") return isStr(o.prediction);
  return x.task === undefined && isStr(o.label) && isStr(o.probabilities) && Array.isArray(o.classes) && o.classes.every(isStr);
}

const ISO = /^\s*(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})/;
const MDY = /^\s*(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})/;

const daysIn = (y: number, m: number) => new Date(Date.UTC(y, m, 0)).getUTCDate();

/** Year, month and weekday (Monday = 0) of "YYYY-MM-DD…" or "MM/DD/YYYY…" (day first when the first
 *  number can't be a month), or null for anything else. Matches pandas for these forms. */
export function parseDate(value: CellValue | undefined): { year: number; month: number; day: number; weekday: number } | null {
  if (typeof value !== "string") return null;
  let y: number, mo: number, d: number;
  const iso = ISO.exec(value);
  if (iso) {
    [y, mo, d] = [Number(iso[1]), Number(iso[2]), Number(iso[3])];
  } else {
    const m = MDY.exec(value);
    if (!m) return null;
    const a = Number(m[1]);
    const b = Number(m[2]);
    y = Number(m[3]);
    [mo, d] = a > 12 && b <= 12 ? [b, a] : [a, b];
  }
  if (mo < 1 || mo > 12 || d < 1 || d > daysIn(y, mo)) return null;
  const weekday = (new Date(Date.UTC(y, mo - 1, d)).getUTCDay() + 6) % 7;
  return { year: y, month: mo, day: d, weekday };
}

export function datePart(value: CellValue | undefined, part: DatePart): number {
  const p = parseDate(value);
  return p ? p[part] : NaN;
}

/** "YYYY-MM-DD" for a date value (for an <input type="date">), or "" when it can't be read. */
export function toIsoDate(value: CellValue | undefined): string {
  const p = parseDate(value);
  if (!p) return "";
  return `${String(p.year).padStart(4, "0")}-${String(p.month).padStart(2, "0")}-${String(p.day).padStart(2, "0")}`;
}

export function numberOf(value: CellValue | boolean | undefined): number {
  if (value === null || value === undefined) return NaN;
  if (typeof value === "boolean") return value ? 1 : 0;
  if (typeof value === "number") return value;
  const s = value.trim();
  if (s.toLowerCase() === "true") return 1;
  if (s.toLowerCase() === "false") return 0;
  return s === "" ? NaN : Number.isFinite(Number(s)) ? Number(s) : NaN;
}

/** One feed per ONNX input, each with one value per row. */
export function buildFeeds(inputs: readonly OnnxInput[], rows: readonly Record<string, CellValue | boolean | undefined>[]): Record<string, Feed> {
  const out: Record<string, Feed> = {};
  for (const inp of inputs) {
    const vals = rows.map((r) => r[inp.column]);
    if (inp.kind === "category") {
      out[inp.name] = { type: "string", data: vals.map((v) => (v === null || v === undefined || v === "" ? "" : String(v))) };
    } else if (inp.kind === "number") {
      out[inp.name] = { type: "float64", data: Float64Array.from(vals, (v) => numberOf(v)) };
    } else {
      const part = inp.part!;
      out[inp.name] = { type: "float64", data: Float64Array.from(vals, (v) => datePart(typeof v === "boolean" ? null : v, part)) };
    }
  }
  return out;
}

export const PARITY_PROBA_TOL = 1e-4;
/** A row is an exact tie when Python's top two probabilities are equal to within this (export.py TIE_TOL). */
export const TIE_TOL = 1e-9;

export interface ParityResult {
  ok: boolean;
  parityRows: number;
  maxProbaDiff: number | null;
  /** Rows left out of the class check because Python's top two classes were exactly tied. */
  tiedRowsSkipped?: number;
  reason?: string;
}

/** Indices of rows whose top two probabilities are equal (within TIE_TOL): a coin toss either engine may call. */
export function tiedRows(proba: readonly (readonly number[])[]): number[] {
  return proba.flatMap((row, i) => {
    if (row.length < 2) return [];
    const p = [...row].sort((a, b) => b - a);
    return p[0] - p[1] <= TIE_TOL ? [i] : [];
  });
}

/** Same words as export.py `rounding_reason`. */
export function roundingReason(diff: number, before: string): string {
  return `The ONNX format rounds numbers to 32-bit before ${before}, which changed this model's predictions by up to ${diff.toPrecision(2)}. The Python scorer is exact.`;
}

/**
 * Same rules as export.py `parity_result`: probabilities within 1e-4 on every row, and the same class on
 * every row except exact ties in Python (skipped and counted).
 */
export function compareParity(
  expected: { labels: readonly string[]; proba: readonly (readonly number[])[]; roundsBefore?: string },
  labels: readonly string[],
  proba: ArrayLike<number>,
): ParityResult {
  const n = expected.labels.length;
  const k = n > 0 ? expected.proba[0].length : 0;
  if (labels.length !== n || proba.length !== n * k) {
    return { ok: false, parityRows: n, maxProbaDiff: null, reason: "The ONNX file gave a different number of answers than Python." };
  }
  let diff = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < k; j++) diff = Math.max(diff, Math.abs(proba[i * k + j] - expected.proba[i][j]));
  if (Number.isNaN(diff)) diff = Infinity;
  const ties = new Set(tiedRows(expected.proba));
  const base = { parityRows: n, maxProbaDiff: diff, tiedRowsSkipped: ties.size };
  if (!(diff <= PARITY_PROBA_TOL)) {
    return { ...base, ok: false, reason: roundingReason(diff, expected.roundsBefore ?? "the model") };
  }
  const wrongRows = labels.filter((l, i) => l !== expected.labels[i] && !ties.has(i)).length;
  if (wrongRows > 0) {
    return { ...base, ok: false, reason: `Its predicted class differed from Python's on ${wrongRows} of ${n} held-out rows.` };
  }
  return { ...base, ok: true };
}

/** M10b: the regression parity result (no tie rule). */
export interface RegParityResult {
  ok: boolean;
  parityRows: number;
  maxAbsDiff: number | null;
  tolerance: number;
  reason?: string;
}

/**
 * Same rules as export.py `parity_result_regression`: every predicted value within `tolerance`
 * (1e-4 × the training target's standard deviation).
 */
export function compareRegParity(
  expected: { values: readonly number[]; tolerance: number; roundsBefore?: string },
  got: ArrayLike<number>,
): RegParityResult {
  const n = expected.values.length;
  const tol = expected.tolerance;
  if (got.length !== n) return { ok: false, parityRows: n, maxAbsDiff: null, tolerance: tol, reason: "The ONNX file gave a different number of answers than Python." };
  let diff = 0;
  for (let i = 0; i < n; i++) diff = Math.max(diff, Math.abs(got[i] - expected.values[i]));
  if (Number.isNaN(diff) || Array.from(got).some(Number.isNaN)) diff = Infinity;
  const base = { parityRows: n, maxAbsDiff: diff, tolerance: tol };
  if (!(diff <= tol)) return { ...base, ok: false, reason: roundingReason(diff, expected.roundsBefore ?? "the model") };
  return { ...base, ok: true };
}
