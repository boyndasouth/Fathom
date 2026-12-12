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

export interface OnnxOutputs {
  label: string;
  probabilities: string;
  classes: string[];
}

/** onnx_inputs.json, as written by export.py `onnx_inputs_doc`. */
export interface OnnxInputsDoc {
  about?: string;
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
  return x.inputs.length > 0 && x.inputs.every(okInput) && isStr(o.label) && isStr(o.probabilities) && Array.isArray(o.classes) && o.classes.every(isStr);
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

export interface ParityResult {
  ok: boolean;
  parityRows: number;
  maxProbaDiff: number | null;
  reason?: string;
}

/** Same rules as export.py `parity_result`: the same class on every row, probabilities within 1e-4. */
export function compareParity(
  expected: { labels: readonly string[]; proba: readonly (readonly number[])[] },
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
  if (!Number.isFinite(diff)) diff = Infinity;
  const wrongRows = labels.flatMap((l, i) => (l !== expected.labels[i] ? [i] : []));
  if (wrongRows.length > 0) {
    // A row whose top two classes are equally likely (within the limit) is a tie either engine may break.
    const ties = wrongRows.filter((i) => {
      const p = [...expected.proba[i]].sort((a, b) => b - a);
      return p.length >= 2 && p[0] - p[1] <= PARITY_PROBA_TOL;
    }).length;
    let reason = `Its predicted class differed from Python's on ${wrongRows.length} of ${n} held-out rows`;
    if (ties > 0) {
      reason += ` (${wrongRows.length === 1 ? "on that row" : `on ${ties} of them`} two classes were exactly equally likely, so the two engines broke the tie differently)`;
    }
    return { ok: false, parityRows: n, maxProbaDiff: diff, reason: `${reason}.` };
  }
  if (!(diff <= PARITY_PROBA_TOL)) {
    return {
      ok: false,
      parityRows: n,
      maxProbaDiff: diff,
      reason:
        `Its probabilities differed from Python's by up to ${diff.toPrecision(2)} on ${n} held-out rows (the limit is ${PARITY_PROBA_TOL}). ` +
        "This happens when a value sits exactly on a split point and 32-bit rounding sends it the other way.",
    };
  }
  return { ok: true, parityRows: n, maxProbaDiff: diff };
}
