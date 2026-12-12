// M7a: the test-a-row form, generated from the column profile (DuckDB) and the preprocessing plan
// (Python). Pure: the DuckDB queries are built here and run by the panel.
import type { ColumnPlan, CellValue } from "../worker/protocol";
import { quoteIdent, type DatasetProfile } from "./profile";
import { toIsoDate } from "./onnxFeeds";

export type FieldKind = "number" | "boolean" | "category" | "date";

export interface FormField {
  column: string;
  kind: FieldKind;
  /** Observed range (numbers), shown as a hint. */
  min?: number;
  max?: number;
  /** Seen values, most common first (categories). */
  options?: string[];
  missingPct: number;
}

/** Most values offered in a category dropdown (Fathom one-hot encodes at most 50 categories). */
export const MAX_OPTIONS = 50;

/** One field per column the model uses (the target and left-out columns are skipped). */
export function formFields(plan: readonly ColumnPlan[], profile: DatasetProfile, target: string): FormField[] {
  const byName = new Map(profile.columns.map((c) => [c.name, c]));
  const out: FormField[] = [];
  for (const p of plan) {
    if (p.action === "drop" || p.column === target) continue;
    const prof = byName.get(p.column);
    const missingPct = prof?.missingPct ?? 0;
    if (p.kind === "numeric") {
      if (prof?.type === "boolean") {
        out.push({ column: p.column, kind: "boolean", missingPct });
        continue;
      }
      const field: FormField = { column: p.column, kind: "number", missingPct };
      if (typeof prof?.min === "number") field.min = prof.min;
      if (typeof prof?.max === "number") field.max = prof.max;
      out.push(field);
    } else if (p.kind === "date") {
      out.push({ column: p.column, kind: "date", missingPct });
    } else {
      out.push({ column: p.column, kind: "category", options: [], missingPct });
    }
  }
  return out;
}

/** Columns not in the form, for an honest "not used" line. */
export function unusedColumns(plan: readonly ColumnPlan[], target: string): string[] {
  return plan.filter((p) => p.action === "drop" && p.column !== target).map((p) => p.column);
}

/**
 * One query: the most common values of each category or date column (k = field index), for the
 * dropdowns and for typical values. Numbers get their median in `buildMediansSql`.
 */
export function buildTopValuesSql(table: string, fields: readonly FormField[], limit = MAX_OPTIONS): string | null {
  const parts = fields
    .map((f, i) => ({ f, i }))
    .filter(({ f }) => f.kind === "category" || f.kind === "date" || f.kind === "boolean")
    .map(({ f, i }) => {
      const col = quoteIdent(f.column);
      return `(SELECT ${i} AS k, ${col}::VARCHAR AS v, count(*)::DOUBLE AS n FROM ${quoteIdent(table)} WHERE ${col} IS NOT NULL GROUP BY 2 ORDER BY 3 DESC, 2 LIMIT ${limit})`;
    });
  return parts.length ? parts.join(" UNION ALL ") : null;
}

export function buildMediansSql(table: string, fields: readonly FormField[]): string | null {
  const parts = fields.flatMap((f, i) => (f.kind === "number" ? [`median(${quoteIdent(f.column)})::DOUBLE AS m${i}`] : []));
  return parts.length ? `SELECT ${parts.join(", ")} FROM ${quoteIdent(table)}` : null;
}

/** Form values are strings (what the inputs hold); "" means missing. */
export type FormValues = Record<string, string>;

const roundNice = (x: number) => (Number.isInteger(x) ? String(x) : String(Number(x.toPrecision(6))));

/**
 * Put the query results into the fields (dropdown options) and return typical values: the median for
 * numbers, the most common value otherwise. Pure.
 */
export function applyStats(
  fields: readonly FormField[],
  top: readonly Record<string, unknown>[],
  medians: Record<string, unknown> | null,
): { fields: FormField[]; typical: FormValues } {
  const values = new Map<number, string[]>();
  for (const r of top) {
    const k = Number(r.k);
    if (!values.has(k)) values.set(k, []);
    if (r.v !== null && r.v !== undefined) values.get(k)!.push(String(r.v));
  }
  const typical: FormValues = {};
  const out = fields.map((f, i): FormField => {
    const seen = values.get(i) ?? [];
    if (f.kind === "number") {
      const m = medians?.[`m${i}`];
      typical[f.column] = typeof m === "number" && Number.isFinite(m) ? roundNice(m) : "";
      return f;
    }
    if (f.kind === "boolean") {
      typical[f.column] = seen.length ? normalBool(seen[0]) : "";
      return f;
    }
    if (f.kind === "date") {
      typical[f.column] = toIsoDate(seen[0] ?? null);
      return f;
    }
    typical[f.column] = seen[0] ?? "";
    return { ...f, options: seen };
  });
  return { fields: out, typical };
}

function normalBool(v: string): string {
  const s = v.trim().toLowerCase();
  return s === "true" ? "true" : s === "false" ? "false" : "";
}

/** Form values from a row of original values (a row picked in the 3D cloud). Unknown columns stay typical. */
export function valuesFromRow(fields: readonly FormField[], row: Record<string, CellValue>, typical: FormValues): FormValues {
  const out: FormValues = { ...typical };
  for (const f of fields) {
    if (!(f.column in row)) continue;
    const v = row[f.column];
    if (v === null) out[f.column] = "";
    else if (f.kind === "date") out[f.column] = toIsoDate(v);
    else if (f.kind === "boolean") out[f.column] = normalBool(String(v));
    else out[f.column] = String(v);
  }
  return out;
}

export interface BuiltRow {
  row: Record<string, CellValue | boolean>;
  /** Plain-language problems, one per field that can't be read. */
  errors: string[];
}

/** The row to predict: numbers as numbers, yes/no as booleans, missing as null. */
export function rowFromForm(fields: readonly FormField[], values: FormValues): BuiltRow {
  const row: Record<string, CellValue | boolean> = {};
  const errors: string[] = [];
  for (const f of fields) {
    const raw = (values[f.column] ?? "").trim();
    if (raw === "") {
      row[f.column] = null;
      continue;
    }
    if (f.kind === "number") {
      const n = Number(raw);
      if (Number.isFinite(n)) row[f.column] = n;
      else {
        row[f.column] = null;
        errors.push(`"${f.column}" needs a number (got "${raw}").`);
      }
    } else if (f.kind === "boolean") {
      row[f.column] = raw === "true";
    } else if (f.kind === "date") {
      const iso = toIsoDate(raw);
      if (iso) row[f.column] = iso;
      else {
        row[f.column] = null;
        errors.push(`"${f.column}" needs a date like 2024-05-31 (got "${raw}").`);
      }
    } else {
      row[f.column] = raw;
    }
  }
  return { row, errors };
}

/** "Seen from 0.42 to 80" for a number field, or "". */
export function rangeHint(f: FormField): string {
  if (f.min === undefined || f.max === undefined) return "";
  return `seen from ${roundNice(f.min)} to ${roundNice(f.max)}`;
}
