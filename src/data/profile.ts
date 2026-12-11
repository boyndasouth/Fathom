// Column profiling: types, pure SQL builders, and the pure mapping from DuckDB rows
// to ColumnProfile. Nothing here imports DuckDB, so it runs in vitest under Node.

export type ColumnType = "number" | "text" | "boolean" | "date";

export interface ColumnProfile {
  name: string;
  type: ColumnType;
  missingPct: number;
  unique: number;
  min: string | number | null;
  max: string | number | null;
  samples: string[];
}

export interface DatasetProfile {
  rows: number;
  columns: ColumnProfile[];
  sampled: boolean;
  ms: number;
}

export type TaskType = "classification" | "regression";

/** One row of DuckDB's `DESCRIBE <table>`. */
export interface SchemaColumn {
  name: string;
  duckType: string;
}

/** A numeric column with this many distinct values or fewer is treated as categories. */
export const MAX_CLASSES = 20;
/** How many leading rows to scan for example values. */
export const SAMPLE_SCAN_ROWS = 200;
export const SAMPLES_PER_COLUMN = 3;

const NUMBER_TYPES = /^(TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT|UTINYINT|USMALLINT|UINTEGER|UBIGINT|UHUGEINT|FLOAT|REAL|DOUBLE|DECIMAL|NUMERIC|INT\d*)\b/i;
const DATE_TYPES = /^(DATE|TIME|TIMESTAMP|TIMESTAMPTZ|INTERVAL)\b/i;

export function duckTypeToColumnType(duckType: string): ColumnType {
  const t = duckType.trim().toUpperCase();
  if (t === "BOOLEAN" || t === "BOOL") return "boolean";
  if (NUMBER_TYPES.test(t)) return "number";
  if (DATE_TYPES.test(t)) return "date";
  return "text";
}

/** Quote an identifier for DuckDB SQL ("a""b" for a"b). */
export function quoteIdent(name: string): string {
  return `"${name.replaceAll('"', '""')}"`;
}

/**
 * One aggregate query, one pass over the table: total rows, then per column i:
 * m{i} missing count, u{i} exact distinct count, lo{i}/hi{i} min/max (numbers and dates only).
 */
export function buildStatsSql(table: string, schema: SchemaColumn[]): string {
  const parts = ["count(*)::DOUBLE AS n"];
  schema.forEach((c, i) => {
    const col = quoteIdent(c.name);
    parts.push(`(count(*) - count(${col}))::DOUBLE AS m${i}`);
    parts.push(`count(DISTINCT ${col})::DOUBLE AS u${i}`);
    const type = duckTypeToColumnType(c.duckType);
    if (type === "number") {
      parts.push(`min(${col})::DOUBLE AS lo${i}`, `max(${col})::DOUBLE AS hi${i}`);
    } else if (type === "date") {
      parts.push(`min(${col})::VARCHAR AS lo${i}`, `max(${col})::VARCHAR AS hi${i}`);
    }
  });
  return `SELECT ${parts.join(", ")} FROM ${quoteIdent(table)}`;
}

/** Leading rows, every column cast to text as c{i}, to pick example values from. */
export function buildSamplesSql(table: string, schema: SchemaColumn[], limit = SAMPLE_SCAN_ROWS): string {
  const cols = schema.map((c, i) => `${quoteIdent(c.name)}::VARCHAR AS c${i}`);
  return `SELECT ${cols.join(", ")} FROM ${quoteIdent(table)} LIMIT ${limit}`;
}

function toNum(x: unknown): number {
  if (typeof x === "number") return x;
  if (typeof x === "bigint") return Number(x);
  if (typeof x === "string" && x.trim() !== "") return Number(x);
  return 0;
}

function toMinMax(x: unknown, type: ColumnType): string | number | null {
  if (x === null || x === undefined) return null;
  if (type === "number") {
    const n = toNum(x);
    return Number.isFinite(n) ? n : null;
  }
  return String(x);
}

/** Map the stats row and sample rows (from the two queries above) to a profile. Pure. */
export function toColumnProfiles(
  schema: SchemaColumn[],
  stats: Record<string, unknown>,
  sampleRows: Record<string, unknown>[],
): { rows: number; columns: ColumnProfile[] } {
  const rows = toNum(stats.n);
  const columns = schema.map((c, i): ColumnProfile => {
    const type = duckTypeToColumnType(c.duckType);
    const missing = toNum(stats[`m${i}`]);
    const samples: string[] = [];
    for (const r of sampleRows) {
      const v = r[`c${i}`];
      if (v === null || v === undefined) continue;
      const s = String(v);
      if (s.trim() === "" || samples.includes(s)) continue;
      samples.push(s);
      if (samples.length >= SAMPLES_PER_COLUMN) break;
    }
    return {
      name: c.name,
      type,
      missingPct: rows > 0 ? (missing / rows) * 100 : 0,
      unique: toNum(stats[`u${i}`]),
      min: toMinMax(stats[`lo${i}`], type),
      max: toMinMax(stats[`hi${i}`], type),
      samples,
    };
  });
  return { rows, columns };
}

/** Every non-missing value is different: looks like a row ID, not something to predict. */
export function isIdLike(c: ColumnProfile, rows: number): boolean {
  return rows > 1 && c.unique === rows;
}

const PREFERRED_TARGETS = ["target", "label", "class", "y", "survived", "outcome"];

/**
 * Default target: a column with a conventional name, else the last column.
 * Never an ID-like or entirely empty column, unless nothing else is left.
 */
export function guessTarget(p: DatasetProfile): string {
  const usable = (c: ColumnProfile) => !isIdLike(c, p.rows) && c.missingPct < 100;
  for (const name of PREFERRED_TARGETS) {
    const hit = p.columns.find((c) => c.name.trim().toLowerCase() === name && usable(c));
    if (hit) return hit.name;
  }
  for (let i = p.columns.length - 1; i >= 0; i--) {
    if (usable(p.columns[i])) return p.columns[i].name;
  }
  return p.columns.at(-1)?.name ?? "";
}

export function detectTask(c: ColumnProfile): TaskType {
  if (c.type === "text" || c.type === "boolean") return "classification";
  if (c.type === "number" && c.unique <= MAX_CLASSES) return "classification";
  return "regression";
}
