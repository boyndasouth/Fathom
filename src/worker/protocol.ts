// Worker message protocol. Names and shapes come from SPEC.md section 4; do not rename.
// `ready` carries `sklearnVersion` (M1); `progress` may carry `partial` (M3). Both are in SPEC.md.

export type JobId = string;

// Requests (main -> worker)
export type Req =
  | { type: "init" }
  | { type: "loadCsv"; id: JobId; csvText: string; targetColumn: string; seed: number }
  | { type: "preflight"; id: JobId }
  | { type: "search"; id: JobId; models: ModelFamily[]; cvFolds: number; budgetSeconds: number }
  | { type: "project"; id: JobId; method: "pca" | "umap"; dims: 3 }
  | { type: "boundary"; id: JobId; modelId: string; gridSize: number }
  | { type: "predictRow"; id: JobId; modelId: string; row: Record<string, unknown> }
  | { type: "exportOnnx"; id: JobId; modelId: string };

// Events (worker -> main)
export type Evt =
  | { type: "ready"; pyodideVersion: string; sklearnVersion: string }
  /** `partial`: during `search`, one finished ModelResult. */
  | { type: "progress"; id: JobId; stage: string; pct: number; partial?: unknown }
  | { type: "result"; id: JobId; payload: unknown }
  | { type: "error"; id: JobId; message: string };

export type ModelFamily =
  | "logreg" | "tree" | "forest" | "gboost" | "knn" | "svm" | "mlp_tfjs";

// ---- Payloads (M2). Python returns plain dicts with these same keys.

export type Severity = "high" | "warning" | "info";
export type CheckName = "leakage" | "duplicates" | "id_column" | "imbalance" | "overlap";

export interface Finding {
  check: CheckName;
  severity: Severity;
  columns: string[];
  title: string;
  explanation: string;
  fix: string;
  evidence: Record<string, number | string>;
}

export interface ColumnPlan {
  column: string;
  kind: "numeric" | "categorical" | "date" | "text";
  action: "impute_scale" | "impute_onehot" | "date_parts" | "drop";
  reason: string;
}

export interface PreflightPayload {
  findings: Finding[];
  columns: ColumnPlan[];
  rows: number;
  ms: number;
}

/** `result` payload of `loadCsv`. */
export interface LoadCsvResult {
  rows: number;
  columns: number;
  /** Rows left out because the target column was empty. */
  droppedMissingTarget: number;
}

function isRecord(x: unknown): x is Record<string, unknown> {
  return typeof x === "object" && x !== null && !Array.isArray(x);
}

const SEVERITIES: readonly string[] = ["high", "warning", "info"];
const CHECKS: readonly string[] = ["leakage", "duplicates", "id_column", "imbalance", "overlap"];
const KINDS: readonly string[] = ["numeric", "categorical", "date", "text"];
const ACTIONS: readonly string[] = ["impute_scale", "impute_onehot", "date_parts", "drop"];

const isCount = (x: unknown): x is number => typeof x === "number" && Number.isInteger(x) && x >= 0;
const isStr = (x: unknown): x is string => typeof x === "string";

function isFinding(x: unknown): x is Finding {
  return (
    isRecord(x) &&
    CHECKS.includes(x.check as string) &&
    SEVERITIES.includes(x.severity as string) &&
    Array.isArray(x.columns) &&
    x.columns.every(isStr) &&
    isStr(x.title) &&
    isStr(x.explanation) &&
    isStr(x.fix) &&
    isRecord(x.evidence) &&
    Object.values(x.evidence).every((v) => isStr(v) || (typeof v === "number" && Number.isFinite(v)))
  );
}

function isColumnPlan(x: unknown): x is ColumnPlan {
  return (
    isRecord(x) &&
    isStr(x.column) &&
    KINDS.includes(x.kind as string) &&
    ACTIONS.includes(x.action as string) &&
    isStr(x.reason)
  );
}

export function isPreflightPayload(x: unknown): x is PreflightPayload {
  return (
    isRecord(x) &&
    Array.isArray(x.findings) &&
    x.findings.every(isFinding) &&
    Array.isArray(x.columns) &&
    x.columns.every(isColumnPlan) &&
    isCount(x.rows) &&
    typeof x.ms === "number" &&
    Number.isFinite(x.ms)
  );
}

export function isLoadCsvResult(x: unknown): x is LoadCsvResult {
  return isRecord(x) && isCount(x.rows) && isCount(x.columns) && isCount(x.droppedMissingTarget);
}

// ---- Payloads (M3): model search. Python (python/fathom/search.py) returns the same keys.

/** Families the search runs. `svm` and `mlp_tfjs` are in ModelFamily but not offered. */
export type SearchFamily = Extract<ModelFamily, "logreg" | "tree" | "gboost" | "forest" | "knn">;

export interface Scores {
  accuracy: number;
  f1: number;
  rocAuc: number | null;
}

export interface ModelResult {
  modelId: string;
  family: ModelFamily | "baseline";
  label: string;
  params: Record<string, string | number | boolean | null>;
  status: "done" | "skipped_budget" | "failed";
  note?: string;
  cv?: Scores;
  cvF1Std?: number;
  trainF1?: number;
  overfitGap?: number;
  holdout?: Scores;
  fitSeconds?: number;
}

export interface SearchPayload {
  results: ModelResult[];
  rankedBy: "f1_macro";
  cvFolds: number;
  searchRows: number;
  holdoutRows: number;
  seconds: number;
  tooGood: { flagged: boolean; reason: string; relatedFinding?: string };
}

const FAMILIES: readonly string[] = ["baseline", "logreg", "tree", "forest", "gboost", "knn", "svm", "mlp_tfjs"];
const STATUSES: readonly string[] = ["done", "skipped_budget", "failed"];
const isNum = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);
const isScore = (x: unknown): x is number => isNum(x) && x >= 0 && x <= 1;
const optional = (x: unknown, check: (v: unknown) => boolean) => x === undefined || check(x);

function isScores(x: unknown): x is Scores {
  return isRecord(x) && isScore(x.accuracy) && isScore(x.f1) && (x.rocAuc === null || isScore(x.rocAuc));
}

export function isModelResult(x: unknown): x is ModelResult {
  if (!isRecord(x)) return false;
  const paramsOk =
    isRecord(x.params) &&
    Object.values(x.params).every((v) => v === null || isStr(v) || typeof v === "boolean" || isNum(v));
  const base =
    isStr(x.modelId) &&
    FAMILIES.includes(x.family as string) &&
    isStr(x.label) &&
    paramsOk &&
    STATUSES.includes(x.status as string) &&
    optional(x.note, isStr) &&
    optional(x.cv, isScores) &&
    optional(x.holdout, isScores) &&
    optional(x.cvF1Std, isNum) &&
    optional(x.trainF1, isScore) &&
    optional(x.overfitGap, isNum) &&
    optional(x.fitSeconds, (v) => isNum(v) && v >= 0);
  // A finished model always has its scores; a skipped or failed one always says why.
  if (!base) return false;
  return x.status === "done" ? isScores(x.cv) && isScores(x.holdout) && isNum(x.overfitGap) : isStr(x.note);
}

export function isSearchPayload(x: unknown): x is SearchPayload {
  return (
    isRecord(x) &&
    Array.isArray(x.results) &&
    x.results.every(isModelResult) &&
    x.rankedBy === "f1_macro" &&
    isCount(x.cvFolds) &&
    x.cvFolds >= 2 &&
    isCount(x.searchRows) &&
    isCount(x.holdoutRows) &&
    isNum(x.seconds) &&
    isRecord(x.tooGood) &&
    typeof x.tooGood.flagged === "boolean" &&
    isStr(x.tooGood.reason) &&
    optional(x.tooGood.relatedFinding, isStr)
  );
}

// ---- Payloads (M4): projections for the 3D data cloud. Python: python/fathom/project.py.

export type ProjectMethod = Extract<Req, { type: "project" }>["method"];
export type RowSplit = "train" | "holdout";
export type CellValue = string | number | null;

export interface ProjectPayload {
  method: ProjectMethod;
  /** Display rows (at most 20,000). */
  n: number;
  totalRows: number;
  sampled: boolean;
  /** 3 for pca; the feature width for umap. */
  dims: number;
  /** pca: xyz × n; umap: the feature matrix (n × dims) for UMAP-js. Row-major. */
  values: Float32Array;
  /** pca only, length 3: share of the spread each axis keeps. */
  explainedVariance?: number[];
  labels: string[];
  classes: string[];
  split: RowSplit[];
  /** Data row in the CSV Python received, counted from 1 (header not counted). */
  rowIds: number[];
  /** Original values, column by column. */
  rows: Record<string, CellValue[]>;
  /** Short code for these coordinates and labels (M5: a boundary must carry the same one). */
  projectionCode: string;
}

const isCell = (v: unknown): v is CellValue => v === null || isStr(v) || isNum(v);

export function isProjectPayload(x: unknown): x is ProjectPayload {
  if (!isRecord(x)) return false;
  if (x.method !== "pca" && x.method !== "umap") return false;
  if (!isCount(x.n) || !isCount(x.totalRows) || x.n > x.totalRows || typeof x.sampled !== "boolean") return false;
  if (!isCount(x.dims) || x.dims < 1 || (x.method === "pca" && x.dims !== 3)) return false;
  const n = x.n;
  if (!(x.values instanceof Float32Array) || x.values.length !== n * x.dims) return false;
  if (x.method === "pca") {
    const ev = x.explainedVariance;
    if (!Array.isArray(ev) || ev.length !== 3 || !ev.every(isScore)) return false;
  } else if (x.explainedVariance !== undefined) return false;
  if (!Array.isArray(x.classes) || !x.classes.every(isStr)) return false;
  const classes = new Set(x.classes);
  if (!Array.isArray(x.labels) || x.labels.length !== n || !x.labels.every((l) => isStr(l) && classes.has(l))) return false;
  if (!Array.isArray(x.split) || x.split.length !== n || !x.split.every((s) => s === "train" || s === "holdout")) return false;
  if (!Array.isArray(x.rowIds) || x.rowIds.length !== n || !x.rowIds.every(isCount)) return false;
  if (!isRecord(x.rows) || !isStr(x.projectionCode)) return false;
  return Object.values(x.rows).every((col) => Array.isArray(col) && col.length === n && col.every(isCell));
}

// ---- Payloads (M5): decision boundaries in the PCA view. Python: python/fathom/boundary.py.

export interface BoundaryPayload {
  modelId: string;
  gridSize: number;
  /** projectionCode of the PCA cloud this was computed for. */
  projectionCode: string;
  /** PCA space. */
  bounds: { min: [number, number, number]; max: [number, number, number] };
  classes: string[];
  /** gridSize³, index into classes, x fastest. */
  cellClass: Uint8Array;
  /** gridSize³, 0–1. */
  cellConfidence: Float32Array;
  /** Per displayed point, same order as ProjectPayload. */
  pointPred: Uint8Array;
  /** 1 = correct. */
  pointCorrect: Uint8Array;
  /** 0–1. */
  agreement: number;
  ms: number;
}

const isTriple = (x: unknown): x is [number, number, number] => Array.isArray(x) && x.length === 3 && x.every(isNum);

/** Runtime check. `points`: the number of displayed points the payload must cover. */
export function isBoundaryPayload(x: unknown, points?: number): x is BoundaryPayload {
  if (!isRecord(x)) return false;
  if (!isStr(x.modelId) || !isStr(x.projectionCode) || !isCount(x.gridSize) || x.gridSize < 2) return false;
  if (!isRecord(x.bounds) || !isTriple(x.bounds.min) || !isTriple(x.bounds.max)) return false;
  const lo = x.bounds.min;
  const hi = x.bounds.max;
  if (!lo.every((v, i) => v < hi[i])) return false;
  if (!Array.isArray(x.classes) || x.classes.length < 1 || x.classes.length > 255 || !x.classes.every(isStr)) return false;
  const cells = x.gridSize ** 3;
  const k = x.classes.length;
  if (!(x.cellClass instanceof Uint8Array) || x.cellClass.length !== cells || !x.cellClass.every((c) => c < k)) return false;
  if (!(x.cellConfidence instanceof Float32Array) || x.cellConfidence.length !== cells) return false;
  if (!x.cellConfidence.every((c) => c >= 0 && c <= 1.000001)) return false;
  if (!(x.pointPred instanceof Uint8Array) || !x.pointPred.every((c) => c < k)) return false;
  if (!(x.pointCorrect instanceof Uint8Array) || x.pointCorrect.length !== x.pointPred.length) return false;
  if (!x.pointCorrect.every((c) => c === 0 || c === 1)) return false;
  if (points !== undefined && x.pointPred.length !== points) return false;
  return isScore(x.agreement) && isNum(x.ms) && x.ms >= 0;
}

/**
 * Turn a Pyodide PythonError message (a whole traceback) into one short readable line.
 * Our own FathomError messages are written for beginners and are shown as they are.
 */
export function shortPythonError(message: string, max = 300): string {
  const lines = message.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  let last = lines.at(-1) ?? "Unknown Python error.";
  const ours = /^(?:[\w.]+\.)?FathomError: (.*)$/.exec(last);
  if (ours) last = ours[1];
  else if (/^[\w.]*(Error|Exception)\b/.test(last)) last = `Python error: ${last}`;
  return last.length > max ? `${last.slice(0, max - 1)}…` : last;
}

/** Runtime check for messages arriving from the worker. */
export function isEvt(x: unknown): x is Evt {
  if (!isRecord(x)) return false;
  switch (x.type) {
    case "ready":
      return typeof x.pyodideVersion === "string" && typeof x.sklearnVersion === "string";
    case "progress":
      return (
        typeof x.id === "string" &&
        typeof x.stage === "string" &&
        typeof x.pct === "number" &&
        Number.isFinite(x.pct)
      );
    case "result":
      return typeof x.id === "string" && "payload" in x;
    case "error":
      return typeof x.id === "string" && typeof x.message === "string";
    default:
      return false;
  }
}
