// Worker message protocol. Names and shapes come from SPEC.md section 4; do not rename.
// M1 change: `ready` also carries `sklearnVersion` (SPEC.md needs the same update).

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
  | { type: "progress"; id: JobId; stage: string; pct: number }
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
