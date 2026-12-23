// Worker message protocol. Names and shapes come from SPEC.md section 4; do not rename.
// `ready` carries `sklearnVersion` (M1); `progress` may carry `partial` (M3). Both are in SPEC.md.
// M6b: `search` may carry `terrain`; its partials have a `kind` ("terrainStart", "trial"), a ModelResult has none.
// M10a: `loadCsv` may carry `task`. Regression payloads carry `task: "regression"`; classification payloads
// have no `task` field (missing means "classification"), so they are exactly as before M10.
// M12: `matrices` and `registerExternal` (the neural network, trained in TF.js and scored by Python's copy).

export type JobId = string;

/** M10a. What the model predicts: a category (classification) or a number (regression). */
export type Task = "classification" | "regression";

// Requests (main -> worker)
export type Req =
  | { type: "init" }
  /** `task` (M10a): default "classification", so older calls behave the same. */
  | { type: "loadCsv"; id: JobId; csvText: string; targetColumn: string; seed: number; task?: Task }
  | { type: "preflight"; id: JobId }
  /** `terrain` (M6b): tune ONE family on a grid of two hyperparameters; `models` has exactly one entry. */
  | { type: "search"; id: JobId; models: ModelFamily[]; cvFolds: number; budgetSeconds: number; terrain?: { gridSize: number } }
  | { type: "project"; id: JobId; method: "pca" | "umap"; dims: 3 }
  | { type: "boundary"; id: JobId; modelId: string; gridSize: number }
  | { type: "predictRow"; id: JobId; modelId: string; row: Record<string, unknown> }
  | { type: "exportOnnx"; id: JobId; modelId: string }
  /** M12: the search's rows and folds, preprocessed, for the network (after `search`). Result: MatricesPayload. */
  | { type: "matrices"; id: JobId; cvFolds: number; maxRows: number }
  /**
   * M12: a network trained in TF.js goes into its scikit-learn copy, which Python scores and keeps like any
   * other final model. `foldPredictions`: per fold, probabilities (n×k, or n×1 for binary) or values on the
   * fold's validation rows. `finalPredictions` (added in M12's build, beyond SPEC §4): the final network's
   * output on the first `finalRows` search rows, so Python can check its copy (`shellMaxDiff`).
   * Result: RegisterExternalPayload.
   */
  | {
      type: "registerExternal";
      id: JobId;
      modelId: "mlp_tfjs";
      family: "mlp_tfjs";
      weights: { kernels: Float32Array[]; biases: Float32Array[]; shapes: [number, number][] };
      foldPredictions: Float32Array[];
      finalPredictions: Float32Array;
      finalRows: number;
      fitSeconds: number;
      params: Record<string, number | string>;
    };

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
/** "target_shape" (M10a, regression only) replaces "imbalance": one value, a long tail, far outliers. */
export type CheckName = "leakage" | "duplicates" | "id_column" | "imbalance" | "overlap" | "target_shape";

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
  /** M10a: the task Python used (echoes the request). */
  task?: Task;
}

function isRecord(x: unknown): x is Record<string, unknown> {
  return typeof x === "object" && x !== null && !Array.isArray(x);
}

const SEVERITIES: readonly string[] = ["high", "warning", "info"];
const CHECKS: readonly string[] = ["leakage", "duplicates", "id_column", "imbalance", "overlap", "target_shape"];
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

const isTask = (x: unknown): x is Task => x === "classification" || x === "regression";

export function isLoadCsvResult(x: unknown): x is LoadCsvResult {
  return isRecord(x) && isCount(x.rows) && isCount(x.columns) && isCount(x.droppedMissingTarget) && optional(x.task, isTask);
}

/** The task of a payload or result: a missing `task` means classification (payloads from before M10). */
export function taskOf(x: { task?: Task } | null | undefined): Task {
  return x?.task === "regression" ? "regression" : "classification";
}

// ---- Payloads (M3): model search. Python (python/fathom/search.py) returns the same keys.

/** Families the user can pick. `svm` (M11) and `mlp_tfjs` (M12) are opt-in. `mlp_tfjs` trains in TF.js, not in
 *  Python's `search`: the app runs it after the Python families (src/data/search.ts). */
export type SearchFamily = Extract<ModelFamily, "logreg" | "tree" | "gboost" | "forest" | "knn" | "svm" | "mlp_tfjs">;

export interface Scores {
  accuracy: number;
  f1: number;
  rocAuc: number | null;
}

/** A classification result (Python sends no `task` field for these). */
export interface ModelResult {
  task?: "classification";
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
  /** M6a: holdout confusion matrix and mistakes (every "done" model). */
  errors?: ErrorSummary;
  /** M11, support vector machines only: holdout rows where `predict` differs from the class with the
   *  highest probability (Platt scaling). SVM results also carry `params.maxRows` (the row cap). */
  probaMismatch?: number;
  /** M12, the neural network only: it was trained in TensorFlow.js (every number shown comes from its
   *  scikit-learn copy, except the CV scores, which come from TF.js's own fold networks). */
  engine?: "tfjs";
  /** M12: largest |TF.js − scikit-learn copy| on up to 500 search rows (probabilities, or target units). */
  shellMaxDiff?: number;
}

export interface SearchPayload {
  task?: "classification";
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

// ---- Payloads (M10a): regression results. Python: search.py / regression.py.

/** R² (1 is perfect, 0 is no better than guessing the average, can be negative), RMSE and MAE in target units. */
export interface RegScores {
  r2: number;
  rmse: number;
  mae: number;
}

/** ModelResult.errors for regression: the holdout's largest absolute errors (no confusion matrix). */
export interface RegErrorSummary {
  modelId: string;
  mae: number;
  rmse: number;
  medianAbsError: number;
  /** Holdout rows, at most 200, largest |error| first. `error` = predicted − actual. */
  largest: { rowId: number; actual: number; predicted: number; error: number }[];
  /** M10b: at most 2,000 holdout rows, evenly spread over the actual values, for the predicted-vs-actual chart. */
  scatter?: { rowIds: number[]; actual: number[]; predicted: number[] };
}

export interface RegModelResult {
  task: "regression";
  modelId: string;
  family: ModelFamily | "baseline";
  label: string;
  params: Record<string, string | number | boolean | null>;
  status: "done" | "skipped_budget" | "failed";
  note?: string;
  cv?: RegScores;
  cvRmseStd?: number;
  trainR2?: number;
  /** Train R² − CV R². */
  overfitGap?: number;
  holdout?: RegScores;
  fitSeconds?: number;
  errors?: RegErrorSummary;
  /** M12: see ModelResult.engine and shellMaxDiff. */
  engine?: "tfjs";
  shellMaxDiff?: number;
}

export interface RegSearchPayload {
  task: "regression";
  results: RegModelResult[];
  rankedBy: "rmse";
  cvFolds: number;
  searchRows: number;
  holdoutRows: number;
  seconds: number;
  tooGood: { flagged: boolean; reason: string; relatedFinding?: string };
}

export type AnyModelResult = ModelResult | RegModelResult;
export type AnySearchPayload = SearchPayload | RegSearchPayload;

function isRegScores(x: unknown): x is RegScores {
  return isRecord(x) && isNum(x.r2) && x.r2 <= 1 && isNum(x.rmse) && x.rmse >= 0 && isNum(x.mae) && x.mae >= 0;
}

export function isRegErrorSummary(x: unknown): x is RegErrorSummary {
  if (!isRecord(x) || !isStr(x.modelId)) return false;
  if (![x.mae, x.rmse, x.medianAbsError].every((v) => isNum(v) && v >= 0)) return false;
  return (
    Array.isArray(x.largest) &&
    x.largest.length <= 200 &&
    x.largest.every((e) => isRecord(e) && isCount(e.rowId) && isNum(e.actual) && isNum(e.predicted) && isNum(e.error)) &&
    optional(x.scatter, isScatter)
  );
}

function isScatter(x: unknown): boolean {
  if (!isRecord(x) || !Array.isArray(x.rowIds) || !Array.isArray(x.actual) || !Array.isArray(x.predicted)) return false;
  const n = x.rowIds.length;
  return n <= 2000 && x.actual.length === n && x.predicted.length === n && x.rowIds.every(isCount) && x.actual.every(isNum) && x.predicted.every(isNum);
}

function isRegModelResult(x: Record<string, unknown>): boolean {
  const paramsOk =
    isRecord(x.params) &&
    Object.values(x.params).every((v) => v === null || isStr(v) || typeof v === "boolean" || isNum(v));
  const base =
    x.task === "regression" &&
    isStr(x.modelId) &&
    FAMILIES.includes(x.family as string) &&
    isStr(x.label) &&
    paramsOk &&
    STATUSES.includes(x.status as string) &&
    optional(x.note, isStr) &&
    optional(x.cv, isRegScores) &&
    optional(x.holdout, isRegScores) &&
    optional(x.cvRmseStd, (v) => isNum(v) && v >= 0) &&
    optional(x.trainR2, (v) => isNum(v) && v <= 1) &&
    optional(x.overfitGap, isNum) &&
    optional(x.fitSeconds, (v) => isNum(v) && v >= 0) &&
    optional(x.errors, (v) => isRegErrorSummary(v) && v.modelId === x.modelId) &&
    optional(x.engine, (v) => v === "tfjs") &&
    optional(x.shellMaxDiff, (v) => isNum(v) && v >= 0);
  if (!base) return false;
  return x.status === "done" ? isRegScores(x.cv) && isRegScores(x.holdout) && isNum(x.overfitGap) : isStr(x.note);
}

/** A classification ModelResult (no `task`, or "classification") or a regression one (M10a). */
export function isModelResult(x: unknown): x is AnyModelResult {
  if (!isRecord(x)) return false;
  if (x.task === "regression") return isRegModelResult(x);
  if (x.task !== undefined && x.task !== "classification") return false;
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
    optional(x.fitSeconds, (v) => isNum(v) && v >= 0) &&
    optional(x.errors, (v) => isErrorSummary(v) && v.modelId === x.modelId) &&
    optional(x.probaMismatch, isCount) &&
    optional(x.engine, (v) => v === "tfjs") &&
    optional(x.shellMaxDiff, (v) => isNum(v) && v >= 0);
  // A finished model always has its scores; a skipped or failed one always says why.
  if (!base) return false;
  return x.status === "done" ? isScores(x.cv) && isScores(x.holdout) && isNum(x.overfitGap) : isStr(x.note);
}

/** Classification (rankedBy "f1_macro", no regression results) or regression (M10a: rankedBy "rmse", every result regression). */
export function isSearchPayload(x: unknown): x is AnySearchPayload {
  if (!isRecord(x) || !optional(x.task, isTask) || !Array.isArray(x.results)) return false;
  const task = x.task === "regression" ? "regression" : "classification";
  return (
    x.results.every((r) => isModelResult(r) && taskOf(r) === task) &&
    x.rankedBy === (task === "regression" ? "rmse" : "f1_macro") &&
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

// ---- Payloads (M12): the neural network's data and its registration. Python: python/fathom/mlp_shell.py.

/** Row-major float32 matrices: per fold the in-fold-fitted preprocessor's train and validation rows, and the
 *  shared preprocessor's search rows. Targets are class indices into `classes`, or (regression) the values. */
export interface MatricesPayload {
  task?: "regression";
  classes?: string[];
  nFeatures: number;
  folds: { Xtr: Float32Array; ytr: Float32Array; Xva: Float32Array; nTr: number; nVa: number }[];
  final: { X: Float32Array; y: Float32Array; n: number };
  targetMean?: number;
  targetStd?: number;
}

export function isMatricesPayload(x: unknown): x is MatricesPayload {
  if (!isRecord(x) || !optional(x.task, (v) => v === "regression") || !isCount(x.nFeatures) || x.nFeatures < 1) return false;
  const d = x.nFeatures;
  const reg = x.task === "regression";
  if (reg ? !(isNum(x.targetMean) && isNum(x.targetStd) && x.classes === undefined) : !(Array.isArray(x.classes) && x.classes.length >= 2 && x.classes.every(isStr))) return false;
  const f32 = (a: unknown, n: number) => a instanceof Float32Array && a.length === n;
  const fin = x.final;
  if (!isRecord(fin) || !isCount(fin.n) || !f32(fin.X, fin.n * d) || !f32(fin.y, fin.n)) return false;
  return (
    Array.isArray(x.folds) &&
    x.folds.length >= 2 &&
    x.folds.every((f) => isRecord(f) && isCount(f.nTr) && isCount(f.nVa) && f32(f.Xtr, f.nTr * d) && f32(f.ytr, f.nTr) && f32(f.Xva, f.nVa * d))
  );
}

/** `registerExternal`'s result: the network's leaderboard row and "too good to be true" re-checked with it. */
export interface RegisterExternalPayload {
  result: AnyModelResult;
  tooGood: AnySearchPayload["tooGood"];
}

export function isRegisterExternalPayload(x: unknown): x is RegisterExternalPayload {
  if (!isRecord(x) || !isModelResult(x.result) || x.result.family !== "mlp_tfjs" || x.result.engine !== "tfjs") return false;
  const t = x.tooGood;
  return isRecord(t) && typeof t.flagged === "boolean" && isStr(t.reason) && optional(t.relatedFinding, isStr);
}

// ---- Payloads (M4): projections for the 3D data cloud. Python: python/fathom/project.py.

export type ProjectMethod = Extract<Req, { type: "project" }>["method"];
export type RowSplit = "train" | "holdout";
export type CellValue = string | number | null;

export interface ProjectPayload {
  /** Never sent (classification payloads have no `task`); declared so `taskOf` accepts every payload. */
  task?: "classification";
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
  if (!isRecord(x) || x.task !== undefined) return false;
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

/** M10b: a regression projection. `target` holds the drawn rows' target values (raw float32 bytes from Python). */
export interface RegProjectPayload {
  task: "regression";
  method: ProjectMethod;
  n: number;
  totalRows: number;
  sampled: boolean;
  dims: number;
  values: Float32Array;
  explainedVariance?: number[];
  target: Float32Array;
  targetName: string;
  /** Of the drawn target values. Colours are clipped at p2 and p98. */
  targetStats: { min: number; p2: number; median: number; p98: number; max: number };
  split: RowSplit[];
  rowIds: number[];
  rows: Record<string, CellValue[]>;
  projectionCode: string;
}

export type AnyProjectPayload = ProjectPayload | RegProjectPayload;

export function isRegProjectPayload(x: unknown): x is RegProjectPayload {
  if (!isRecord(x) || x.task !== "regression") return false;
  if (x.method !== "pca" && x.method !== "umap") return false;
  if (!isCount(x.n) || !isCount(x.totalRows) || x.n > x.totalRows || typeof x.sampled !== "boolean") return false;
  if (!isCount(x.dims) || x.dims < 1 || (x.method === "pca" && x.dims !== 3)) return false;
  const n = x.n;
  if (!(x.values instanceof Float32Array) || x.values.length !== n * x.dims) return false;
  if (x.method === "pca") {
    const ev = x.explainedVariance;
    if (!Array.isArray(ev) || ev.length !== 3 || !ev.every(isScore)) return false;
  } else if (x.explainedVariance !== undefined) return false;
  if (!(x.target instanceof Float32Array) || x.target.length !== n || !x.target.every(Number.isFinite)) return false;
  if (!isStr(x.targetName)) return false;
  const st = x.targetStats;
  if (!isRecord(st) || ![st.min, st.p2, st.median, st.p98, st.max].every(isNum)) return false;
  if (!((st.min as number) <= (st.p2 as number) && (st.p2 as number) <= (st.median as number) && (st.median as number) <= (st.p98 as number) && (st.p98 as number) <= (st.max as number))) return false;
  if (!Array.isArray(x.split) || x.split.length !== n || !x.split.every((s) => s === "train" || s === "holdout")) return false;
  if (!Array.isArray(x.rowIds) || x.rowIds.length !== n || !x.rowIds.every(isCount)) return false;
  if (!isRecord(x.rows) || !isStr(x.projectionCode)) return false;
  return Object.values(x.rows).every((col) => Array.isArray(col) && col.length === n && col.every(isCell));
}

/** A classification projection (no `task`) or a regression one (M10b). */
export function isAnyProjectPayload(x: unknown): x is AnyProjectPayload {
  return isRecord(x) && x.task === "regression" ? isRegProjectPayload(x) : isProjectPayload(x);
}

// ---- Payloads (M5): decision boundaries in the PCA view. Python: python/fathom/boundary.py.

export interface BoundaryPayload {
  /** Never sent; see ProjectPayload.task. */
  task?: "classification";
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
  if (!isRecord(x) || x.task !== undefined) return false;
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
 * M10b: a regression prediction surface. `bandEdges`: 7 edges (the training target's min, its quantiles at
 * 1/6 … 5/6, and its max) that cut values into 6 bands. `pointError` = predicted − actual.
 */
export interface RegBoundaryPayload {
  task: "regression";
  modelId: string;
  gridSize: number;
  projectionCode: string;
  bounds: { min: [number, number, number]; max: [number, number, number] };
  bandEdges: number[];
  /** gridSize³ predicted values, x fastest. */
  cellValue: Float32Array;
  /** Per displayed point, same order as the projection. */
  pointPred: Float32Array;
  pointError: Float32Array;
  /** Share of displayed points whose grid prediction is in the same band as the real one (0–1). */
  agreement: number;
  /** Mean |grid prediction − real prediction| over displayed points, in target units. */
  meanAbsDiff: number;
  ms: number;
}

export type AnyBoundaryPayload = BoundaryPayload | RegBoundaryPayload;

export function isRegBoundaryPayload(x: unknown, points?: number): x is RegBoundaryPayload {
  if (!isRecord(x) || x.task !== "regression") return false;
  if (!isStr(x.modelId) || !isStr(x.projectionCode) || !isCount(x.gridSize) || x.gridSize < 2) return false;
  if (!isRecord(x.bounds) || !isTriple(x.bounds.min) || !isTriple(x.bounds.max)) return false;
  const lo = x.bounds.min;
  const hi = x.bounds.max;
  if (!lo.every((v, i) => v < hi[i])) return false;
  const e = x.bandEdges;
  if (!Array.isArray(e) || e.length !== 7 || !e.every(isNum) || !e.every((v, i) => i === 0 || (e[i - 1] as number) <= v)) return false;
  if (!(x.cellValue instanceof Float32Array) || x.cellValue.length !== x.gridSize ** 3 || !x.cellValue.every(Number.isFinite)) return false;
  if (!(x.pointPred instanceof Float32Array) || !(x.pointError instanceof Float32Array) || x.pointError.length !== x.pointPred.length) return false;
  if (!x.pointPred.every(Number.isFinite) || !x.pointError.every(Number.isFinite)) return false;
  if (points !== undefined && x.pointPred.length !== points) return false;
  return isScore(x.agreement) && isNum(x.meanAbsDiff) && x.meanAbsDiff >= 0 && isNum(x.ms) && x.ms >= 0;
}

/** A classification boundary (no `task`) or a regression surface (M10b). */
export function isAnyBoundaryPayload(x: unknown, points?: number): x is AnyBoundaryPayload {
  return isRecord(x) && x.task === "regression" ? isRegBoundaryPayload(x, points) : isBoundaryPayload(x, points);
}

// ---- Payloads (M6a): error explorer. Python: python/fathom/explain.py.

export interface Contribution {
  column: string;
  /** Signed: positive pushed towards the predicted class. */
  effect: number;
  value: CellValue;
}

export type ExplainMethod = "linear_contribution" | "typical_value_swap";

export interface Neighbour {
  rowId: number;
  distance: number;
  actual: string;
  predicted: string;
  /** PCA coordinates (the same PCA as the 3D view). */
  pca: [number, number, number];
  /** Original values of the columns that differ most from the explained row. */
  values: Record<string, CellValue>;
}

export interface PredictRowPayload {
  /** Never sent; see ProjectPayload.task. */
  task?: "classification";
  modelId: string;
  rowId?: number;
  predicted: string;
  actual?: string;
  proba?: Record<string, number>;
  neighbours: Neighbour[];
  neighbourSummary: string;
  contributions: Contribution[];
  method: ExplainMethod;
  methodLabel: string;
  globalImportance?: { column: string; mean: number; std: number }[];
  /** Added in M6a: the explained row's PCA position (it may not be among the drawn rows). */
  rowPca: [number, number, number];
  /** Added in M6a: the original values the explanation used. */
  rowValues: Record<string, CellValue>;
  ms: number;
}

/** Attached as ModelResult.errors to every "done" model. */
export interface ErrorSummary {
  modelId: string;
  classes: string[];
  /** [actual][predicted], holdout rows. */
  confusion: number[][];
  /** Holdout mistakes, most confident first (at most 200). */
  mistakes: { rowId: number; actual: string; predicted: string; confidence: number }[];
}

export function isErrorSummary(x: unknown): x is ErrorSummary {
  if (!isRecord(x) || !isStr(x.modelId)) return false;
  if (!Array.isArray(x.classes) || !x.classes.every(isStr)) return false;
  const k = x.classes.length;
  if (!Array.isArray(x.confusion) || x.confusion.length !== k) return false;
  if (!x.confusion.every((r) => Array.isArray(r) && r.length === k && r.every(isCount))) return false;
  return (
    Array.isArray(x.mistakes) &&
    x.mistakes.every(
      (m) => isRecord(m) && isCount(m.rowId) && isStr(m.actual) && isStr(m.predicted) && m.actual !== m.predicted && isScore(m.confidence),
    )
  );
}

const isCellRecord = (x: unknown): x is Record<string, CellValue> => isRecord(x) && Object.values(x).every(isCell);

function isNeighbour(x: unknown): x is Neighbour {
  return (
    isRecord(x) &&
    isCount(x.rowId) &&
    isNum(x.distance) &&
    x.distance >= 0 &&
    isStr(x.actual) &&
    isStr(x.predicted) &&
    isTriple(x.pca) &&
    isCellRecord(x.values)
  );
}

export function isPredictRowPayload(x: unknown): x is PredictRowPayload {
  if (!isRecord(x) || x.task !== undefined) return false;
  if (!isStr(x.modelId) || !isStr(x.predicted) || !optional(x.rowId, isCount) || !optional(x.actual, isStr)) return false;
  if (x.proba !== undefined && !(isRecord(x.proba) && Object.values(x.proba).every(isScore))) return false;
  if (!Array.isArray(x.neighbours) || !x.neighbours.every(isNeighbour) || !isStr(x.neighbourSummary)) return false;
  if (!Array.isArray(x.contributions)) return false;
  if (!x.contributions.every((c) => isRecord(c) && isStr(c.column) && isNum(c.effect) && isCell(c.value))) return false;
  if (x.method !== "linear_contribution" && x.method !== "typical_value_swap") return false;
  if (!isStr(x.methodLabel)) return false;
  const gi = x.globalImportance;
  if (gi !== undefined && !(Array.isArray(gi) && gi.every((g) => isRecord(g) && isStr(g.column) && isNum(g.mean) && isNum(g.std)))) return false;
  return isTriple(x.rowPca) && isCellRecord(x.rowValues) && isNum(x.ms) && x.ms >= 0;
}

/** M10b: a regression neighbour: actual and predicted values instead of labels. */
export interface RegNeighbour {
  rowId: number;
  distance: number;
  actual: number;
  predicted: number;
  pca: [number, number, number];
  values: Record<string, CellValue>;
}

/**
 * M10b: a regression explanation. `effect` is in target units: the linear contribution (Ridge, exact; the
 * contributions plus `intercept` rebuild the prediction) or the change in the predicted value when the column
 * is replaced by a typical one. `globalImportance` is the increase in RMSE when a column is shuffled.
 */
export interface RegPredictRowPayload {
  task: "regression";
  modelId: string;
  rowId?: number;
  predicted: number;
  actual?: number;
  /** Share of training targets (0–100) below the prediction. */
  percentile: number;
  neighbours: RegNeighbour[];
  neighbourSummary: string;
  contributions: Contribution[];
  method: ExplainMethod;
  methodLabel: string;
  globalImportance?: { column: string; mean: number; std: number }[];
  importanceLabel?: string;
  intercept?: number;
  rowPca: [number, number, number];
  rowValues: Record<string, CellValue>;
  ms: number;
}

export type AnyPredictRowPayload = PredictRowPayload | RegPredictRowPayload;

function isRegNeighbour(x: unknown): x is RegNeighbour {
  return isRecord(x) && isCount(x.rowId) && isNum(x.distance) && x.distance >= 0 && isNum(x.actual) && isNum(x.predicted) && isTriple(x.pca) && isCellRecord(x.values);
}

export function isRegPredictRowPayload(x: unknown): x is RegPredictRowPayload {
  if (!isRecord(x) || x.task !== "regression") return false;
  if (!isStr(x.modelId) || !isNum(x.predicted) || !optional(x.rowId, isCount) || !optional(x.actual, isNum)) return false;
  if (!isNum(x.percentile) || x.percentile < 0 || x.percentile > 100) return false;
  if (!Array.isArray(x.neighbours) || !x.neighbours.every(isRegNeighbour) || !isStr(x.neighbourSummary)) return false;
  if (!Array.isArray(x.contributions) || !x.contributions.every((c) => isRecord(c) && isStr(c.column) && isNum(c.effect) && isCell(c.value))) return false;
  if (x.method !== "linear_contribution" && x.method !== "typical_value_swap") return false;
  if (!isStr(x.methodLabel) || !optional(x.importanceLabel, isStr) || !optional(x.intercept, isNum)) return false;
  const gi = x.globalImportance;
  if (gi !== undefined && !(Array.isArray(gi) && gi.every((g) => isRecord(g) && isStr(g.column) && isNum(g.mean) && isNum(g.std)))) return false;
  return isTriple(x.rowPca) && isCellRecord(x.rowValues) && isNum(x.ms) && x.ms >= 0;
}

/** A classification explanation (no `task`) or a regression one (M10b). */
export function isAnyPredictRowPayload(x: unknown): x is AnyPredictRowPayload {
  return isRecord(x) && x.task === "regression" ? isRegPredictRowPayload(x) : isPredictRowPayload(x);
}

// ---- Payloads (M6b): hyperparameter terrain. Python: python/fathom/terrain.py.

export type TuneFamily = Extract<ModelFamily, "tree" | "gboost" | "forest" | "svm">;
export const TUNE_FAMILIES: readonly TuneFamily[] = ["tree", "gboost", "forest", "svm"];
export const TERRAIN_GRID = { min: 4, max: 6, default: 6 } as const;

export interface TerrainAxis {
  name: string;
  values: number[];
  log: boolean;
}

/** A classification trial (no `task`): height = CV F1. */
export interface TrialResult {
  kind: "trial";
  task?: "classification";
  family: ModelFamily;
  /** x index, y index. */
  i: number;
  j: number;
  params: Record<string, number>;
  cvF1: number;
  cvF1Std: number;
  trainF1: number;
  seconds: number;
}

/** M10a: a regression trial. Height = CV R² (`score`); `scoreLabel` is "R²". */
export interface RegTrialResult {
  kind: "trial";
  task: "regression";
  family: ModelFamily;
  i: number;
  j: number;
  params: Record<string, number>;
  score: number;
  scoreStd: number;
  trainScore: number;
  scoreLabel: "R²";
  seconds: number;
}

export type AnyTrialResult = TrialResult | RegTrialResult;

/** First partial of a terrain run: the axes, so the surface can be laid out before trials arrive. */
export interface TerrainStart {
  kind: "terrainStart";
  /** M10a: "regression" (with scoreLabel "R²"); missing means classification. */
  task?: Task;
  scoreLabel?: "R²";
  family: ModelFamily;
  x: TerrainAxis;
  y: TerrainAxis;
  total: number;
  rows: number;
  cvFolds: number;
}

export interface TerrainPayload {
  kind: "terrain";
  task?: "classification";
  family: ModelFamily;
  x: TerrainAxis;
  y: TerrainAxis;
  trials: TrialResult[];
  skipped: number;
  rows: number;
  cvFolds: number;
  seconds: number;
  best?: { i: number; j: number };
  /** modelId "<family>_tuned". */
  tuned?: ModelResult;
}

/** M10a: a regression terrain (height = CV R²). */
export interface RegTerrainPayload {
  kind: "terrain";
  task: "regression";
  scoreLabel: "R²";
  family: ModelFamily;
  x: TerrainAxis;
  y: TerrainAxis;
  trials: RegTrialResult[];
  skipped: number;
  rows: number;
  cvFolds: number;
  seconds: number;
  best?: { i: number; j: number };
  tuned?: RegModelResult;
}

export type AnyTerrainPayload = TerrainPayload | RegTerrainPayload;

const MODEL_FAMILIES: readonly string[] = ["logreg", "tree", "forest", "gboost", "knn", "svm", "mlp_tfjs"];

function isAxis(x: unknown): x is TerrainAxis {
  return isRecord(x) && isStr(x.name) && Array.isArray(x.values) && x.values.length >= 1 && x.values.every(isNum) && typeof x.log === "boolean";
}

function isRegTrial(x: Record<string, unknown>, nx: number, ny: number): boolean {
  return (
    x.kind === "trial" &&
    MODEL_FAMILIES.includes(x.family as string) &&
    isCount(x.i) &&
    isCount(x.j) &&
    x.i < nx &&
    x.j < ny &&
    isRecord(x.params) &&
    Object.values(x.params).every(isNum) &&
    isNum(x.score) &&
    x.score <= 1 &&
    isNum(x.scoreStd) &&
    x.scoreStd >= 0 &&
    isNum(x.trainScore) &&
    x.trainScore <= 1 &&
    x.scoreLabel === "R²" &&
    isNum(x.seconds) &&
    x.seconds >= 0
  );
}

/** `nx`, `ny`: axis lengths the indices must fit (when known). */
export function isTrialResult(x: unknown, nx = Infinity, ny = Infinity): x is AnyTrialResult {
  if (isRecord(x) && x.task === "regression") return isRegTrial(x, nx, ny);
  return (
    isRecord(x) &&
    x.task === undefined &&
    x.kind === "trial" &&
    MODEL_FAMILIES.includes(x.family as string) &&
    isCount(x.i) &&
    isCount(x.j) &&
    x.i < nx &&
    x.j < ny &&
    isRecord(x.params) &&
    Object.values(x.params).every(isNum) &&
    isScore(x.cvF1) &&
    isNum(x.cvF1Std) &&
    x.cvF1Std >= 0 &&
    isScore(x.trainF1) &&
    isNum(x.seconds) &&
    x.seconds >= 0
  );
}

export function isTerrainStart(x: unknown): x is TerrainStart {
  return (
    isRecord(x) &&
    x.kind === "terrainStart" &&
    optional(x.task, isTask) &&
    (x.task === "regression" ? x.scoreLabel === "R²" : x.scoreLabel === undefined) &&
    MODEL_FAMILIES.includes(x.family as string) &&
    isAxis(x.x) &&
    isAxis(x.y) &&
    isCount(x.total) &&
    isCount(x.rows) &&
    isCount(x.cvFolds)
  );
}

export function isTerrainPayload(x: unknown): x is AnyTerrainPayload {
  if (!isRecord(x) || x.kind !== "terrain" || !MODEL_FAMILIES.includes(x.family as string)) return false;
  if (!optional(x.task, isTask)) return false;
  const task = taskOf(x as { task?: Task });
  if (task === "regression" ? x.scoreLabel !== "R²" : x.scoreLabel !== undefined) return false;
  if (!isAxis(x.x) || !isAxis(x.y)) return false;
  const nx = x.x.values.length;
  const ny = x.y.values.length;
  if (!Array.isArray(x.trials) || !x.trials.every((t) => isTrialResult(t, nx, ny) && taskOf(t) === task)) return false;
  const cells = new Set(x.trials.map((t: AnyTrialResult) => t.i + nx * t.j));
  if (cells.size !== x.trials.length) return false; // each setting at most once
  if (!isCount(x.skipped) || x.skipped + x.trials.length !== nx * ny) return false;
  if (!isCount(x.rows) || !isCount(x.cvFolds) || !isNum(x.seconds)) return false;
  if (x.best !== undefined) {
    const b = x.best;
    if (!isRecord(b) || !isCount(b.i) || !isCount(b.j) || !cells.has((b.i as number) + nx * (b.j as number))) return false;
  }
  if (x.tuned !== undefined && !(isModelResult(x.tuned) && taskOf(x.tuned) === task && x.tuned.modelId === `${x.family}_tuned`)) return false;
  return true;
}

/** What a `progress.partial` is: a finished model (no `kind`), a terrain start, or a trial. */
export type Partial =
  | { kind: "model"; model: AnyModelResult }
  | { kind: "terrainStart"; start: TerrainStart }
  | { kind: "trial"; trial: AnyTrialResult }
  | { kind: "invalid" };

export function classifyPartial(x: unknown): Partial {
  if (!isRecord(x)) return { kind: "invalid" };
  if (x.kind === undefined) return isModelResult(x) ? { kind: "model", model: x } : { kind: "invalid" };
  if (x.kind === "terrainStart") return isTerrainStart(x) ? { kind: "terrainStart", start: x } : { kind: "invalid" };
  if (x.kind === "trial") return isTrialResult(x) ? { kind: "trial", trial: x } : { kind: "invalid" };
  return { kind: "invalid" };
}

// ---- Payloads (M7a): export. Python: python/fathom/export.py; the worker adds the ONNX parity check.

export interface ExportFile {
  /** Path inside the bundle, e.g. "model.pkl" or "fathom/preprocess.py". */
  name: string;
  bytes: Uint8Array;
}

export type ExportOnnx =
  | {
      ok: true;
      sizeBytes: number;
      parityRows: number;
      maxProbaDiff: number;
      /** Held-out rows left out of the class check because Python's top two classes were exactly tied. */
      tiedRowsSkipped: number;
      opset: number;
    }
  /** M10b, regression: every prediction within `tolerance` (1e-4 × the training target's standard deviation). */
  | { ok: true; sizeBytes: number; parityRows: number; maxAbsDiff: number; tolerance: number; opset: number }
  | { ok: false; reason: string };

export interface ExportPayload {
  modelId: string;
  /** Always includes model.pkl, score.py, requirements.txt, metadata.json, README.md (and fathom/, which
   *  model.pkl needs); model.onnx and onnx_inputs.json only when `onnx.ok`. */
  files: ExportFile[];
  onnx: ExportOnnx;
  ms: number;
}

export const EXPORT_REQUIRED_FILES = ["model.pkl", "score.py", "requirements.txt", "metadata.json", "README.md"] as const;
export const EXPORT_ONNX_FILES = ["model.onnx", "onnx_inputs.json"] as const;

function isExportOnnx(x: unknown): x is ExportOnnx {
  if (!isRecord(x)) return false;
  if (x.ok === false) return isStr(x.reason) && x.reason.length > 0;
  if (x.ok !== true || !isCount(x.sizeBytes) || x.sizeBytes <= 0 || !isCount(x.parityRows) || x.parityRows <= 0 || !isCount(x.opset)) return false;
  if ("maxAbsDiff" in x) {
    // Regression: no tie rule, so no tiedRowsSkipped; the difference is within the tolerance.
    return isNum(x.maxAbsDiff) && x.maxAbsDiff >= 0 && isNum(x.tolerance) && x.tolerance > 0 && x.maxAbsDiff <= x.tolerance && !("tiedRowsSkipped" in x);
  }
  return isNum(x.maxProbaDiff) && x.maxProbaDiff >= 0 && isCount(x.tiedRowsSkipped) && x.tiedRowsSkipped <= x.parityRows;
}

export function isExportPayload(x: unknown): x is ExportPayload {
  if (!isRecord(x) || !isStr(x.modelId) || !isNum(x.ms) || x.ms < 0 || !isExportOnnx(x.onnx)) return false;
  if (!Array.isArray(x.files) || !x.files.every((f) => isRecord(f) && isStr(f.name) && f.name.length > 0 && f.bytes instanceof Uint8Array)) return false;
  const names = (x.files as ExportFile[]).map((f) => f.name);
  if (new Set(names).size !== names.length) return false;
  if (!EXPORT_REQUIRED_FILES.every((n) => names.includes(n))) return false;
  const onnxFiles = EXPORT_ONNX_FILES.filter((n) => names.includes(n)).length;
  if (x.onnx.ok) {
    const onnxFile = (x.files as ExportFile[]).find((f) => f.name === "model.onnx");
    return onnxFiles === 2 && onnxFile!.bytes.byteLength === x.onnx.sizeBytes;
  }
  return onnxFiles === 0;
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
