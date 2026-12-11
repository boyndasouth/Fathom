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

function isRecord(x: unknown): x is Record<string, unknown> {
  return typeof x === "object" && x !== null && !Array.isArray(x);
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
