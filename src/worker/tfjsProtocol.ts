// M12: messages between the app and the TensorFlow.js worker (src/worker/tfjs.worker.ts). This worker is
// Fathom's own (not Python's), so these are not SPEC §4 requests; the Python side adds `matrices` and
// `registerExternal` (src/worker/protocol.ts).
import type { MlpJob, MlpOutcome } from "../data/mlp";

export type TfjsReq = { type: "train"; id: string; job: MlpJob };

export type TfjsEvt =
  | { type: "progress"; id: string; stage: string; pct: number }
  /** `backend`: "wasm" (SIMD, one thread), or "cpu" where WebAssembly SIMD is missing. */
  | { type: "result"; id: string; outcome: MlpOutcome; backend: string }
  | { type: "error"; id: string; message: string };

/** The parts of the job's arrays that can be moved to the worker instead of copied. */
export function jobTransfer(job: MlpJob): ArrayBuffer[] {
  const arrays = [...job.folds.flatMap((f) => [f.Xtr, f.ytr, f.Xva]), job.final.X, job.final.y];
  return [...new Set(arrays.map((a) => a.buffer as ArrayBuffer))];
}
