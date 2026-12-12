// Runs one UMAP layout in a fresh worker and terminates it afterwards (or on cancel).
import type { UmapEvent, UmapRequest } from "./umap.worker";

export interface UmapRun {
  promise: Promise<{ coords: Float32Array; ms: number }>;
  cancel(): void;
}

export function runUmap(
  values: Float32Array,
  n: number,
  dims: number,
  seed: number,
  onProgress: (stage: string, pct: number) => void,
): UmapRun {
  const w = new Worker(new URL("./umap.worker.ts", import.meta.url), { type: "module" });
  let settle: ((err?: Error) => void) | null = null;
  const promise = new Promise<{ coords: Float32Array; ms: number }>((resolve, reject) => {
    settle = (err) => {
      w.terminate();
      settle = null;
      if (err) reject(err);
    };
    w.onmessage = (e: MessageEvent<UmapEvent>) => {
      const evt = e.data;
      if (evt.type === "progress") onProgress(evt.stage, evt.pct);
      else if (evt.type === "done") {
        settle?.();
        resolve({ coords: evt.coords, ms: evt.ms });
      } else settle?.(new Error(evt.message));
    };
    w.onerror = (e) => settle?.(new Error(e.message || "The UMAP worker crashed."));
  });
  // Copy: the caller keeps its matrix, and only the copy is transferred.
  const copy = values.slice(0, n * dims);
  const req: UmapRequest = { type: "run", values: copy, n, dims, seed };
  w.postMessage(req, [copy.buffer]);
  return { promise, cancel: () => settle?.(new Error("cancelled")) };
}
