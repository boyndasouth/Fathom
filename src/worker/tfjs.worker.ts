// M12: trains the neural network (`mlp_tfjs`) with TensorFlow.js, off the main thread and away from Python's
// worker. Lazy-loaded: the app only starts it when the network is ticked. The backend is wasm (SIMD, one
// thread) on the CPU, never WebGL, so the 3D scene keeps the integrated GPU to itself. Spike D chose it: it
// repeats byte for byte and is about 2.5× faster than the plain JavaScript `cpu` backend. A browser without
// WebAssembly SIMD falls back to `cpu`; its numbers differ, and the result's `params.backend` says which ran.
import * as tf from "@tensorflow/tfjs-core";
import "@tensorflow/tfjs-core/dist/register_all_gradients";
import { setWasmPaths } from "@tensorflow/tfjs-backend-wasm";
import simdWasmUrl from "@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-simd.wasm?url";
import { trainAll } from "../data/mlp";
import type { TfjsEvt, TfjsReq } from "./tfjsProtocol";

let backend: Promise<string> | null = null;

async function pickBackend(): Promise<string> {
  tf.env().set("WASM_HAS_MULTITHREAD_SUPPORT", false);
  try {
    if (await tf.env().getAsync("WASM_HAS_SIMD_SUPPORT")) {
      // Only the SIMD build is shipped. setWasmPaths wants all three names; with threads off and SIMD present,
      // tfjs fetches only tfjs-backend-wasm-simd.wasm.
      setWasmPaths({ "tfjs-backend-wasm-simd.wasm": simdWasmUrl, "tfjs-backend-wasm.wasm": simdWasmUrl, "tfjs-backend-wasm-threaded-simd.wasm": simdWasmUrl });
      if (await tf.setBackend("wasm")) {
        await tf.ready();
        return "wasm";
      }
    }
  } catch (err) {
    console.warn("[fathom tfjs] wasm backend unavailable; using cpu", err);
  }
  await import("@tensorflow/tfjs-backend-cpu");
  await tf.setBackend("cpu");
  await tf.ready();
  return "cpu";
}

function post(evt: TfjsEvt, transfer: Transferable[] = []): void {
  self.postMessage(evt, { transfer });
}

self.onmessage = async (e: MessageEvent<TfjsReq>) => {
  const req = e.data;
  if (req.type !== "train") return;
  try {
    backend ??= pickBackend();
    const name = await backend;
    const outcome = await trainAll(tf, req.job, (stage, pct) => post({ type: "progress", id: req.id, stage, pct }));
    const transfer =
      outcome.status === "done"
        ? [...new Set([...outcome.weights.kernels, ...outcome.weights.biases, ...outcome.foldPredictions, outcome.finalPredictions].map((a) => a.buffer as ArrayBuffer))]
        : [];
    post({ type: "result", id: req.id, outcome, backend: name }, transfer);
  } catch (err) {
    console.error("[fathom tfjs] training failed", err);
    post({ type: "error", id: req.id, message: err instanceof Error ? err.message : String(err) });
  }
};
