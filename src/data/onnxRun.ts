// M7a: run an exported model.onnx with onnxruntime-web (WASM backend, one thread). Used by the
// Python worker for the parity check and by the test-a-row form on the page.
//
// onnxruntime-web is pinned (package.json, exact 1.31.1). Its WASM-only entry loads
// ort-wasm-simd-threaded.wasm (14.2 MiB), which Vite copies into dist/assets, so it is served from
// our own site (under the 25 MiB per-file limit), not from a CDN. It is imported only when needed.
import type { CellValue } from "../worker/protocol";
import { buildFeeds, isRegOutputs, type OnnxInput, type OnnxOutputs } from "./onnxFeeds";
import { ORT_WASM_URL } from "./ortWasm";

export { ORT_VERSION } from "./ortVersion";

type Ort = typeof import("onnxruntime-web/wasm");
let ortPromise: Promise<Ort> | null = null;

function loadOrt(): Promise<Ort> {
  ortPromise ??= import("onnxruntime-web/wasm").then((ort) => {
    ort.env.wasm.numThreads = 1; // no SharedArrayBuffer needed, and Python keeps the other cores
    ort.env.wasm.proxy = false;
    // The exact file the offline cache holds (M8a), not one onnxruntime picks for itself.
    ort.env.wasm.wasmPaths = { wasm: ORT_WASM_URL };
    return ort;
  });
  return ortPromise;
}

export interface OnnxAnswer {
  /** Classification only (empty for regression). */
  labels: string[];
  /** Row-major, rows × classes (float32 from the model). Classification only. */
  proba: Float32Array | Float64Array;
  /** M10b, regression: one predicted value per row (float32 from the model). Empty for classification. */
  values: Float32Array | Float64Array;
  ms: number;
}

export interface OnnxModel {
  run(rows: readonly Record<string, CellValue | boolean | undefined>[]): Promise<OnnxAnswer>;
  release(): Promise<void>;
}

/** Load model.onnx bytes once; run it on rows of original values (see onnxFeeds.ts for the rules). */
export async function loadOnnx(bytes: Uint8Array, inputs: readonly OnnxInput[], outputs: OnnxOutputs): Promise<OnnxModel> {
  const ort = await loadOrt();
  // The session may keep the buffer: give it its own copy.
  const session = await ort.InferenceSession.create(bytes.slice(), { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  return {
    async run(rows) {
      const t0 = performance.now();
      const n = rows.length;
      const feeds: Record<string, InstanceType<Ort["Tensor"]>> = {};
      for (const [name, f] of Object.entries(buildFeeds(inputs, rows))) {
        feeds[name] = f.type === "string" ? new ort.Tensor("string", f.data, [n, 1]) : new ort.Tensor("float64", f.data, [n, 1]);
      }
      if (isRegOutputs(outputs)) {
        const data = (await session.run(feeds, [outputs.prediction]))[outputs.prediction].data;
        if (!(data instanceof Float32Array || data instanceof Float64Array)) throw new Error("The ONNX file's predictions aren't numbers.");
        return { labels: [], proba: new Float32Array(0), values: data, ms: performance.now() - t0 };
      }
      const out = await session.run(feeds, [outputs.label, outputs.probabilities]);
      const label = out[outputs.label];
      const proba = out[outputs.probabilities];
      const labels = Array.from(label.data as ArrayLike<unknown>, (v) => String(v));
      const data = proba.data;
      if (!(data instanceof Float32Array || data instanceof Float64Array)) throw new Error("The ONNX file's probabilities aren't numbers.");
      return { labels, proba: data, values: new Float32Array(0), ms: performance.now() - t0 };
    },
    release: () => session.release(),
  };
}
