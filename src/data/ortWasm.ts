// The onnxruntime-web build Fathom uses (M7a) and where its .wasm is served (M8a).
//
// The .wasm (14.2 MiB) is not in the service worker's precache: precaching it on a first visit competed
// with the Python download (M7b measured ~3 s). It goes into its own versioned runtime cache instead,
// filled after Python is ready (src/offline/offline.ts) or when ONNX first runs.
import ortWasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";

export { ORT_VERSION } from "./ortVersion";

/** The hashed URL Vite gives the .wasm (e.g. /assets/ort-wasm-simd-threaded-<hash>.wasm). */
export const ORT_WASM_URL: string = ortWasmUrl;
