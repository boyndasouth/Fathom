// onnxruntime-web is pinned to exactly this version in package.json. Kept in its own module so the
// service worker can name its cache without importing onnxruntime itself.
export const ORT_VERSION = "1.31.1";

/** Matches the .wasm Vite emits for onnxruntime-web (hashed name), for the service worker's route. */
export const ORT_WASM_PATH = /^\/assets\/ort-wasm-simd-threaded-[\w-]+\.wasm$/;
