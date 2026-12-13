// Offline use (M7b): cache names, old-cache clean-up and the offline status, as pure functions shared
// by the service worker (src/sw.ts) and the page (src/offline/offline.ts). Tested in tests/offline.test.ts.

/** not_cached: the app can't work offline yet. python_cached: it can (Python, scikit-learn, DuckDB and
 *  the app itself are cached). fully_cached: the ONNX exporter's wheels are cached too. */
export type OfflineStatus = "not_cached" | "python_cached" | "fully_cached";

/** One cache per runtime version, so a new Pyodide or DuckDB version never mixes with the old files. */
export function pyodideCacheName(version: string): string {
  return `fathom-pyodide-${version}`;
}

export function duckdbCacheName(version: string): string {
  return `fathom-duckdb-${version}`;
}

export function ortCacheName(version: string): string {
  return `fathom-ort-${version}`;
}

/** Fathom's runtime caches that are not current (older Pyodide, DuckDB or onnxruntime): delete these.
 *  Workbox's own precache (the app shell) is cleaned up by Workbox. */
export function staleCaches(existing: readonly string[], current: readonly string[]): string[] {
  return existing.filter((name) => /^fathom-(pyodide|duckdb|ort)-/.test(name) && !current.includes(name));
}

/** onnxruntime-web 1.31.1's ort-wasm-simd-threaded.wasm (14,848,852 bytes), for size estimates. */
export const ORT_WASM_BYTES = 14_848_852;

/** public/pyodide/<version>/fathom-files.json (scripts/fetch-pyodide.mjs). */
export interface PyodideFiles {
  version: string;
  files: { file_name: string; bytes: number; group: "python" | "exporter" }[];
  exporterWheels: string[];
}

/** public/duckdb/<version>/fathom-files.json (scripts/copy-duckdb.mjs). */
export interface DuckDbFiles {
  version: string;
  bundles: Record<"eh" | "mvp", { worker: string; parts: string[]; bytes: number; sha256: string }>;
}

/** Paths on this site that must be cached: `app` for working offline; `exporter` for ONNX export and
 *  ONNX test-a-row too (the exporter wheels and onnxruntime's .wasm). */
export interface NeededFiles {
  app: string[];
  exporter: string[];
  /** Total bytes of each list (manifests not counted; the onnxruntime .wasm counted at ORT_WASM_BYTES). */
  appBytes: number;
  exporterBytes: number;
}

/**
 * Which runtime files offline use needs. `duckdbBundle` is the DuckDB build this browser picked ("eh"
 * on every current browser); the other build is never downloaded, so it isn't needed.
 */
export function neededFiles(
  py: PyodideFiles,
  pyBase: string,
  pyJson: string,
  duck: DuckDbFiles,
  duckBase: string,
  duckJson: string,
  duckdbBundle: "eh" | "mvp",
  ortWasm: string,
): NeededFiles {
  const b = duck.bundles[duckdbBundle];
  const pyApp = py.files.filter((f) => f.group === "python");
  const pyExp = py.files.filter((f) => f.group === "exporter");
  return {
    app: [pyJson, ...pyApp.map((f) => pyBase + f.file_name), duckJson, duckBase + b.worker, ...b.parts.map((p) => duckBase + p)],
    exporter: [...pyExp.map((f) => pyBase + f.file_name), ortWasm],
    appBytes: pyApp.reduce((s, f) => s + f.bytes, 0) + b.bytes,
    exporterBytes: pyExp.reduce((s, f) => s + f.bytes, 0) + ORT_WASM_BYTES,
  };
}

/**
 * The offline status from what is cached. The service worker must be active too: without it the page
 * itself can't load offline, whatever is in the cache.
 */
export function offlineStatus(needed: NeededFiles, isCached: (path: string) => boolean, swActive: boolean): OfflineStatus {
  if (!swActive || needed.app.length === 0 || !needed.app.every(isCached)) return "not_cached";
  return needed.exporter.every(isCached) ? "fully_cached" : "python_cached";
}

/** The "Offline status" lines, in plain words. */
export function offlineStatusLines(status: OfflineStatus): string[] {
  switch (status) {
    case "not_cached":
      return ["Not cached yet: keep this tab open until Python finishes loading once."];
    case "python_cached":
      return [
        "Ready to work offline (Python cached).",
        "ONNX export needs one online export first. The Python scorer works offline.",
      ];
    case "fully_cached":
      return ["Ready to work offline (Python cached, ONNX exporter too)."];
  }
}

/** "46.1 MB" style sizes for the offline panel (decimal megabytes, as browsers report storage). */
export function formatMB(bytes: number): string {
  if (!(bytes >= 0)) return "unknown";
  if (bytes < 1e6) return `${Math.max(0, Math.round(bytes / 1e3))} kB`;
  return `${(bytes / 1e6).toFixed(bytes < 1e8 ? 1 : 0)} MB`;
}
