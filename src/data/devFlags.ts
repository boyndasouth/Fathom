// Dev-only URL overrides (same pattern as `?pyTimeoutMs` in worker/client.ts). In a production
// build `import.meta.env.DEV` is false, so every flag reads as unset and the code is dropped.

function param(name: string): string | null {
  if (!import.meta.env.DEV) return null;
  return new URLSearchParams(self.location.search).get(name);
}

/** `?searchBudget=5`: replace the model search's time budget (seconds) to test the budget-skip path. */
export function devSearchBudget(): number | null {
  const v = Number(param("searchBudget"));
  return v > 0 ? v : null;
}

/** `?fps=1`: frames-per-second overlay on the 3D cloud. */
export function devShowFps(): boolean {
  return param("fps") === "1";
}

/** `?nowebgl=1`: force the 2D fallback, as if WebGL were unavailable. */
export function devNoWebgl(): boolean {
  return param("nowebgl") === "1";
}

export type DevFailure = "wasm" | "python" | "oom" | "duckdb" | "quota" | "offline" | "csv";

/** `?fail=<kind>` (M8a): force one error state to check its message. */
export function devFail(): DevFailure | null {
  const v = param("fail");
  return v === "wasm" || v === "python" || v === "oom" || v === "duckdb" || v === "quota" || v === "offline" || v === "csv" ? v : null;
}

/** `?parity=1`: test-a-row also asks Python and shows whether ONNX and Python agree (M7a). */
export function devParity(): boolean {
  return param("parity") === "1";
}
