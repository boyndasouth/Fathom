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

/** `?parity=1`: test-a-row also asks Python and shows whether ONNX and Python agree (M7a). */
export function devParity(): boolean {
  return param("parity") === "1";
}
