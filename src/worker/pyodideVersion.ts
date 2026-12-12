// Single source of truth for the Pyodide version (scripts/fetch-pyodide.mjs reads it too).
// Verified 2026-12-11: npm `pyodide` dist-tag "latest" = 314.0.8 (Python 3.14.2); its
// pyodide-lock.json lists numpy 2.4.6, pandas 3.0.2, scikit-learn 1.8.0.
export const PYODIDE_VERSION = "314.0.8";
/**
 * M7b: Pyodide and every wheel Fathom uses are served from our own site (downloaded at build time by
 * scripts/fetch-pyodide.mjs into public/pyodide/<version>/), so the service worker can cache them for
 * offline use. A path on this site; resolve it against the page or worker origin before use.
 */
export const PYODIDE_BASE = `/pyodide/${PYODIDE_VERSION}/`;
/** Written by scripts/fetch-pyodide.mjs: every file and which group ("python" or "exporter") needs it. */
export const PYODIDE_FILES_JSON = `${PYODIDE_BASE}fathom-files.json`;
/** Exporter wheels micropip would otherwise take from PyPI (the same pins as before M7b). */
export const EXPORTER_PYPI_FALLBACK = ["packaging", "onnx==1.23.2", "skl2onnx==1.21.0"] as const;
