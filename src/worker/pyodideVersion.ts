// Single source of truth for the Pyodide version.
// Verified 2026-12-11: npm `pyodide` dist-tag "latest" = 314.0.8 (Python 3.14.2),
// and https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide-lock.json lists
// numpy 2.4.6, pandas 3.0.2, scikit-learn 1.8.0.
export const PYODIDE_VERSION = "314.0.8";
export const PYODIDE_INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
