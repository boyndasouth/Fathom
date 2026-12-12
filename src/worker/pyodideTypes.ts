// Minimal hand-written types for the parts of Pyodide we use.
// Pyodide is loaded at runtime from our own site (/pyodide/<version>/), so we do not install the npm package.

export interface PyodideInterface {
  version: string;
  loadPackage(names: string | string[], options?: { messageCallback?: (msg: string) => void }): Promise<unknown>;
  runPythonAsync(code: string, options?: { globals?: unknown }): Promise<unknown>;
  runPython(code: string): unknown;
  globals: { set(name: string, value: unknown): void; get(name: string): unknown };
  FS: { writeFile(path: string, data: string | Uint8Array): void; mkdirTree(path: string): void };
  /** Import a Python module; its functions can be called from JS. */
  pyimport(name: string): PyModule;
}

/** A Python module proxy. Only the functions Fathom calls are typed (see python/fathom/worker_api.py). */
export interface PyModule {
  [fn: string]: (...args: unknown[]) => unknown;
}

export interface PyodideModule {
  loadPyodide(options: { indexURL: string }): Promise<PyodideInterface>;
}

export async function importPyodide(indexURL: string): Promise<PyodideModule> {
  return (await import(/* @vite-ignore */ `${indexURL}pyodide.mjs`)) as PyodideModule;
}
