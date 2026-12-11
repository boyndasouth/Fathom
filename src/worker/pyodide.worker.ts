// Production Pyodide worker. M0 handles only `init`; every other request
// replies with an `error` saying it is not implemented yet.
import type { Evt, Req } from "./protocol";
import { PYODIDE_INDEX_URL } from "./pyodideVersion";
import { importPyodide, type PyodideInterface } from "./pyodideTypes";

let pyodide: PyodideInterface | null = null;
let initPromise: Promise<void> | null = null;

function post(evt: Evt): void {
  self.postMessage(evt);
}

function progress(stage: string, pct: number): void {
  post({ type: "progress", id: "init", stage, pct });
}

async function init(): Promise<void> {
  progress("Downloading Python (Pyodide)", 5);
  const mod = await importPyodide(PYODIDE_INDEX_URL);
  pyodide = await mod.loadPyodide({ indexURL: PYODIDE_INDEX_URL });

  progress("Downloading numpy, pandas, scikit-learn", 40);
  await pyodide.loadPackage(["numpy", "pandas", "scikit-learn"]);

  progress("Importing scikit-learn", 85);
  const sklearnVersion = String(
    await pyodide.runPythonAsync("import numpy, pandas, sklearn\nsklearn.__version__"),
  );
  console.info(`[fathom worker] Pyodide ${pyodide.version}, scikit-learn ${sklearnVersion}`);
  // The App reads the sklearn version from this stage text (no new protocol fields in M0).
  progress(`Imported scikit-learn ${sklearnVersion}`, 100);

  post({ type: "ready", pyodideVersion: pyodide.version });
}

self.onmessage = (e: MessageEvent<Req>) => {
  const req = e.data;
  if (req.type === "init") {
    if (!initPromise) {
      initPromise = init().catch((err: unknown) => {
        initPromise = null;
        post({ type: "error", id: "init", message: err instanceof Error ? err.message : String(err) });
      });
    }
    return;
  }
  post({ type: "error", id: req.id, message: `"${req.type}" is not implemented in M0.` });
};
