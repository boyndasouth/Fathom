// Production Pyodide worker: loads Python, writes Fathom's own .py modules into the
// Pyodide filesystem, and answers `loadCsv`, `preflight`, `search`, `project`, `boundary` and
// `predictRow`. `exportOnnx` replies with an `error` until its milestone lands.
import { shortPythonError, type Evt, type JobId, type Req } from "./protocol";
import { PYODIDE_INDEX_URL } from "./pyodideVersion";
import { importPyodide, type PyModule, type PyodideInterface } from "./pyodideTypes";

// python/fathom/*.py, bundled as text. They stay plain .py files so desktop pytest can import them.
const PY_SOURCES = import.meta.glob("../../python/fathom/*.py", {
  query: "?raw",
  import: "default",
  eager: true,
}) as Record<string, string>;

const PY_ROOT = "/home/pyodide/fathom_src";
// Loaded one at a time so the app sees progress between each (and can spot a stalled download).
// scikit-learn's own dependencies (joblib, threadpoolctl) come with it.
const PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn"] as const;

let pyodide: PyodideInterface | null = null;
let api: PyModule | null = null;
let initPromise: Promise<void> | null = null;

function post(evt: Evt): void {
  self.postMessage(evt);
}

function progress(id: JobId, stage: string, pct: number, partial?: unknown): void {
  const evt: Evt = { type: "progress", id, stage, pct: Math.max(0, Math.min(100, pct)) };
  if (partial !== undefined) evt.partial = partial;
  post(evt);
}

function writePythonSources(py: PyodideInterface): void {
  py.FS.mkdirTree(`${PY_ROOT}/fathom`);
  for (const [path, text] of Object.entries(PY_SOURCES)) {
    const name = path.split("/").at(-1)!;
    py.FS.writeFile(`${PY_ROOT}/fathom/${name}`, text);
  }
  py.runPython(`import sys\nif ${JSON.stringify(PY_ROOT)} not in sys.path: sys.path.insert(0, ${JSON.stringify(PY_ROOT)})`);
}

async function init(): Promise<void> {
  progress("init", "Downloading Python (Pyodide)", 2);
  const mod = await importPyodide(PYODIDE_INDEX_URL);
  const py = await mod.loadPyodide({ indexURL: PYODIDE_INDEX_URL });
  progress("init", "Python started", 20);

  for (let i = 0; i < PACKAGES.length; i++) {
    const name = PACKAGES[i];
    const pct = 20 + (65 * i) / PACKAGES.length;
    progress("init", `Downloading ${name} (${i + 1} of ${PACKAGES.length})`, pct);
    await py.loadPackage(name);
    progress("init", `Loaded ${name}`, 20 + (65 * (i + 1)) / PACKAGES.length);
  }

  progress("init", "Importing scikit-learn", 88);
  const sklearnVersion = String(await py.runPythonAsync("import numpy, pandas, sklearn\nsklearn.__version__"));
  writePythonSources(py);
  progress("init", "Loading Fathom's Python code", 95);
  api = py.pyimport("fathom.worker_api");
  pyodide = py;
  console.info(`[fathom worker] Pyodide ${py.version}, scikit-learn ${sklearnVersion}`);
  post({ type: "ready", pyodideVersion: py.version, sklearnVersion });
}

/** The parts of a Python object proxy that `project` and `boundary` need (a tuple of str and bytes). */
interface PyProxyLike {
  get(i: number): unknown;
  toJs(): unknown;
  destroy(): void;
}

/** Copy Python bytes into a fresh buffer we own (aligned for any typed array), ready to transfer. */
function ownBytes(raw: PyProxyLike): ArrayBuffer {
  try {
    const bytes = raw.toJs() as Uint8Array;
    const out = new ArrayBuffer(bytes.byteLength);
    new Uint8Array(out).set(bytes);
    return out;
  } finally {
    raw.destroy();
  }
}

/** Read Python's (json, bytes, bytes, ...) tuple: the parsed JSON and one buffer per bytes item. */
function readTuple(res: PyProxyLike, buffers: number): { json: Record<string, unknown>; bufs: ArrayBuffer[] } {
  try {
    const json = JSON.parse(String(res.get(0))) as Record<string, unknown>;
    const bufs: ArrayBuffer[] = [];
    for (let i = 1; i <= buffers; i++) bufs.push(ownBytes(res.get(i) as PyProxyLike));
    return { json, bufs };
  } finally {
    res.destroy();
  }
}

/**
 * Run a Python call that returns (json, bytes...), turn the bytes into typed arrays, and post the
 * payload with those arrays transferred (not copied, not sent as nested lists).
 */
async function runArrayJob(
  id: JobId,
  call: (api: PyModule) => unknown,
  arrays: readonly (readonly [string, (b: ArrayBuffer) => ArrayBufferView])[],
): Promise<void> {
  try {
    if (initPromise) await initPromise;
    if (!pyodide || !api) throw new Error("Python isn't ready yet. Wait for it to finish loading.");
    const { json, bufs } = readTuple(call(api) as PyProxyLike, arrays.length);
    const payload: Record<string, unknown> = { ...json };
    arrays.forEach(([key, make], i) => (payload[key] = make(bufs[i])));
    const evt: Evt = { type: "result", id, payload };
    self.postMessage(evt, { transfer: bufs });
  } catch (err) {
    const raw = err instanceof Error ? err.message : String(err);
    console.error(`[fathom worker] job ${id} failed`, err);
    post({ type: "error", id, message: shortPythonError(raw) });
  }
}

const PROJECT_ARRAYS = [["values", (b: ArrayBuffer) => new Float32Array(b)]] as const;
const BOUNDARY_ARRAYS = [
  ["cellClass", (b: ArrayBuffer) => new Uint8Array(b)],
  ["cellConfidence", (b: ArrayBuffer) => new Float32Array(b)],
  ["pointPred", (b: ArrayBuffer) => new Uint8Array(b)],
  ["pointCorrect", (b: ArrayBuffer) => new Uint8Array(b)],
] as const;

/** Run one Python call that returns a JSON string, and post `result` or a short `error`. */
async function runJob(id: JobId, call: (api: PyModule) => unknown): Promise<void> {
  try {
    if (initPromise) await initPromise;
    if (!pyodide || !api) throw new Error("Python isn't ready yet. Wait for it to finish loading.");
    const json = call(api);
    post({ type: "result", id, payload: JSON.parse(String(json)) as unknown });
  } catch (err) {
    const raw = err instanceof Error ? err.message : String(err);
    console.error(`[fathom worker] job ${id} failed`, err);
    post({ type: "error", id, message: shortPythonError(raw) });
  }
}

self.onmessage = (e: MessageEvent<Req>) => {
  const req = e.data;
  switch (req.type) {
    case "init":
      if (!initPromise) {
        initPromise = init().catch((err: unknown) => {
          initPromise = null;
          post({ type: "error", id: "init", message: err instanceof Error ? err.message : String(err) });
        });
      }
      return;
    case "loadCsv":
      void runJob(req.id, (a) => a.load_csv(req.csvText, req.targetColumn, req.seed));
      return;
    case "preflight":
      void runJob(req.id, (a) => a.preflight((stage: string, pct: number) => progress(req.id, stage, pct)));
      return;
    case "search":
      // Python calls back with (stage, pct, partialJson | None) after each fold and each model
      // (with `terrain`: after each trial). The terrain request goes to Python as JSON, or None.
      void runJob(req.id, (a) =>
        a.search(
          JSON.stringify(req.models),
          req.cvFolds,
          req.budgetSeconds,
          (stage: string, pct: number, json?: string | null) =>
            progress(req.id, stage, pct, typeof json === "string" ? (JSON.parse(json) as unknown) : undefined),
          req.terrain ? JSON.stringify(req.terrain) : null,
        ),
      );
      return;
    case "project":
      void runArrayJob(req.id, (a) => a.project(req.method, req.dims), PROJECT_ARRAYS);
      return;
    case "boundary":
      void runArrayJob(req.id, (a) => a.boundary(req.modelId, req.gridSize), BOUNDARY_ARRAYS);
      return;
    case "predictRow":
      // `row` holds original values; the optional reserved key `__rowId` names a loaded row.
      void runJob(req.id, (a) => a.predict_row(req.modelId, JSON.stringify(req.row)));
      return;
    default:
      post({ type: "error", id: req.id, message: `"${req.type}" is not implemented yet.` });
  }
};
