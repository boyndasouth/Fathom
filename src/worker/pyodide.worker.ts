// Production Pyodide worker: loads Python, writes Fathom's own .py modules into the
// Pyodide filesystem, and answers `loadCsv`, `preflight`, `search`, `project`, `boundary`,
// `predictRow` and `exportOnnx` (M7a: Python builds the bundle; the ONNX parity check runs here, in
// onnxruntime-web, the same engine the test-a-row form uses). M12: `matrices` and `registerExternal` for the
// neural network, which trains in its own TF.js worker.
import { compareParity, compareRegParity, type OnnxInput, type OnnxOutputs, type ParityResult, type RegParityResult } from "../data/onnxFeeds";
import { concatFloat32 } from "../data/mlp";
import { loadOnnx } from "../data/onnxRun";
import { shortPythonError, type CellValue, type Evt, type ExportFile, type ExportOnnx, type ExportPayload, type JobId, type MatricesPayload, type Req } from "./protocol";
import { EXPORTER_PYPI_FALLBACK, PYODIDE_BASE, PYODIDE_FILES_JSON } from "./pyodideVersion";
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
let exporterPromise: Promise<void> | null = null;

// Our own site, as an absolute URL (Pyodide and micropip need one).
const PYODIDE_INDEX_URL = new URL(PYODIDE_BASE, self.location.origin).href;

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
type ArraySpec = readonly (readonly [string, (b: ArrayBuffer) => ArrayBufferView])[];

/** `arrays` per task: M10b regression payloads carry different arrays (the JSON's `task` says which). */
async function runArrayJob(id: JobId, call: (api: PyModule) => unknown, byTask: { classification: ArraySpec; regression: ArraySpec }): Promise<void> {
  try {
    if (initPromise) await initPromise;
    if (!pyodide || !api) throw new Error("Python isn't ready yet. Wait for it to finish loading.");
    const res = call(api) as PyProxyLike;
    let arrays: ArraySpec;
    try {
      arrays = (JSON.parse(String(res.get(0))) as { task?: string }).task === "regression" ? byTask.regression : byTask.classification;
    } catch (err) {
      res.destroy();
      throw err;
    }
    const { json, bufs } = readTuple(res, arrays.length);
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

/**
 * Install the ONNX exporter once per worker. A failed install can be retried by the next export.
 *
 * M7b: the wheels come from our own site (fetched at build time, so the service worker can cache them):
 * onnx and skl2onnx by URL, their dependencies (packaging, protobuf, ml-dtypes, typing-extensions) from
 * Pyodide's lock file, which points at our site too. If that fails (an old deploy without the files),
 * fall back to PyPI with the same pins as before.
 */
function ensureExporter(py: PyodideInterface): Promise<void> {
  exporterPromise ??= (async () => {
    await py.loadPackage(["micropip", "packaging"]);
    try {
      const res = await fetch(new URL(PYODIDE_FILES_JSON, self.location.origin));
      if (!res.ok) throw new Error(`HTTP ${res.status} for ${PYODIDE_FILES_JSON}`);
      const wheels = ((await res.json()) as { exporterWheels: string[] }).exporterWheels.map((w) => `${PYODIDE_INDEX_URL}${w}`);
      // One at a time, in order (onnx before skl2onnx, which needs it), so nothing is looked up on PyPI.
      for (const url of wheels) await py.runPythonAsync(`import micropip\nawait micropip.install(${JSON.stringify(url)})`);
    } catch (err) {
      console.warn("[fathom worker] exporter from our own site failed; trying PyPI", err);
      await py.runPythonAsync(`import micropip\nawait micropip.install(${JSON.stringify(EXPORTER_PYPI_FALLBACK)})`);
    }
  })().catch((err: unknown) => {
    exporterPromise = null;
    throw err;
  });
  return exporterPromise;
}

interface ExportCandidate {
  ok: boolean;
  reason?: string;
  /** M10b: "regression" when the parity data is predicted values (`values`, `tolerance`). */
  task?: "regression";
  inputs?: OnnxInput[];
  outputs?: OnnxOutputs;
  parity?: {
    rows: Record<string, CellValue>[];
    labels?: string[];
    proba?: number[][];
    values?: number[];
    tolerance?: number;
    roundsBefore?: string;
  };
}

/**
 * exportOnnx: 1) install the exporter (first time), 2) Python converts to ONNX, 3) onnxruntime-web runs
 * the ONNX file on up to 200 held-out rows and compares with Python, 4) Python packs every file,
 * with model.onnx only if step 3 passed. Any ONNX trouble still gives a bundle (with score.py).
 */
async function exportJob(id: JobId, modelId: string): Promise<void> {
  const t0 = performance.now();
  try {
    if (initPromise) await initPromise;
    if (!pyodide || !api) throw new Error("Python isn't ready yet. Wait for it to finish loading.");
    const py = pyodide;
    const a = api;
    let status: ParityResult | RegParityResult | { ok: false; reason: string };
    progress(id, "Preparing the exporter (first time only)", 5);
    let installed = true;
    try {
      await ensureExporter(py);
    } catch (err) {
      installed = false;
      console.warn("[fathom worker] the ONNX exporter couldn't be installed", err);
      status = {
        ok: false,
        reason:
          "The ONNX exporter isn't on this device yet and couldn't be downloaded. It downloads once (about 8 MB), so the " +
          "first ONNX export needs internet; \"Prepare for offline\" under Offline use fetches it ahead of time.",
      };
    }
    if (installed) {
      progress(id, "Converting the model to ONNX", 30);
      const { json, bufs } = readTuple(a.export_prepare(modelId) as PyProxyLike, 1);
      const cand = json as unknown as ExportCandidate;
      if (cand.ok && cand.inputs && cand.outputs && cand.parity) {
        progress(id, `Checking the ONNX file against Python on ${cand.parity.rows.length} held-out rows`, 60);
        try {
          const model = await loadOnnx(new Uint8Array(bufs[0]), cand.inputs, cand.outputs);
          const answer = await model.run(cand.parity.rows);
          await model.release();
          const p = cand.parity;
          status =
            cand.task === "regression"
              ? compareRegParity({ values: p.values ?? [], tolerance: p.tolerance ?? 0, roundsBefore: p.roundsBefore }, answer.values)
              : compareParity({ labels: p.labels ?? [], proba: p.proba ?? [], roundsBefore: p.roundsBefore }, answer.labels, answer.proba);
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          status = { ok: false, reason: `onnxruntime-web couldn't run the ONNX file (${msg.slice(0, 200)}).` };
        }
      } else {
        status = { ok: false, reason: cand.reason ?? "The ONNX conversion failed." };
      }
    }
    progress(id, "Packing the files", 85);
    const res = a.export_finish(modelId, JSON.stringify(status!), __BUILD_COMMIT__) as PyProxyLike;
    let names: string[];
    let onnx: ExportOnnx;
    const files: ExportFile[] = [];
    try {
      const head = JSON.parse(String(res.get(0))) as { names: string[]; onnx: ExportOnnx };
      names = head.names;
      onnx = head.onnx;
      names.forEach((name, i) => files.push({ name, bytes: new Uint8Array(ownBytes(res.get(i + 1) as PyProxyLike)) }));
    } finally {
      res.destroy();
    }
    const payload: ExportPayload = { modelId, files, onnx, ms: Math.round(performance.now() - t0) };
    const evt: Evt = { type: "result", id, payload };
    self.postMessage(evt, { transfer: files.map((f) => f.bytes.buffer as ArrayBuffer) });
  } catch (err) {
    const raw = err instanceof Error ? err.message : String(err);
    console.error(`[fathom worker] job ${id} failed`, err);
    post({ type: "error", id, message: shortPythonError(raw) });
  }
}

/**
 * M12 `matrices`: Python returns (json, then float32 bytes: Xtr, ytr, Xva per fold, then the final X and y).
 * The arrays are transferred, not copied.
 */
async function matricesJob(id: JobId, cvFolds: number, maxRows: number): Promise<void> {
  try {
    if (initPromise) await initPromise;
    if (!pyodide || !api) throw new Error("Python isn't ready yet. Wait for it to finish loading.");
    const res = api.matrices(cvFolds, maxRows) as PyProxyLike;
    let folds: number;
    try {
      folds = (JSON.parse(String(res.get(0))) as { folds: unknown[] }).folds.length;
    } catch (err) {
      res.destroy();
      throw err;
    }
    const { json, bufs } = readTuple(res, 3 * folds + 2);
    const head = json as unknown as Omit<MatricesPayload, "folds" | "final"> & { folds: { nTr: number; nVa: number }[]; final: { n: number } };
    const payload: MatricesPayload = {
      ...head,
      folds: head.folds.map((f, i) => ({ ...f, Xtr: f32(bufs[3 * i]), ytr: f32(bufs[3 * i + 1]), Xva: f32(bufs[3 * i + 2]) })),
      final: { n: head.final.n, X: f32(bufs[3 * folds]), y: f32(bufs[3 * folds + 1]) },
    };
    const evt: Evt = { type: "result", id, payload };
    self.postMessage(evt, { transfer: bufs });
  } catch (err) {
    const raw = err instanceof Error ? err.message : String(err);
    console.error(`[fathom worker] job ${id} failed`, err);
    post({ type: "error", id, message: shortPythonError(raw) });
  }
}

/** M12 `registerExternal`: one float32 buffer for Python (kernels, biases, fold predictions, final predictions). */
function registerExternalArgs(req: Extract<Req, { type: "registerExternal" }>): [string, Uint8Array] {
  const data = concatFloat32([...req.weights.kernels, ...req.weights.biases, ...req.foldPredictions, req.finalPredictions]);
  const head = { modelId: req.modelId, family: req.family, shapes: req.weights.shapes, finalRows: req.finalRows, fitSeconds: req.fitSeconds, params: req.params };
  return [JSON.stringify(head), new Uint8Array(data.buffer)];
}

const f32 = (b: ArrayBuffer) => new Float32Array(b);
const u8 = (b: ArrayBuffer) => new Uint8Array(b);
const PROJECT_ARRAYS = {
  classification: [["values", f32]],
  // M10b: the drawn rows' target values come as a second float32 array.
  regression: [["values", f32], ["target", f32]],
} as const;
const BOUNDARY_ARRAYS = {
  classification: [["cellClass", u8], ["cellConfidence", f32], ["pointPred", u8], ["pointCorrect", u8]],
  // M10b: predicted value per cell, and per displayed point its prediction and error.
  regression: [["cellValue", f32], ["pointPred", f32], ["pointError", f32]],
} as const;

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
      void runJob(req.id, (a) => a.load_csv(req.csvText, req.targetColumn, req.seed, req.task ?? "classification"));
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
    case "exportOnnx":
      void exportJob(req.id, req.modelId);
      return;
    case "matrices":
      void matricesJob(req.id, req.cvFolds, req.maxRows);
      return;
    case "registerExternal":
      void runJob(req.id, (a) => a.register_external(...registerExternalArgs(req)));
      return;
    default: {
      const unknown = req as { id?: string; type?: string };
      post({ type: "error", id: String(unknown.id ?? ""), message: `"${String(unknown.type)}" is not implemented.` });
    }
  }
};
