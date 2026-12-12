// DEV-ONLY spike worker for M0. It uses its own private messages and is not part
// of the production protocol in src/worker/protocol.ts.
import { PYODIDE_BASE } from "../worker/pyodideVersion";

const PYODIDE_INDEX_URL = new URL(PYODIDE_BASE, self.location.origin).href;
import { importPyodide, type PyodideInterface } from "../worker/pyodideTypes";
import { makeSyntheticCsv } from "./syntheticCsv";

export type SpikeMsg =
  | { kind: "log"; text: string }
  | { kind: "timing"; name: string; ms: number }
  | { kind: "info"; key: string; value: string }
  | { kind: "done"; results: SpikeResults }
  | { kind: "fatal"; message: string };

export interface PackageRow {
  name: string;
  inLockfile: boolean;
  lockVersion: string | null;
  importOk: boolean;
  importedVersion: string | null;
  note: string;
}

export interface SpikeResults {
  pyodideVersion: string;
  pythonVersion: string;
  workerStartedAt: number; // absolute ms (timeOrigin + now)
  timings: Record<string, number>;
  memory: Record<string, string>;
  packages: PackageRow[];
  onnx: { result: "PASS" | "FAIL"; steps: string[]; bytes: number | null };
  perfCheck: Record<string, string>;
}

const absNow = () => performance.timeOrigin + performance.now();
const send = (m: SpikeMsg) => self.postMessage(m);
const log = (text: string) => send({ kind: "log", text });
const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

async function timed<T>(timings: Record<string, number>, name: string, fn: () => Promise<T>): Promise<T> {
  const t0 = performance.now();
  const out = await fn();
  const ms = performance.now() - t0;
  timings[name] = ms;
  send({ kind: "timing", name, ms });
  return out;
}

function memorySnapshot(py: PyodideInterface | null): Record<string, string> {
  const out: Record<string, string> = {};
  const pm = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
  out["worker performance.memory usedJSHeapSize"] = pm ? `${(pm.usedJSHeapSize / 2 ** 20).toFixed(0)} MiB` : "not available in this worker";
  try {
    // Internal Pyodide API; best effort only.
    const heap = (py as unknown as { _module?: { HEAP8?: Int8Array } })?._module?.HEAP8;
    out["Pyodide WASM heap size"] = heap ? `${(heap.buffer.byteLength / 2 ** 20).toFixed(0)} MiB` : "not available";
  } catch {
    out["Pyodide WASM heap size"] = "not available";
  }
  return out;
}

async function run(): Promise<void> {
  const workerStartedAt = absNow();
  const timings: Record<string, number> = {};

  log("Loading Pyodide…");
  const py = await timed(timings, "pyodide_load", async () => {
    const mod = await importPyodide(PYODIDE_INDEX_URL);
    return mod.loadPyodide({ indexURL: PYODIDE_INDEX_URL });
  });
  timings["worker_start_to_pyodide_loaded"] = absNow() - workerStartedAt;
  const pythonVersion = String(py.runPython("import sys; sys.version.split()[0]"));

  log("Loading numpy, pandas, scikit-learn…");
  await timed(timings, "core_package_load", () => py.loadPackage(["numpy", "pandas", "scikit-learn"]));
  await timed(timings, "core_import", () => py.runPythonAsync("import numpy, pandas, sklearn"));

  // ---- SPIKE C: perf on a 50k-row CSV --------------------------------------
  log("SPIKE C: generating 50,000-row CSV (seed 42)…");
  const csv = await timed(timings, "csv_generate_js", async () => makeSyntheticCsv(50_000, 42));
  py.globals.set("csv_text", csv);
  const shape = await timed(timings, "pd_read_csv", () =>
    py.runPythonAsync(`
import io, pandas as pd
df = pd.read_csv(io.StringIO(csv_text))
del csv_text
f"{df.shape[0]} rows x {df.shape[1]} cols"`),
  );
  await py.runPythonAsync(`
X = pd.get_dummies(df.drop(columns=["target"]), dtype=float).to_numpy()
y = df["target"].to_numpy()`);
  log("SPIKE C: fitting LogisticRegression…");
  const lrAcc = await timed(timings, "fit_logreg", () =>
    py.runPythonAsync(`
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(max_iter=1000, random_state=42).fit(X, y)
f"{lr.score(X, y):.4f}"`),
  );
  log("SPIKE C: fitting RandomForest (100 trees)…");
  const rfAcc = await timed(timings, "fit_random_forest_100", () =>
    py.runPythonAsync(`
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1).fit(X, y)
f"{rf.score(X, y):.4f}"`),
  );
  const memory = memorySnapshot(py);
  const perfCheck = {
    "dataframe shape": String(shape),
    "X shape after one-hot": String(py.runPython("str(X.shape)")),
    "logreg train accuracy": String(lrAcc),
    "forest train accuracy": String(rfAcc),
  };

  // ---- SPIKE B: package availability ---------------------------------------
  log("SPIKE B: checking package availability…");
  const lock = (await (await fetch(`${PYODIDE_INDEX_URL}pyodide-lock.json`)).json()) as {
    packages: Record<string, { version: string }>;
  };
  const pkgs: Array<[string, string]> = [
    ["scikit-learn", "sklearn"], ["xgboost", "xgboost"], ["lightgbm", "lightgbm"],
    ["scipy", "scipy"], ["pandas", "pandas"], ["numpy", "numpy"],
  ];
  const packages: PackageRow[] = [];
  for (const [name, mod] of pkgs) {
    const entry = lock.packages[name];
    const row: PackageRow = { name, inLockfile: !!entry, lockVersion: entry?.version ?? null, importOk: false, importedVersion: null, note: "" };
    if (entry) {
      try {
        await timed(timings, `load_${name}`, () => py.loadPackage(name));
        row.importedVersion = String(await py.runPythonAsync(`import ${mod}\n${mod}.__version__`));
        row.importOk = true;
      } catch (e) {
        row.note = `import failed: ${errText(e).split("\n").slice(-3).join(" ")}`;
      }
    } else {
      row.note = "not in Pyodide package list";
    }
    packages.push(row);
  }
  // Smoke-test the boosting libraries with a tiny seeded fit.
  for (const [name, code] of [
    ["xgboost", "from xgboost import XGBClassifier\nXGBClassifier(n_estimators=10, random_state=42, n_jobs=1).fit(X[:2000], y[:2000]).score(X[:2000], y[:2000])"],
    ["lightgbm", "from lightgbm import LGBMClassifier\nLGBMClassifier(n_estimators=10, random_state=42, n_jobs=1, verbose=-1).fit(X[:2000], y[:2000]).score(X[:2000], y[:2000])"],
  ] as const) {
    const row = packages.find((p) => p.name === name);
    if (!row?.importOk) continue;
    try {
      const acc = await timed(timings, `tiny_fit_${name}`, () => py.runPythonAsync(code));
      row.note = `tiny fit OK (2k rows, acc ${Number(acc).toFixed(3)})`;
    } catch (e) {
      row.note = `tiny fit failed: ${errText(e).split("\n").slice(-2).join(" ")}`;
    }
  }

  // ---- SPIKE A: ONNX export --------------------------------------------------
  log("SPIKE A: trying micropip.install('skl2onnx')…");
  const steps: string[] = [];
  steps.push(`'onnx' in Pyodide package list: ${"onnx" in lock.packages ? "yes" : "no"}`);
  steps.push(`'skl2onnx' in Pyodide package list: ${"skl2onnx" in lock.packages ? "yes" : "no"}`);
  let onnxResult: "PASS" | "FAIL" = "FAIL";
  let bytes: number | null = null;
  try {
    await py.loadPackage("micropip");
    await timed(timings, "micropip_install_skl2onnx", () =>
      py.runPythonAsync(`import micropip\nawait micropip.install(["packaging", "skl2onnx"])`),
    );
    steps.push("micropip.install(['packaging', 'skl2onnx']): OK");
    const installed = await py.runPythonAsync(`
pkgs = micropip.list()
", ".join(f"{n} {pkgs[n].version} (from {pkgs[n].source})" for n in ["onnx", "skl2onnx", "protobuf", "packaging"] if n in pkgs)`);
    steps.push(`Installed: ${String(installed)}`);
    const size = await py.runPythonAsync(`
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from skl2onnx import to_onnx
import numpy as np
Xi, yi = load_iris(return_X_y=True)
m = LogisticRegression(max_iter=1000, random_state=42).fit(Xi, yi)
onx = to_onnx(m, Xi[:1].astype(np.float32))
import onnx
onnx.checker.check_model(onx)
len(onx.SerializeToString())`);
    bytes = Number(size);
    steps.push(`Converted seeded LogisticRegression on Iris: ${bytes} bytes; onnx.checker.check_model passed`);
    steps.push("Not verified here: running the .onnx file with onnxruntime-web (that is M7)");
    onnxResult = "PASS";
  } catch (e) {
    const lines = errText(e).trim().split("\n");
    steps.push(`FAILED: ${lines.slice(-3).join(" | ")}`);
  }

  send({
    kind: "done",
    results: {
      pyodideVersion: py.version,
      pythonVersion,
      workerStartedAt,
      timings,
      memory,
      packages,
      onnx: { result: onnxResult, steps, bytes },
      perfCheck,
    },
  });
}

self.onmessage = (e: MessageEvent<{ kind: "run" }>) => {
  if (e.data.kind === "run") run().catch((err) => send({ kind: "fatal", message: errText(err) }));
};
