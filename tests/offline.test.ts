// M7b: offline use. Cache names and clean-up, the offline status, and the pure parts of the build
// scripts (lock-file resolution, hosting limits, splitting big files).
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { pinnedVersion } from "../scripts/fetch-pyodide.mjs";
import {
  CORE_FILES,
  downloadPlan,
  EXTRA_WHEELS,
  LIMITS,
  limitProblems,
  normName,
  resolveLockPackages,
  splitRanges,
  type Lock,
} from "../scripts/runtime-files.mjs";
import {
  duckdbCacheName,
  formatMB,
  neededFiles,
  offlineStatus,
  offlineStatusLines,
  ortCacheName,
  ORT_WASM_BYTES,
  pyodideCacheName,
  staleCaches,
  type DuckDbFiles,
  type PyodideFiles,
} from "../src/offline/cacheNames";
import { EXPORTER_PYPI_FALLBACK, PYODIDE_BASE, PYODIDE_VERSION } from "../src/worker/pyodideVersion";

describe("cache names and clean-up", () => {
  it("names one cache per runtime version", () => {
    expect(pyodideCacheName("314.0.8")).toBe("fathom-pyodide-314.0.8");
    expect(duckdbCacheName("1.33.1-dev57.0")).toBe("fathom-duckdb-1.33.1-dev57.0");
    expect(PYODIDE_BASE).toBe(`/pyodide/${PYODIDE_VERSION}/`);
  });

  it("deletes only Fathom's runtime caches of other versions", () => {
    const current = [pyodideCacheName("314.0.8"), duckdbCacheName("1.33.1"), ortCacheName("1.31.1")];
    const existing = [
      "fathom-pyodide-314.0.8",
      "fathom-pyodide-0.29.0",
      "fathom-duckdb-1.33.1",
      "fathom-duckdb-1.29.0",
      "fathom-ort-1.31.1",
      "fathom-ort-1.30.0",
      "workbox-precache-v2-https://example.org/",
      "someone-elses-cache",
    ];
    expect(staleCaches(existing, current)).toEqual(["fathom-pyodide-0.29.0", "fathom-duckdb-1.29.0", "fathom-ort-1.30.0"]);
    expect(ortCacheName("1.31.1")).toBe("fathom-ort-1.31.1");
    expect(staleCaches(current, current)).toEqual([]);
  });
});

const PY: PyodideFiles = {
  version: "314.0.8",
  files: [
    { file_name: "pyodide.mjs", bytes: 100, group: "python" },
    { file_name: "numpy.whl", bytes: 1000, group: "python" },
    { file_name: "onnx.whl", bytes: 500, group: "exporter" },
  ],
  exporterWheels: ["onnx.whl"],
};
const DUCK: DuckDbFiles = {
  version: "1.33.1",
  bundles: {
    eh: { worker: "eh.worker.js", parts: ["eh.wasm.part0", "eh.wasm.part1"], bytes: 3000, sha256: "x" },
    mvp: { worker: "mvp.worker.js", parts: ["mvp.wasm.part0"], bytes: 4000, sha256: "y" },
  },
};
const NEEDED = neededFiles(PY, "/pyodide/314.0.8/", "/pyodide/314.0.8/fathom-files.json", DUCK, "/duckdb/1.33.1/", "/duckdb/1.33.1/fathom-files.json", "eh", "/assets/ort-wasm-simd-threaded-abc.wasm");

describe("offline status", () => {
  it("lists the files offline use needs: Python's group, the picked DuckDB build, and the manifests", () => {
    expect(NEEDED.app).toEqual([
      "/pyodide/314.0.8/fathom-files.json",
      "/pyodide/314.0.8/pyodide.mjs",
      "/pyodide/314.0.8/numpy.whl",
      "/duckdb/1.33.1/fathom-files.json",
      "/duckdb/1.33.1/eh.worker.js",
      "/duckdb/1.33.1/eh.wasm.part0",
      "/duckdb/1.33.1/eh.wasm.part1",
    ]);
    // onnxruntime's .wasm belongs with the exporter: ONNX export and ONNX test-a-row need it.
    expect(NEEDED.exporter).toEqual(["/pyodide/314.0.8/onnx.whl", "/assets/ort-wasm-simd-threaded-abc.wasm"]);
    expect(NEEDED.appBytes).toBe(4100);
    expect(NEEDED.exporterBytes).toBe(500 + ORT_WASM_BYTES);
  });

  it("is not_cached until every app file is cached and the service worker is active", () => {
    const all = new Set([...NEEDED.app, ...NEEDED.exporter]);
    expect(offlineStatus(NEEDED, () => false, true)).toBe("not_cached");
    expect(offlineStatus(NEEDED, (p) => p !== "/duckdb/1.33.1/eh.wasm.part1", true)).toBe("not_cached");
    expect(offlineStatus(NEEDED, (p) => all.has(p), false)).toBe("not_cached");
    expect(offlineStatus({ ...NEEDED, app: [] }, () => true, true)).toBe("not_cached");
  });

  it("is python_cached without the exporter wheels, fully_cached with them", () => {
    expect(offlineStatus(NEEDED, (p) => NEEDED.app.includes(p), true)).toBe("python_cached");
    expect(offlineStatus(NEEDED, () => true, true)).toBe("fully_cached");
  });

  it("says plainly what works offline", () => {
    expect(offlineStatusLines("not_cached")).toEqual(["Not cached yet: keep this tab open until Python finishes loading once."]);
    expect(offlineStatusLines("python_cached")).toEqual([
      "Ready to work offline (Python cached).",
      "ONNX export needs one online export first. The Python scorer works offline.",
    ]);
    expect(offlineStatusLines("fully_cached")).toEqual(["Ready to work offline (Python cached, ONNX exporter too)."]);
    expect(formatMB(94_012_345)).toBe("94.0 MB");
    expect(formatMB(8_200_000)).toBe("8.2 MB");
    expect(formatMB(512_000)).toBe("512 kB");
    expect(formatMB(NaN)).toBe("unknown");
  });
});

// A small fake lock file in Pyodide's format.
const LOCK: Lock = {
  packages: {
    numpy: { name: "numpy", file_name: "numpy.whl", sha256: "n", depends: [] },
    pandas: { name: "pandas", file_name: "pandas.whl", sha256: "p", depends: ["numpy", "python-dateutil", "pytz"] },
    "python-dateutil": { name: "python-dateutil", file_name: "dateutil.whl", sha256: "d", depends: ["six"] },
    pytz: { name: "pytz", file_name: "pytz.whl", sha256: "z", depends: [] },
    six: { name: "six", file_name: "six.whl", sha256: "s", depends: [] },
    scipy: { name: "scipy", file_name: "scipy.whl", sha256: "c", depends: ["numpy"] },
    "scikit-learn": { name: "scikit-learn", file_name: "sklearn.whl", sha256: "k", depends: ["scipy", "joblib", "threadpoolctl"] },
    joblib: { name: "joblib", file_name: "joblib.whl", sha256: "j", depends: [] },
    threadpoolctl: { name: "threadpoolctl", file_name: "tpc.whl", sha256: "t", depends: [] },
    micropip: { name: "micropip", file_name: "micropip.whl", sha256: "m", depends: [] },
    packaging: { name: "packaging", file_name: "packaging.whl", sha256: "g", depends: [] },
    protobuf: { name: "protobuf", file_name: "protobuf.whl", sha256: "b", depends: [] },
    "typing-extensions": { name: "typing-extensions", file_name: "te.whl", sha256: "e", depends: [] },
    "ml-dtypes": { name: "ml-dtypes", file_name: "mld.whl", sha256: "l", depends: ["numpy"] },
  },
};

describe("the fetch script's lock-file resolution", () => {
  it("follows dependencies, once each, in a stable order", () => {
    const got = resolveLockPackages(LOCK, ["pandas"]).map((p) => p.name);
    expect(got).toEqual(["numpy", "pandas", "python-dateutil", "pytz", "six"]);
    expect(resolveLockPackages(LOCK, ["pandas", "numpy", "six"]).length).toBe(5);
  });

  it("matches names the way Pyodide does (case, - _ .)", () => {
    expect(normName("Scikit_Learn")).toBe("scikit-learn");
    expect(resolveLockPackages(LOCK, ["typing_extensions"]).map((p) => p.file_name)).toEqual(["te.whl"]);
  });

  it("fails on a package that isn't in the lock file, naming who needs it", () => {
    const broken: Lock = { packages: { a: { name: "a", file_name: "a.whl", depends: ["missing-dep"] } } };
    expect(() => resolveLockPackages(broken, ["a"])).toThrow('"missing-dep" (needed by a) is not in pyodide-lock.json.');
    expect(() => resolveLockPackages(LOCK, ["nope"])).toThrow('"nope" is not in pyodide-lock.json.');
  });

  it("plans core files, start-up packages, then the exporter's (no file twice)", () => {
    const plan = downloadPlan(LOCK, "314.0.8");
    const names = plan.map((e) => e.file_name);
    expect(new Set(names).size).toBe(names.length);
    expect(names.slice(0, 5)).toEqual(CORE_FILES["314.0.8"].map((f) => f.file_name));
    const python = plan.filter((e) => e.group === "python").map((e) => e.file_name);
    expect(python).toEqual(expect.arrayContaining(["numpy.whl", "pandas.whl", "scipy.whl", "sklearn.whl", "joblib.whl", "six.whl"]));
    const exporter = plan.filter((e) => e.group === "exporter");
    expect(exporter.map((e) => e.file_name)).toEqual(["micropip.whl", "mld.whl", "packaging.whl", "protobuf.whl", "te.whl", ...EXTRA_WHEELS.map((w) => w.file_name)]);
    // numpy is needed by both groups: listed once, under "python".
    expect(plan.filter((e) => e.file_name === "numpy.whl")).toEqual([{ file_name: "numpy.whl", sha256: "n", group: "python" }]);
    // Only the PyPI wheels carry their own URL; every entry has a hash to check.
    expect(plan.filter((e) => e.url).map((e) => e.file_name)).toEqual(EXTRA_WHEELS.map((w) => w.file_name));
    expect(plan.every((e) => typeof e.sha256 === "string" && e.sha256.length > 0)).toBe(true);
    expect(() => downloadPlan(LOCK, "0.0.1")).toThrow("No pinned core-file hashes for Pyodide 0.0.1");
  });

  it("reads the pinned version from pyodideVersion.ts, and every pin agrees", () => {
    expect(pinnedVersion()).toBe(PYODIDE_VERSION);
    expect(pinnedVersion('export const PYODIDE_VERSION = "1.2.3";')).toBe("1.2.3");
    expect(() => pinnedVersion("nothing here")).toThrow("Couldn't find PYODIDE_VERSION");
    expect(Object.keys(CORE_FILES)).toContain(PYODIDE_VERSION);
    // The self-hosted wheels, the PyPI fallback and export.py's list name the same versions.
    const pins = EXTRA_WHEELS.map((w) => `${w.name}==${w.version}`);
    expect(EXPORTER_PYPI_FALLBACK.filter((p) => p.includes("=="))).toEqual(pins);
    const exportPy = readFileSync("python/fathom/export.py", "utf8");
    for (const p of pins) expect(exportPy).toContain(`"${p}"`);
    for (const w of EXTRA_WHEELS) expect(w.url.endsWith(`/${w.file_name}`)).toBe(true);
  });
});

describe("hosting limits", () => {
  const MiB = 2 ** 20;
  it("flags any file over 25 MiB", () => {
    expect(limitProblems([{ path: "a.wasm", bytes: 25 * MiB }])).toEqual([]);
    expect(limitProblems([{ path: "duckdb-eh.wasm", bytes: 35_913_747 }])).toEqual(["duckdb-eh.wasm is 34.3 MiB; the limit is 25 MiB per file."]);
  });

  it("flags a file count near the limit", () => {
    const files = (n: number) => Array.from({ length: n }, (_, i) => ({ path: `f${i}`, bytes: 1 }));
    expect(limitProblems(files(16_000))).toEqual([]);
    expect(limitProblems(files(16_001))).toEqual(["16001 files is near the limit of 20000 files (more than 80%)."]);
    expect(limitProblems(files(3), { maxFileBytes: 10, maxFiles: 3 }, 0.5)).toHaveLength(1);
    expect(LIMITS).toEqual({ maxFileBytes: 25 * MiB, maxFiles: 20_000 });
  });

  it("splits big files into parts under the limit that cover every byte once", () => {
    const size = 41_325_187; // duckdb-mvp.wasm
    const parts = splitRanges(size);
    expect(parts.length).toBe(2);
    expect(parts[0]).toEqual([0, 20 * MiB]);
    expect(parts.at(-1)![1]).toBe(size);
    for (let i = 1; i < parts.length; i++) expect(parts[i][0]).toBe(parts[i - 1][1]);
    expect(parts.every(([a, b]) => b - a <= 20 * MiB && b > a)).toBe(true);
    expect(splitRanges(10, 4)).toEqual([[0, 4], [4, 8], [8, 10]]);
    expect(splitRanges(0)).toEqual([]);
  });
});

describe("onnxruntime's .wasm route", () => {
  it("matches only the hashed onnxruntime file Vite emits", async () => {
    const { ORT_WASM_PATH, ORT_VERSION } = await import("../src/data/ortVersion");
    expect(ORT_WASM_PATH.test("/assets/ort-wasm-simd-threaded-qh98TCA_.wasm")).toBe(true);
    expect(ORT_WASM_PATH.test("/assets/ort-wasm-simd-threaded-qh98TCA_.wasm.map")).toBe(false);
    expect(ORT_WASM_PATH.test("/pyodide/314.0.8/pyodide.asm.wasm")).toBe(false);
    const pkg = JSON.parse(readFileSync("package.json", "utf8")) as { dependencies: Record<string, string> };
    expect(pkg.dependencies["onnxruntime-web"]).toBe(ORT_VERSION);
  });
});
