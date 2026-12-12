// Pure helpers for the self-hosted runtime files (M7b): which Pyodide wheels to fetch, the per-file and
// file-count limits of the free Cloudflare plan, and how big files are split into parts.
// No I/O here, so tests/offline.test.ts can test them; scripts/fetch-pyodide.mjs and
// scripts/copy-duckdb.mjs do the downloading and writing.

/**
 * Cloudflare Workers static assets, free plan (checked 2026-12-12,
 * https://developers.cloudflare.com/workers/platform/limits/): 25 MiB per file, 20,000 files per version.
 */
export const LIMITS = { maxFileBytes: 25 * 1024 * 1024, maxFiles: 20_000 };
/** Fail when the build uses more than this share of the file-count limit ("near the limit"). */
export const FILE_COUNT_SHARE = 0.8;
/** Big files are cut into parts of at most this size (well under the 25 MiB limit). */
export const PART_BYTES = 20 * 1024 * 1024;

/** Pyodide packages Fathom loads at start-up (pyodide.worker.ts PACKAGES). */
export const PYTHON_PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn"];
/** Pyodide packages the ONNX exporter needs, besides the two PyPI wheels below. */
export const EXPORTER_LOCK_PACKAGES = ["micropip", "packaging", "protobuf", "typing-extensions", "ml-dtypes"];

/**
 * The exporter wheels that are not in Pyodide's lock file: the exact files micropip took from PyPI in
 * M7a (docs/spikes.md). SHA-256 from PyPI's JSON API, checked 2026-12-12.
 */
export const EXTRA_WHEELS = [
  {
    name: "onnx",
    version: "1.23.2",
    file_name: "onnx-1.23.2-cp312-abi3-pyemscripten_2026_0_wasm32.whl",
    url: "https://files.pythonhosted.org/packages/ec/ef/0a69093ffa0b999747b373c75d07182a812722a0e595d21f763a8d406260/onnx-1.23.2-cp312-abi3-pyemscripten_2026_0_wasm32.whl",
    sha256: "e79e35e152d3095c6910ae81013bbc68679e32bfc0ca76f840968d4b6fdfb864",
    depends: ["numpy", "protobuf", "typing-extensions", "ml-dtypes"],
  },
  {
    name: "skl2onnx",
    version: "1.21.0",
    file_name: "skl2onnx-1.21.0-py3-none-any.whl",
    url: "https://files.pythonhosted.org/packages/53/83/7a860de64e6bf3d8220570886b3261ddb6f5da4c71b96b4b2562c4354cb6/skl2onnx-1.21.0-py3-none-any.whl",
    sha256: "7f2176b79aa0a8b9700cb5e39412df1b9fa485aeae027ea3ba904a41903202c3",
    depends: ["numpy", "onnx", "scikit-learn", "scipy"],
  },
];

/**
 * Pyodide's own files for the pinned version (the lock file gives no hash for these). SHA-256 checked
 * 2026-12-12: the npm package pyodide@314.0.8 and jsDelivr's /pyodide/v314.0.8/full/ give the same bytes.
 */
export const CORE_FILES = {
  "314.0.8": [
    { file_name: "pyodide.mjs", sha256: "1bb8cc14f9405aaa7cd4e00c12edd0a8539de9cc026618d6ee5a9663f367dc70" },
    { file_name: "pyodide.asm.mjs", sha256: "22514b8be6980e28a02c8b1d6387ce8dfe666fc4edf8d547cff5dce29ff4d972" },
    { file_name: "pyodide.asm.wasm", sha256: "e14d49ceca9b4a0e274ea918f3a898de2d3880b6e5573a6cfe1a2267ecc70329" },
    { file_name: "python_stdlib.zip", sha256: "2bd3394a145bfbbe5bbc9d9d6ab9136abbb986c6fef6c142b3a2962227aa5c28" },
    { file_name: "pyodide-lock.json", sha256: "5dc2fc119108bc148c7457dc86e7675b5c87e1cafd420b9c34c1eaef7b36c010" },
  ],
};

/** Lock-file keys are normalised names ("scikit-learn", "typing-extensions"). */
export function normName(name) {
  return String(name).toLowerCase().replace(/[-_.]+/g, "-");
}

/**
 * Every lock-file package needed for `names`, dependencies included, in a stable order (sorted by
 * name). Throws on a name that isn't in the lock file, so a typo or a version change fails the build.
 * @param {{ packages: Record<string, { name: string, file_name: string, sha256?: string, depends?: string[] }> }} lock
 * @param {string[]} names
 */
export function resolveLockPackages(lock, names) {
  const byName = new Map(Object.entries(lock.packages).map(([k, v]) => [normName(k), v]));
  const seen = new Map();
  const visit = (raw, from) => {
    const key = normName(raw);
    if (seen.has(key)) return;
    const pkg = byName.get(key);
    if (!pkg) throw new Error(`"${raw}"${from ? ` (needed by ${from})` : ""} is not in pyodide-lock.json.`);
    seen.set(key, pkg);
    for (const dep of pkg.depends ?? []) visit(dep, pkg.name);
  };
  for (const n of names) visit(n, "");
  return [...seen.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([, p]) => p);
}

/**
 * The full download plan: Pyodide's core files, the start-up packages and the exporter's packages.
 * Each entry: { file_name, sha256, group: "python" | "exporter", url? } (url only for PyPI wheels).
 * A file needed by both groups is listed once, under "python".
 */
export function downloadPlan(lock, version) {
  const core = CORE_FILES[version];
  if (!core) throw new Error(`No pinned core-file hashes for Pyodide ${version}. Add them to CORE_FILES.`);
  const python = resolveLockPackages(lock, PYTHON_PACKAGES);
  const pythonNames = new Set(python.map((p) => p.file_name));
  // The extra wheels' own dependencies must be in the lock file too (or be one of the extra wheels).
  const extraNames = new Set(EXTRA_WHEELS.map((w) => normName(w.name)));
  const extraDeps = EXTRA_WHEELS.flatMap((w) => w.depends).filter((d) => !extraNames.has(normName(d)));
  const exporter = resolveLockPackages(lock, [...EXPORTER_LOCK_PACKAGES, ...extraDeps]).filter((p) => !pythonNames.has(p.file_name));
  return [
    ...core.map((f) => ({ file_name: f.file_name, sha256: f.sha256, group: "python" })),
    ...python.map((p) => ({ file_name: p.file_name, sha256: p.sha256, group: "python" })),
    ...exporter.map((p) => ({ file_name: p.file_name, sha256: p.sha256, group: "exporter" })),
    ...EXTRA_WHEELS.map((w) => ({ file_name: w.file_name, sha256: w.sha256, group: "exporter", url: w.url })),
  ];
}

/**
 * Problems with a set of files against the hosting limits, in plain words (empty when fine).
 * @param {{ path: string, bytes: number }[]} files
 */
export function limitProblems(files, limits = LIMITS, share = FILE_COUNT_SHARE) {
  const out = [];
  for (const f of files) {
    if (f.bytes > limits.maxFileBytes) {
      out.push(`${f.path} is ${(f.bytes / 2 ** 20).toFixed(1)} MiB; the limit is ${(limits.maxFileBytes / 2 ** 20).toFixed(0)} MiB per file.`);
    }
  }
  if (files.length > limits.maxFiles * share) {
    out.push(`${files.length} files is near the limit of ${limits.maxFiles} files (more than ${Math.round(share * 100)}%).`);
  }
  return out;
}

/** Byte ranges [start, end) that cut `size` bytes into parts of at most `partBytes`. */
export function splitRanges(size, partBytes = PART_BYTES) {
  if (!(size > 0)) return [];
  const out = [];
  for (let start = 0; start < size; start += partBytes) out.push([start, Math.min(size, start + partBytes)]);
  return out;
}
