// Self-hosted Pyodide (M7b). Run before `vite build` (and `vite` dev): `node scripts/fetch-pyodide.mjs`.
//
// Downloads the pinned Pyodide core files and every wheel Fathom needs (numpy, pandas, scipy,
// scikit-learn and the ONNX exporter's, dependencies included, resolved from pyodide-lock.json) into
// public/pyodide/<version>/, checks each file's SHA-256, and writes fathom-files.json (the list the app
// uses for its offline status). Files already there with the right hash are kept, so a second run is
// quick and works offline. Plain Node 22+ (global fetch); no native dependencies.
//
// Sources: Pyodide files from jsDelivr (cdn.jsdelivr.net/pyodide/v<version>/full/), the two exporter
// wheels that are not part of Pyodide (onnx, skl2onnx) from PyPI. Nothing is uploaded.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { CORE_FILES, downloadPlan, EXTRA_WHEELS, limitProblems } from "./runtime-files.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

/** The version pinned in src/worker/pyodideVersion.ts (the single source of truth). */
export function pinnedVersion(source = readFileSync(join(ROOT, "src/worker/pyodideVersion.ts"), "utf8")) {
  const m = /export const PYODIDE_VERSION = "([^"]+)"/.exec(source);
  if (!m) throw new Error("Couldn't find PYODIDE_VERSION in src/worker/pyodideVersion.ts.");
  return m[1];
}

const sha256 = (buf) => createHash("sha256").update(buf).digest("hex");

async function download(url, attempts = 4) {
  let last;
  for (let i = 1; i <= attempts; i++) {
    try {
      const res = await fetch(url, { redirect: "follow" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return Buffer.from(await res.arrayBuffer());
    } catch (err) {
      last = err;
      if (i < attempts) await new Promise((r) => setTimeout(r, 1000 * i));
    }
  }
  throw new Error(`Couldn't download ${url}: ${last instanceof Error ? last.message : last}`);
}

/** Keep the file if it is there with the right hash; otherwise download, check and write it. */
async function ensureFile(dir, entry, baseUrl) {
  const path = join(dir, entry.file_name);
  if (existsSync(path)) {
    const have = readFileSync(path);
    if (!entry.sha256 || sha256(have) === entry.sha256) return { bytes: have.length, fetched: false };
  }
  const buf = await download(entry.url ?? `${baseUrl}${entry.file_name}`);
  if (entry.sha256 && sha256(buf) !== entry.sha256) {
    throw new Error(`${entry.file_name}: SHA-256 doesn't match (expected ${entry.sha256}, got ${sha256(buf)}).`);
  }
  writeFileSync(`${path}.tmp`, buf);
  renameSync(`${path}.tmp`, path);
  return { bytes: buf.length, fetched: true };
}

async function pool(items, size, fn) {
  const out = new Array(items.length);
  let next = 0;
  await Promise.all(
    Array.from({ length: size }, async () => {
      while (next < items.length) {
        const i = next++;
        out[i] = await fn(items[i]);
      }
    }),
  );
  return out;
}

export async function main() {
  const t0 = Date.now();
  const version = pinnedVersion();
  const baseUrl = `https://cdn.jsdelivr.net/pyodide/v${version}/full/`;
  const top = join(ROOT, "public", "pyodide");
  const dir = join(top, version);
  mkdirSync(dir, { recursive: true });

  // Other versions' folders are left over from an upgrade: remove them so they aren't deployed.
  for (const name of readdirSync(top)) if (name !== version) rmSync(join(top, name), { recursive: true, force: true });

  // The lock file first (its hash is pinned), then everything it says we need.
  const lockEntry = CORE_FILES[version]?.find((f) => f.file_name === "pyodide-lock.json");
  if (!lockEntry) throw new Error(`No pinned hashes for Pyodide ${version}. Add them to CORE_FILES in scripts/runtime-files.mjs.`);
  await ensureFile(dir, lockEntry, baseUrl);
  const lock = JSON.parse(readFileSync(join(dir, "pyodide-lock.json"), "utf8"));
  const plan = downloadPlan(lock, version);

  const results = await pool(plan, 6, (e) => ensureFile(dir, e, baseUrl));
  const files = plan.map((e, i) => ({ file_name: e.file_name, bytes: results[i].bytes, group: e.group }));
  const fetched = results.filter((r) => r.fetched).length;

  // Anything else in the folder (an older wheel) isn't needed: remove it.
  const keep = new Set([...files.map((f) => f.file_name), "fathom-files.json"]);
  for (const name of readdirSync(dir)) if (!keep.has(name)) rmSync(join(dir, name), { force: true });

  const manifest = {
    version,
    note: "Written by scripts/fetch-pyodide.mjs. The app reads it to tell whether Python is cached for offline use.",
    files,
    // micropip installs these from our own site, in this order (pyodide.worker.ts).
    exporterWheels: EXTRA_WHEELS.map((w) => w.file_name),
  };
  writeFileSync(join(dir, "fathom-files.json"), `${JSON.stringify(manifest, null, 2)}\n`);

  const sizes = readdirSync(dir).map((name) => ({ path: `public/pyodide/${version}/${name}`, bytes: statSync(join(dir, name)).size }));
  const problems = limitProblems(sizes);
  if (problems.length) throw new Error(`Self-hosted Pyodide breaks the hosting limits:\n- ${problems.join("\n- ")}`);
  const total = sizes.reduce((s, f) => s + f.bytes, 0);
  const biggest = sizes.reduce((a, b) => (b.bytes > a.bytes ? b : a));
  console.log(
    `[fetch-pyodide] Pyodide ${version}: ${sizes.length} files, ${(total / 2 ** 20).toFixed(1)} MiB ` +
      `(largest ${biggest.path.split("/").at(-1)}, ${(biggest.bytes / 2 ** 20).toFixed(1)} MiB); ` +
      `${fetched} downloaded, ${plan.length - fetched} already there; ${((Date.now() - t0) / 1000).toFixed(1)} s.`,
  );
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  main().catch((err) => {
    console.error(`[fetch-pyodide] ${err instanceof Error ? err.message : err}`);
    process.exit(1);
  });
}
