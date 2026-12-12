// Self-hosted DuckDB-WASM (M7b). Run before `vite build` (and `vite` dev): `node scripts/copy-duckdb.mjs`.
//
// DuckDB's .wasm files (36-41 MB) are over the 25 MiB per-file limit of Cloudflare's free plan, so they
// are copied from node_modules (the exact installed version, checked by package-lock.json) into
// public/duckdb/<version>/ as parts of at most 20 MiB. src/data/duckdb.ts downloads the parts, joins
// them in memory and hands DuckDB the result. Only the two bundles a browser can pick without
// cross-origin isolation are copied: "eh" (WebAssembly exceptions, every current browser) and "mvp".
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { limitProblems, splitRanges } from "./runtime-files.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const PKG = join(ROOT, "node_modules", "@duckdb", "duckdb-wasm");
const BUNDLES = ["eh", "mvp"];

const sha256 = (buf) => createHash("sha256").update(buf).digest("hex");

function writeIfChanged(path, buf) {
  if (existsSync(path) && statSync(path).size === buf.length && sha256(readFileSync(path)) === sha256(buf)) return false;
  writeFileSync(path, buf);
  return true;
}

export function main() {
  const t0 = Date.now();
  const version = JSON.parse(readFileSync(join(PKG, "package.json"), "utf8")).version;
  const top = join(ROOT, "public", "duckdb");
  const dir = join(top, version);
  mkdirSync(dir, { recursive: true });
  for (const name of readdirSync(top)) if (name !== version) rmSync(join(top, name), { recursive: true, force: true });

  const keep = new Set(["fathom-files.json"]);
  const bundles = {};
  let written = 0;
  for (const b of BUNDLES) {
    const worker = `duckdb-browser-${b}.worker.js`;
    if (writeIfChanged(join(dir, worker), readFileSync(join(PKG, "dist", worker)))) written++;
    keep.add(worker);
    const wasm = readFileSync(join(PKG, "dist", `duckdb-${b}.wasm`));
    const parts = splitRanges(wasm.length).map(([start, end], i) => {
      const name = `duckdb-${b}.wasm.part${i}`;
      if (writeIfChanged(join(dir, name), wasm.subarray(start, end))) written++;
      keep.add(name);
      return name;
    });
    bundles[b] = { worker, parts, bytes: wasm.length, sha256: sha256(wasm) };
  }
  for (const name of readdirSync(dir)) if (!keep.has(name)) rmSync(join(dir, name), { force: true });

  const manifest = {
    version,
    note: "Written by scripts/copy-duckdb.mjs. src/data/duckdb.ts joins each bundle's parts back into one .wasm.",
    bundles,
  };
  writeFileSync(join(dir, "fathom-files.json"), `${JSON.stringify(manifest, null, 2)}\n`);

  const sizes = readdirSync(dir).map((name) => ({ path: `public/duckdb/${version}/${name}`, bytes: statSync(join(dir, name)).size }));
  const problems = limitProblems(sizes);
  if (problems.length) throw new Error(`Self-hosted DuckDB breaks the hosting limits:\n- ${problems.join("\n- ")}`);
  const total = sizes.reduce((s, f) => s + f.bytes, 0);
  console.log(
    `[copy-duckdb] DuckDB-WASM ${version}: ${sizes.length} files, ${(total / 2 ** 20).toFixed(1)} MiB; ` +
      `${written} written; ${((Date.now() - t0) / 1000).toFixed(1)} s.`,
  );
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  try {
    main();
  } catch (err) {
    console.error(`[copy-duckdb] ${err instanceof Error ? err.message : err}`);
    process.exit(1);
  }
}
