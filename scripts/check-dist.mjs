// After `vite build`: fail if any file in dist/ is over the hosting limit, or there are nearly too many
// files (Cloudflare Workers static assets, free plan: 25 MiB per file, 20,000 files).
import { readdirSync, statSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { LIMITS, limitProblems } from "./runtime-files.mjs";

const DIST = join(dirname(fileURLToPath(import.meta.url)), "..", "dist");

function walk(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((d) =>
    d.isDirectory() ? walk(join(dir, d.name)) : [{ path: relative(DIST, join(dir, d.name)).replaceAll("\\", "/"), bytes: statSync(join(dir, d.name)).size }],
  );
}

const files = walk(DIST);
const problems = limitProblems(files);
const total = files.reduce((s, f) => s + f.bytes, 0);
const biggest = files.reduce((a, b) => (b.bytes > a.bytes ? b : a));
if (problems.length) {
  console.error(`[check-dist] dist/ breaks the hosting limits:\n- ${problems.join("\n- ")}`);
  process.exit(1);
}
console.log(
  `[check-dist] dist/: ${files.length} files (limit ${LIMITS.maxFiles}), ${(total / 2 ** 20).toFixed(1)} MiB; ` +
    `largest ${biggest.path} at ${(biggest.bytes / 2 ** 20).toFixed(1)} MiB (limit ${LIMITS.maxFileBytes / 2 ** 20} MiB).`,
);
