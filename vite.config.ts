/// <reference types="vitest/config" />
import { spawnSync } from "node:child_process";
import { resolve } from "node:path";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Windows + Vitest: when the working directory has a lower-case drive letter ("c:\Users\...",
// which is how some editors open a folder), Vitest starts its test workers from "c:\..." but
// resolves test files under "C:/...". Node then loads two copies of the runner and every file
// fails with "Cannot read properties of undefined (reading 'config')". Restart once from the
// upper-case path; the child sees "C:" and skips this block.
const upperDrive = (p: string) => p.replace(/^([a-z]):/, (_, d: string) => `${d.toUpperCase()}:`);
if (process.platform === "win32" && process.env.VITEST && /^[a-z]:/.test(process.cwd())) {
  const child = spawnSync(process.execPath, [...process.execArgv, ...process.argv.slice(1).map(upperDrive)], {
    cwd: upperDrive(process.cwd()),
    stdio: "inherit",
  });
  process.exit(child.status ?? 1);
}

/**
 * Short commit hash shown in the footer, so the live site can be matched to a commit on `main`.
 * Cloudflare Workers Builds sets WORKERS_CI_COMMIT_SHA (Pages: CF_PAGES_COMMIT_SHA); otherwise ask
 * git; "dev" when neither works (for example a copy without .git).
 */
function buildCommit(): string {
  const fromCi = process.env.WORKERS_CI_COMMIT_SHA || process.env.CF_PAGES_COMMIT_SHA;
  if (fromCi) return fromCi.slice(0, 7);
  const git = spawnSync("git", ["rev-parse", "--short=7", "HEAD"], { encoding: "utf8" });
  const hash = git.status === 0 ? git.stdout.trim() : "";
  return /^[0-9a-f]{7,}$/.test(hash) ? hash : "dev";
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  define: { __BUILD_COMMIT__: JSON.stringify(buildCommit()) },
  worker: { format: "es" },
  build: {
    rollupOptions: {
      input: {
        main: resolve(import.meta.dirname, "index.html"),
        // Developer-only spike page (M0). Reachable at /spike.html in dev and preview.
        spike: resolve(import.meta.dirname, "spike.html"),
      },
    },
  },
  test: {
    include: ["tests/**/*.test.ts"],
    environment: "node",
  },
});
