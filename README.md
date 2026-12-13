# Fathom

> Don't just trust your model. Fathom it.

Fathom is an offline, browser-based AutoML tool for tabular data. You drop in a CSV and Fathom trains scikit-learn models on your own device, using Python running in the browser (Pyodide in a Web Worker). It then explains the models with interactive 3D scenes. Your data never leaves your machine. **Status:** milestone M5 (profile and pre-flight checks, a model leaderboard, a 3D data cloud, and each model's decision boundaries in 3D). See [SPEC.md](SPEC.md) for the plan and [docs/spikes.md](docs/spikes.md) for the measured spike results.

### About the decision boundaries

The boundaries are an approximation. Fathom squeezes your columns down to three directions (PCA), asks the model about points on a grid in that 3D space, and maps each grid point back to your columns with the inverse PCA transform. Columns the squeeze leaves out get typical values, so the picture can disagree with the real model. The app always shows by how much: "This picture agrees with the real model on N% of points". The glowing "wrong" points are exact, though: they come from the model run on each whole row.

## Run locally (Windows, macOS, Linux)

```sh
npm install
npm run dev          # http://localhost:5173/  (developer spike page: /spike.html); fetches the runtime first
npx vitest run       # TypeScript unit tests
npm run fixtures     # regenerate seeded test files (tests/fixtures; large ones go to tests/fixtures/generated)
npm run build && npm run preview   # production build on http://localhost:4173/
```

Python tests (desktop Python, optional): `python -m pytest python/tests`.

**The Python runtime and table engine are served from this site** (M7b). `npm run dev` and `npm run build` first run `npm run runtime`:

- `scripts/fetch-pyodide.mjs` downloads the pinned Pyodide (version in `src/worker/pyodideVersion.ts`) and every wheel Fathom needs (numpy, pandas, scipy, scikit-learn, and the ONNX exporter's: micropip, packaging, protobuf, ml-dtypes, typing-extensions from Pyodide; onnx and skl2onnx from PyPI), checks each file's SHA-256, and writes them to `public/pyodide/<version>/` (22 files, about 46 MB). It needs internet the first time; later runs reuse the files.
- `scripts/copy-duckdb.mjs` copies DuckDB-WASM from `node_modules` into `public/duckdb/<version>/`. Its `.wasm` files (36–41 MB) are over the 25 MiB per-file hosting limit, so they are stored as parts of at most 20 MiB and joined in the browser.

Both folders are git-ignored. `scripts/check-dist.mjs` fails the build if any file in `dist/` is over 25 MiB or there are more than 16,000 files (80% of the 20,000 limit).

**Offline:** after one visit with internet, a service worker (`src/sw.ts`) keeps the app and the runtime on the device, so Fathom loads and trains without a connection. ONNX export needs its exporter cached too: one online export, or **Prepare for offline** under **Offline use**. Nothing you load into Fathom is uploaded or cached: your CSV is read in the browser and handed to DuckDB in memory. The onnxruntime `.wasm` (14 MB) is not part of the first-visit download: it goes into its own cache after Python is ready.

**Sample data:** two small public datasets ship in `public/samples/` for people without a CSV to hand: Palmer Penguins (CC0 1.0) and Breast Cancer Wisconsin (Diagnostic) (CC BY 4.0). Sources, citations and the changes made are in [public/samples/LICENSES.md](public/samples/LICENSES.md).

## Deploy (Cloudflare Workers static assets, free plan)

**Live site:** https://fathom.shiwin-dev.workers.dev/ (check that its footer hash matches the latest commit on `main`).

The repository is connected to Cloudflare Workers Builds, with these settings:

- **Build command:** `npm run build` (needs outbound HTTPS during the build: it downloads Pyodide from jsDelivr and two wheels from PyPI)
- **Output directory:** `dist`
- The Node version comes from `.nvmrc`.
- `public/_headers` (copied to `dist/`) sets `Cache-Control: no-cache` on the page, `sw.js` and the manifest, and a year's `immutable` caching on `/assets/`, `/pyodide/` and `/duckdb/`.
- The page footer shows the short commit hash of the build (from `WORKERS_CI_COMMIT_SHA` or `CF_PAGES_COMMIT_SHA` on Cloudflare, otherwise `git`), so you can check that the live site matches `main`.
