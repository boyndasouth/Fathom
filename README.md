# Fathom

> Don't just trust your model. Fathom it.

Fathom is an offline, browser-based AutoML tool for tabular data. You drop in a CSV and Fathom trains scikit-learn models on your own device, using Python running in the browser (Pyodide in a Web Worker). It then explains the models with interactive 3D scenes. Your data never leaves your machine. **Status:** milestone M5 (profile and pre-flight checks, a model leaderboard, a 3D data cloud, and each model's decision boundaries in 3D). See [SPEC.md](SPEC.md) for the plan and [docs/spikes.md](docs/spikes.md) for the measured spike results.

### About the decision boundaries

The boundaries are an approximation. Fathom squeezes your columns down to three directions (PCA), asks the model about points on a grid in that 3D space, and maps each grid point back to your columns with the inverse PCA transform. Columns the squeeze leaves out get typical values, so the picture can disagree with the real model. The app always shows by how much: "This picture agrees with the real model on N% of points". The glowing "wrong" points are exact, though: they come from the model run on each whole row.

## Run locally (Windows, macOS, Linux)

```sh
npm install
npm run dev          # http://localhost:5173/  (developer spike page: /spike.html)
npx vitest run       # TypeScript unit tests
npm run fixtures     # regenerate seeded test files (tests/fixtures; large ones go to tests/fixtures/generated)
npm run build && npm run preview   # production build on http://localhost:4173/
```

Python tests (desktop Python, optional): `python -m pytest python/tests`.

Pyodide (about 20 MB with packages) and DuckDB-WASM (its `.wasm` files are 35–41 MB, too big for Cloudflare Pages' 25 MiB file limit) are downloaded from the jsDelivr CDN on first load. Nothing you load into Fathom is uploaded: your CSV is read in the browser and handed to DuckDB in memory.

## Deploy (Cloudflare Pages, free plan)

**Live site:** https://fathom.shiwin-dev.workers.dev/ (check that its footer hash matches the latest commit on `main`).

Connect the GitHub repository in Cloudflare Pages and use these settings:

- **Build command:** `npm run build`
- **Output directory:** `dist`
- The Node version comes from `.nvmrc`.
- The page footer shows the short commit hash of the build (from `WORKERS_CI_COMMIT_SHA` or `CF_PAGES_COMMIT_SHA` on Cloudflare, otherwise `git`), so you can check that the live site matches `main`.
