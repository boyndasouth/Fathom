# Fathom

> Don't just trust your model. Fathom it.

Fathom is a machine-learning workbench for tables that runs entirely in your browser. Drop in a CSV, and Fathom checks it for common mistakes, trains and compares several scikit-learn models, and lets you look inside them in 3D: where each model draws its lines, which rows it gets wrong and why, and how its settings change the score. Python runs on your own computer (Pyodide in a Web Worker); your data is never uploaded. After one visit it also works offline.

**Live:** https://fathom.shiwin-dev.workers.dev/ (no account, nothing to install; Chrome or Edge on a laptop is enough)

## What it does

1. **Load a table:** a CSV, a ZIP with one CSV inside, or one of three built-in sample datasets. DuckDB-WASM reads and profiles it: types, missing values, distinct values. Files over about 100 MB or 300,000 rows get a one-click, seeded 50,000-row sample.
2. **Pre-flight checks.** Before training, Fathom looks for a column that gives away the answer (leakage), duplicate rows, ID-like columns, rare classes, and test rows that also appear in training. It also shows what it will do to each column: fill missing values, scale numbers, one-hot encode categories, split dates into year, month and weekday. It suggests; it doesn't change your data.
3. **Train and compare.** Logistic regression, a decision tree, gradient boosting and a random forest (plus nearest neighbours and a support vector machine, both off by default because they are slow on big data), next to a "most common class" baseline. The support vector machine (RBF kernel) learns from at most 5,000 rows and says so. Models are scored with stratified cross-validation and ranked by F1 (macro), within a time budget. A seeded, stratified 20% of rows is held out and never used for fitting. Models that score far better on rows they have seen are flagged as possibly memorising, and a score that looks too good after a leakage warning is flagged too.
4. **Explore in 3D.** Every row is a dot, in a PCA view or a UMAP view. Three tabs share the view: your data, the model's boundaries, and its mistakes. Turn on the decision boundaries, and wrong predictions glow. Click one to open the **error explorer**: its most similar training rows, what pushed the prediction, and the confusion table.
5. **Tune.** A hyperparameter terrain: a grid of two settings, each scored with cross-validation, drawn as a surface that grows while it runs. The tuned model can join the leaderboard.
6. **Take it with you.** Download a model as a ZIP: the fitted pipeline (`model.pkl`), a standalone `score.py`, and an ONNX file when it passes a parity check against Python. **Test a row** in the page and see it as a ★ in the 3D view.

**Number targets (regression).** Pick a number column to predict (or switch "Treat as" to numbers) and every stage works for it: the checks look at the target's spread instead of rare classes; Ridge, tree, forest, gradient boosting and nearest-neighbour regressors (and a support vector machine, off by default) are ranked by cross-validated RMSE (with R² and MAE) against an "always guess the average" baseline; the 3D cloud is coloured on a colour-blind-safe scale with a range filter; a prediction surface replaces the decision boundaries, and the rows with the largest errors glow; the error explorer talks in the target's own units and adds a predicted-vs-actual chart; the terrain's height is R²; and the download writes a `prediction` column. The made-up "Greenhouse yield" sample tries it out.

The same CSV and the same seed always give the same results. The checks, the leaderboard, the 3D view and the terrain each show a short check code (under "Run details") you can compare between runs.

## Privacy

- Your CSV is read inside the browser tab and stays there. DuckDB and Python each get a copy in memory, in this tab's workers. Nothing is sent to a server and nothing about your data is stored, so reopening the app means loading the file again.
- The site is static files. The only downloads are the app itself and its runtime (Python, scikit-learn, the table engine, onnxruntime), all served from the same site.
- The service worker caches only those files (the two sample datasets are part of the app), never a file you load.

## Architecture

```mermaid
flowchart LR
  csv[/"Your CSV (stays in the tab)"/] --> ui
  subgraph tab["Browser tab"]
    ui["Main thread: React UI, 3D scenes (three.js, React Three Fiber), test-a-row (onnxruntime-web)"]
    db["DuckDB-WASM worker: read, profile, sample"]
    py["Python worker: Pyodide, pandas, scikit-learn; checks, training, boundaries, tuning, export"]
    um["UMAP worker: display-only layout"]
    ui <--> db
    ui <--> py
    ui <--> um
  end
  site[("Static site on Cloudflare: app, Pyodide, DuckDB, onnxruntime files")] --> sw["Service worker: offline caches"]
  sw --> tab
```

- **Two engines, one view of the data.** DuckDB profiles the file quickly, and pandas inside Pyodide trains on it. Both use the same words for "missing": pandas' default list, pinned by a test. Files that aren't comma-separated reach Python through DuckDB's comma export, so both engines see the same table.
- **Python never blocks the page.** Every Python call goes through one worker with a small typed message protocol (`src/worker/protocol.ts`). Its progress messages drive the loading screen and the progress bars.
- **Offline.** The service worker (`src/sw.ts`, Workbox) precaches the app shell (about 2 MB). The Python runtime, DuckDB and onnxruntime go into versioned caches filled on first use.

## How the 3D views work

- **PCA view (used for boundaries).** Your columns, after preprocessing, are squeezed into three directions with PCA. Each axis label says how much of the spread between rows it keeps.
- **UMAP view (display only).** A layout that keeps similar rows close together. It often separates groups better, but it can't be mapped back to your columns, so boundaries are never drawn on it. It shows at most 10,000 points.
- **Decision boundaries are approximate.** Fathom asks the model about points on a 3D grid in the PCA view and maps each point back to your columns with the inverse PCA transform; the columns the squeeze leaves out get typical values. The app shows how often the picture agrees with the real model on your rows ("This picture agrees with the real model on N% of points"). The glowing wrong points are exact: they come from the real model run on each whole row.

## Run locally (Windows, macOS, Linux)

Needs Node 22 (see `.nvmrc`). Nothing needs native compilation.

```sh
npm install
npm run dev          # http://localhost:5173/  (fetches the runtime first; developer spike page: /spike.html)
npx vitest run       # TypeScript unit tests
npm run lint         # oxlint
npm run fixtures     # regenerate seeded test files (tests/fixtures; large ones go to tests/fixtures/generated)
npm run build && npm run preview   # production build on http://localhost:4173/ (the service worker is off in dev)
```

Python tests (desktop Python 3.12 with scikit-learn 1.8, pandas 3.0 and pytest): `python -m pytest python/tests`.

**The Python runtime and table engine are served from this site.** `npm run dev` and `npm run build` first run `npm run runtime`:

- `scripts/fetch-pyodide.mjs` downloads the pinned Pyodide (version in `src/worker/pyodideVersion.ts`) and every wheel Fathom needs, checks each file's SHA-256, and writes them to `public/pyodide/<version>/` (22 files, about 46 MB). The wheels are numpy, pandas, scipy and scikit-learn, plus the ONNX exporter's: micropip, packaging, protobuf, ml-dtypes and typing-extensions from Pyodide, and onnx and skl2onnx from PyPI. It needs internet the first time; later runs reuse the files.
- `scripts/copy-duckdb.mjs` copies DuckDB-WASM from `node_modules` into `public/duckdb/<version>/`. Its `.wasm` files (36–41 MB) are over the 25 MiB per-file hosting limit, so they are stored as parts of at most 20 MiB and joined in the browser.

Both folders are git-ignored. `scripts/check-dist.mjs` fails the build if any file in `dist/` is over 25 MiB or there are more than 16,000 files (80% of the 20,000 limit).

Developer switches (dev server only):
- `?fps=1`: frame counter
- `?nowebgl=1`: the 2D fallback
- `?fail=wasm|python|oom|offline|duckdb|csv|quota`: force an error message
- `?parity=1`: compare ONNX with Python in test-a-row
- `?searchBudget=5`: a tiny time budget

## Deploy (Cloudflare Workers static assets, free plan)

The repository is connected to Cloudflare Workers Builds:

- **Build command:** `npm run build`. It needs outbound HTTPS during the build: it downloads Pyodide from jsDelivr and two wheels from PyPI, all checked by SHA-256.
- **Output directory:** `dist`. The Node version comes from `.nvmrc`.
- `public/_headers` sets `Cache-Control: no-cache` on the page, `sw.js` and the manifest, and a year's `immutable` caching on `/assets/`, `/pyodide/` and `/duckdb/`.
- The page footer shows the short commit hash of the build (from `WORKERS_CI_COMMIT_SHA` on Cloudflare, otherwise `git`), so you can check that the live site matches `main`.

## Spike and measurement results

Measured on the target laptop (Intel Core i5-1155G7, Intel Iris Xe, 11.7 GB RAM, Windows 11). Details, methods and dates: [docs/spikes.md](docs/spikes.md).

| Question | Result |
|---|---|
| Can scikit-learn run in the browser? (SPIKE B) | Yes: scikit-learn 1.8, pandas 3.0, numpy and scipy in Pyodide 314.0.8. |
| How long until Python is ready? (SPIKE C) | 18–21 s on a first visit on a good connection; a median of 28.8 s on a slower day. Most of it is CPU time (`import sklearn` alone takes 8–9 s), so later visits that load from the device still take 15–26 s. |
| How slow is training? | A 100-tree random forest on 50,000 rows takes 23–30 s, single-threaded. Hence the time budget and the 50,000-row sample. |
| Can models be exported to ONNX in the browser? (SPIKE A) | Yes, every model family, each checked row by row against Python in onnxruntime-web. The exception is gradient boosting on data with date columns: 32-bit rounding changes its answers by up to 0.014, so it ships with the Python scorer only. |
| Do pickles made in the browser work on a desktop? | Yes for every family, after one fix: nearest neighbours' KD-tree is rebuilt on load, because 32-bit WebAssembly and 64-bit Python store it differently. |
| Is 3D smooth on integrated graphics? | 45–60 fps while turning 20,000 points with boundaries; 0 fps when idle (drawn on demand). UMAP is capped at 10,000 points, because laying out 20,000 took over 40 s. |
| Do the boundaries match the real model? | Partly: 56–66% agreement in the tests, because PCA keeps only 25–65% of the spread. The app always shows this number. |

## Limitations

- **One target per model:** classification with 2 to 20 classes, or regression on one number column. No multi-output, quantile or interval predictions.
- **Regression:** Fathom doesn't transform the target (no log-transform), so a very skewed target is predicted as it is, and the checks only suggest a log. The 3D prediction surface is an approximation like the boundaries (it lands in the same band as the real model on 31–48% of points on the test files without a leak, and says so; six bands means 17% would be chance). Gradient boosting usually gets no ONNX file, because 32-bit rounding moves its predictions beyond the tolerance.
- **The first visit downloads about 90 MB** and takes 20–30 s before training can start. The page is usable while it loads.
- **Memory and speed:** everything runs single-threaded in one browser tab. Very large files need the 50,000-row sample, and nearest neighbours' boundary on 20,000 rows takes about 20 s.
- **The 3D boundaries are an approximation**, and the UMAP view is display only (see above).
- **"Why this prediction"** is exact for logistic regression and approximate for the other models (it swaps one value at a time for a typical one).
- **Support vector machines** learn from at most 5,000 rows (2,000 when tuning), because their training time grows with the square of the rows. Their probabilities come from an extra calibration step (Platt scaling), so on a few rows the predicted class isn't the most probable one; the app counts those rows. Their exported files contain training rows (the support vectors).
- **The neural network (experimental, opt-in)** trains in TensorFlow.js in its own worker, on your CPU (WebAssembly), on at most 10,000 rows, with fixed settings (two layers of 64 and 32, 40 epochs) and no tuning. Everything after training (boundaries, explanations, export, test-a-row) uses a scikit-learn copy with the same weights, checked to match; the app shows how closely. Its results repeat exactly in Edge and Chrome; other browsers were not tested and may give slightly different numbers.
- **CSV files** need one header row. A malformed file is refused, with the line to fix, rather than guessed. Numbers with decimal commas (for example `1,5` in a semicolon file) are read as text.
- **ONNX:** gradient boosting with date columns gets no ONNX file. Rows where a random forest's top two classes tie exactly are skipped in the class check. The Python scorer is always included.
- **Tested in** Edge and Chrome on Windows (desktop). Firefox, Safari and phones were not tested.
- **Offline storage** can be cleared by the browser when the disk is full; the app then needs internet once more.

## Future work

Found while building:
- A server fallback for files too big for a browser tab (a SPEC stretch goal). It would be optional and clearly labelled, because the data would leave the device.
- Reading numbers with decimal commas.
- ONNX export for gradient boosting with date columns.
- Testing in Firefox, Safari and on tablets.
- More neural network options (other sizes, tuning, a GPU backend). A small TF.js network came back as an experimental opt-in family, like support vector machines.

Deliberately out of scope for this version: images, text, audio, time series, clustering, anomaly detection, accounts, server-side storage, Kaggle API integration, a Chrome extension, an LLM-based "goal compiler", and paid services.

## What I learned

- **Python in the browser is CPU-bound at start-up, not download-bound.** Caching the files barely changes the wait (`import sklearn` takes 8–9 s), so an honest loading screen with real stages mattered more than shaving bytes.
- **"Same answer" across runtimes is harder than it looks.** ONNX rounds inputs to 32-bit before the trees, which flips splits that sit exactly on a threshold. A strict parity rule (every row, probabilities within 1e-4) caught it, and an exact-tie exception keeps the rule fair.
- **Pickles are not as portable as they seem.** A KD-tree built in 32-bit WebAssembly refuses to load in 64-bit Python; rebuilding it from the stored rows fixed it.
- **Two engines must agree on the data.** DuckDB and pandas disagreed on what "missing" means and on delimiters, and DuckDB quietly guessed its way through malformed files. A test now pins one list of missing-value words, and the file's shape is checked before DuckDB reads it.
- **Small HTTP details break offline apps.** A `Vary: Origin` header made cached files miss when offline, until cache lookups ignored it.
- **Measure before optimising.** UMAP's async loop waited about 11 ms per step on Windows timers; a plain loop gave the same result 3.5× faster.

## Credits and licenses

- **Sample data:**
  - Palmer Penguins (Horst, Hill & Gorman 2020; Gorman, Williams & Fraser 2014), CC0 1.0.
  - Breast Cancer Wisconsin (Diagnostic) (Wolberg, Mangasarian, Street & Street 1993; UCI Machine Learning Repository), CC BY 4.0.
  - Sources, citations and the changes made: [public/samples/LICENSES.md](public/samples/LICENSES.md).
  - The Titanic-style test file is synthetic, generated by `scripts/make-fixtures.ts`.
- **Built with:** Pyodide, scikit-learn, pandas, NumPy, SciPy, DuckDB-WASM, onnxruntime-web, skl2onnx, React, three.js, React Three Fiber and drei, UMAP-js, zustand, fflate, Vite and Workbox, each under its own license.
- [SPEC.md](SPEC.md) is the plan; [docs/manual-check.md](docs/manual-check.md) is the step-by-step manual test; [docs/demo-plan.md](docs/demo-plan.md) is the plan for the demo GIFs and video.
