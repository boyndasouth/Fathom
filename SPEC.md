# SPEC.md: Fathom

> *"Don't just trust your model. Fathom it."*

**Status:** v1 plan. **Timebox:** one week. **Owner:** solo builder.

## 1. Summary

Fathom is an offline, browser-based AutoML tool for **tabular data** that explains model behavior in interactive 3D. A first-time ML engineer drops in a CSV, picks a target column, and Fathom checks the data for common beginner mistakes, trains and compares several models on their own device, and shows the data, decision boundaries, hyperparameter search, and prediction errors as explorable 3D scenes. The winning model exports to ONNX (subject to a spike).

**Why it stands out**
- Private: data never leaves the device, and hosting is free static files.
- Honest: pre-flight checks for leakage, duplicates, ID columns, and imbalance, which many AutoML tools skip.
- Visual: 3D scenes built on the user's own data, not toy datasets.
- Deliverable: an installable PWA anyone can open from a link.

**Audience:** first-time ML engineers and visual learners.

## 2. Scope

### In scope (v1)
- Input: CSV, or ZIP containing one CSV, dropped in the browser. Size guard with one-click subsampling.
- Tasks: **classification** (binary and multiclass). **Regression is a stretch**, planned as M10.
- Auto-preprocessing: missing-value imputation, categorical encoding, date feature extraction, with a per-column report.
- Pre-flight checks: target leakage, duplicate rows, ID-like columns, class imbalance, "too good to be true" scores.
- Model search with cross-validation across 3–4 families (up to 6–7 if time allows).
- 3D scenes: data cloud, decision boundaries, hyperparameter terrain, error explorer.
- Export: ONNX model and a test-a-row panel (subject to the ONNX spike).
- Installable PWA, deployed as static files on Cloudflare Workers (free plan).

### Out of scope (list as "Future work" in the README)
Images, text, audio, time series, clustering, anomaly detection, accounts, server-side storage, Kaggle API integration, Chrome extension, goal compiler (LLM-based), paid services.

## 3. Hard constraints

1. Tabular only.
2. All user-data processing happens in the browser. No uploads.
3. Free tier only.
4. Windows development; avoid dependencies that need native compilation.
5. Integrated graphics (Intel Iris Xe): 3D scene under about 20k points, instanced rendering, WebGL fallback. Do not run GPU-heavy training while rendering.
6. Deterministic: fixed seeds, same input gives same output.

## 4. Architecture

```
Main thread (React + R3F)                Web Worker (Pyodide)
-------------------------                --------------------
UI, state (zustand)        <-- messages -->   Python: pandas, numpy, scikit-learn
3D scenes (Three.js)                          preprocessing, checks, search, projections
DuckDB-WASM (profiling)                       ONNX export (SPIKE)
onnxruntime-web (inference test)
```

- The worker is wrapped with Comlink (or a typed `postMessage` protocol) so the UI never blocks.
- DuckDB-WASM handles fast CSV profiling and subsampling on the main thread or its own worker.
- Python source lives in `/python` as plain `.py` files, fetched and written into the Pyodide filesystem at startup so they can be unit-tested outside the browser with normal pytest.
- Projections: **UMAP-js for the display cloud** and **PCA (invertible) for decision boundaries**. The UI must label which view is which.

### Worker message protocol (use these names; do not invent new ones)

```ts
type JobId = string;

// Requests (main -> worker)
type Req =
  | { type: "init" }
  | { type: "loadCsv"; id: JobId; csvText: string; targetColumn: string; seed: number; task?: "classification" | "regression" } // task: M10
  | { type: "preflight"; id: JobId }
  | { type: "search"; id: JobId; models: ModelFamily[]; cvFolds: number; budgetSeconds: number; terrain?: { gridSize: number } } // terrain: M6b, one family
  | { type: "project"; id: JobId; method: "pca" | "umap"; dims: 3 }
  | { type: "boundary"; id: JobId; modelId: string; gridSize: number }
  | { type: "predictRow"; id: JobId; modelId: string; row: Record<string, unknown> }
  | { type: "exportOnnx"; id: JobId; modelId: string }
  | { type: "matrices"; id: JobId; cvFolds: number; maxRows: number } // M12
  | { type: "registerExternal"; id: JobId; modelId: "mlp_tfjs"; family: "mlp_tfjs"; weights: { kernels: Float32Array[]; biases: Float32Array[]; shapes: [number, number][] }; foldPredictions: Float32Array[]; finalPredictions: Float32Array; finalRows: number; fitSeconds: number; params: Record<string, number | string> }; // M12

// Events (worker -> main)
type Evt =
  | { type: "ready"; pyodideVersion: string; sklearnVersion: string }
  | { type: "progress"; id: JobId; stage: string; pct: number; partial?: unknown } // partial: e.g. one finished ModelResult during search
  | { type: "result"; id: JobId; payload: unknown }
  | { type: "error"; id: JobId; message: string };

type ModelFamily =
  | "logreg" | "tree" | "forest" | "gboost" | "knn" | "svm" | "mlp_tfjs";
```

### Suggested repo layout

```
fathom/
  CLAUDE.md
  SPEC.md
  README.md
  package.json
  vite.config.ts
  public/
    manifest.webmanifest
    samples/            # small sample CSVs with clear licenses
  python/
    fathom/
      preprocess.py
      preflight.py
      search.py
      project.py
      boundary.py
      export.py
      regression.py     # M10: target-bin split and folds, R²/RMSE/MAE, largest errors
      worker_api.py     # keeps data, target, seed, holdout split, preprocessor, fitted models between calls
    tests/              # pytest, runnable on desktop Python
  src/
    worker/
      pyodide.worker.ts
      protocol.ts       # also holds payload types (LoadCsvResult, PreflightPayload, SearchPayload, ...)
      client.ts         # owns the worker, watchdog/stall handling
      umap.worker.ts    # UMAP-js layout (seeded)
    data/
      duckdb.ts
      profile.ts
      cloud.ts          # cloud helpers, incl. rowForInstance
      boundary.ts       # pure boundary helpers
    state/
      store.ts
    scenes/
      DataCloud.tsx
      Boundaries.tsx
      useBoundaries.ts  # boundary state
      Terrain.tsx
      ErrorExplorer.tsx
      PipelineFlow.tsx  # optional
    ui/
      Dropzone.tsx
      TargetPicker.tsx
      PreflightPanel.tsx
      ExplorePanel.tsx  # hosts DataCloud, view toggle, row panel
      Leaderboard.tsx
      ExportPanel.tsx
      Tour.tsx
    App.tsx
  tests/                # vitest for TS logic
```

## 5. Milestones

Each milestone ends with a working, demo-able state. Ask Claude for the prompt for one milestone at a time. Day mapping is a guide.

### M0: Scaffold and spikes (Day 1, morning)
- Vite + React + TypeScript app, deployed to Cloudflare Workers static assets, free plan (empty shell is fine).
- Pyodide loads in a Web Worker; `ready` event shows the version; scikit-learn imports.
- **SPIKE A (ONNX):** test whether a scikit-learn model can be converted to ONNX inside Pyodide (for example with skl2onnx). Record the result. **Fallback:** export from the optional Modal path, or ship a downloadable standalone Python scorer instead of ONNX.
- **SPIKE B (packages):** list which of scikit-learn, xgboost, lightgbm are available in the Pyodide version used. Use only what is confirmed.
- **SPIKE C (perf):** measure cold-start time and memory on a 50k-row CSV on the builder's laptop.

**Acceptance:** app deploys; worker reports ready; spike results written to `docs/spikes.md`.

### M1: CSV ingest and profiling (Day 1)
- Dropzone accepts CSV or ZIP (unzip in browser). Size guard with warning above about 100 MB or a few hundred thousand rows, and one-click subsample.
- DuckDB-WASM profiles columns: type, missing %, unique count, min/max, sample values.
- Target column picker with a sensible default guess and task-type detection (classification vs regression).

**Acceptance:** dropping a Titanic-style CSV shows a column table in under about 2 seconds; subsampling works; target picker works.

### M2: Preprocessing and pre-flight checks (Day 2)
- `preprocess.py`: imputation, categorical encoding, date features; emits a per-column report of what was done.
- `preflight.py`: target leakage (features with near-perfect association to the target), duplicate rows, ID-like columns, class imbalance, train/test overlap. Each finding has a severity, plain-language explanation, and a suggested fix.
- Unit tests with planted problems (a leaky column, duplicated rows, an ID column).

**Acceptance:** all planted problems are flagged; clean datasets produce no false alarms on 2 sample files; pytest passes on desktop Python.

### M3: Model search and leaderboard (Day 2)
- `search.py`: stratified cross-validation across selected families with a time budget, streaming `progress` events.
- Leaderboard UI with per-model metrics (accuracy, F1, ROC-AUC where applicable), fit time, and an "overfit gap" warning (train vs CV score).
- "Too good to be true" warning when scores are suspiciously high.
- Seeded and deterministic.

**Acceptance:** leaderboard fills in live; same CSV and seed give the same ranking twice; UI stays responsive during search.

*As built (M3):* search runs on at most 10k training rows, with a `baseline` (most-frequent) row, ranked by CV macro F1. "Too good to be true" fires when CV F1 ≥ 0.99, or accuracy ≥ 0.99 while the baseline is below 0.90, or a preflight leakage finding plus holdout F1 at least 0.30 above the baseline. (Plain ROC-AUC or accuracy thresholds flagged clean data.) Folds drop to the smallest class count when needed, and the header shows the real number. `svm` and `mlp_tfjs` show as "failed" rows with a note. "Training time" = all folds + final fit. 50k sample on the Iris Xe laptop: about 21–25 s for 4 families.

### M4: 3D data cloud (Day 3)
- `project.py` for PCA; UMAP-js in its own worker for display. For `method: "umap"` the Python worker returns the preprocessed feature matrix, and UMAP-js (seeded) computes the 3D layout in the browser.
- `DataCloud.tsx`: instanced points colored by class, orbit controls, hover/click shows the row, legend, toggle for PCA vs UMAP labeled clearly.
- Cap at about 20k points (subsample beyond that, and say so).

**Acceptance:** 10k–20k points render smoothly on Iris Xe; clicking a point shows its row; labels are correct.

*As built (M4):* PCA cloud up to 20k points (59–60 fps on Iris Xe). UMAP is capped at 10k points (20k took 41–44 s) and uses umap-js's step loop, not `fitAsync`, which is slow on Windows timers. Axis labels are page text (drei `<Html>` crashed under React 19). There's a dev-only `?nowebgl=1` 2D fallback and a "cloud check code".

### M5: Decision boundaries (Day 4)
- `boundary.py`: evaluate a chosen model on a 3D grid in PCA space, mapping grid points back to feature space with the inverse PCA transform. (Note: this is an approximation; show that in the UI.) To make this possible, every final model and the PCA projection share one preprocessor, fitted once on the training split. Cross-validation still refits the preprocessor inside each fold. The UI reports the "agreement" between the 3D picture and the real model on the displayed points.
- `Boundaries.tsx`: toggleable boundary volume or surface per model; misclassified points glow; switching models animates the change.

**Acceptance:** switching between at least a tree and a logistic regression visibly changes the boundary; misclassified points are highlighted; approximation note is visible.

*As built (M5):* the grid covers the cloud's trimmed box (outer 0.5% per axis ignored) plus 5% padding. Boundaries are off until ticked. Regions mode is fixed at grid 20 (instance budget); Boundary mode allows up to 32. `ProjectPayload` carries a `projectionCode`; the pipeline step is named `est`; per-row predictions are cached per model. Agreement measured at 56–66% (Titanic, 50k sample), so the 3D boundary is a rough guide only. The footer shows the build commit (`WORKERS_CI_COMMIT_SHA` on Cloudflare).

### M6: Hyperparameter terrain and error explorer (Day 5)
Split into **M6a: error explorer** (never cut) and **M6b: terrain** (cut list #2). M6a reuses `predictRow` for one row's prediction, neighbours and explanation; an optional reserved key `__rowId` in `row` excludes that row from its own neighbours. Neighbours are found in the full preprocessed feature space, not in PCA, because PCA agreement is only about 60%.
- `Terrain.tsx`: 3D surface of score over two hyperparameters for one model family; trials appear live as the search runs.
- `ErrorExplorer.tsx`: click a wrong prediction to see its nearest neighbors and the top contributing features (use a simple, honest method such as permutation importance or per-feature contribution for linear models; label the method).

**Acceptance:** trials appear on the terrain during search; clicking an error shows neighbors and an explanation with the method named.

*As built (M6a):* `explain.py`. Per-row "why" uses the exact linear contribution for logistic regression, and a "replace with a typical value" swap (approximate) for the other families. Permutation importance on at most 2k holdout rows measures the accuracy drop. Neighbours (k=5) come from the training split in preprocessed space. Each done `ModelResult` carries `errors` (holdout confusion matrix plus up to 200 mistakes). The `predictRow` result also has `rowPca`, `rowValues` and `ms`. With `__rowId`, Python starts from the stored row and applies only the changed values. The panel is `src/ui/ErrorPanel.tsx`, shown from `DataCloud.tsx`. The first explanation per model takes 1–3.6 s, later ones under 0.1 s. Nearest-neighbours boundaries take about 22 s on the 50k sample in the browser.

*As built (M6b):* the terrain is `search` with a single family plus `terrain: { gridSize }`. Partials are `kind: "terrainStart"` (axes) and `kind: "trial"`; the final result is `kind: "terrain"`. It shows 6×6 trials on at most 5k rows with 3 folds; on the 50k sample all 36 finish in 14–68 s. "Tune a model" is a section under the leaderboard, and the tuned model is `<family>_tuned`. Finished searches carry a `runId`, and the results show a terrain check code. Known issues, fixed in M7a: tuning CV used the shared, fully fitted preprocessor, and the tuned forest used 30 trees against the default's 50.

### M7: Export, test-a-row, PWA (Day 6)
Split into **M7a: export and test-a-row** (cut list #5 covers only the ONNX test-a-row) and **M7b: offline PWA** (cut list #6). M7a: `exportOnnx` returns a bundle of files. `model.onnx` is included only when skl2onnx converts that model and its predictions match Python's; there's always a standalone Python scorer (`model.pkl`, `score.py`, `requirements.txt`, `metadata.json`, `README.md`). M7b: the service worker caches the app plus the Pyodide runtime and wheels (consider serving them from our own static assets to fix uneven jsDelivr loads).
- `export.py`: ONNX export if SPIKE A passed, otherwise the fallback.
- `ExportPanel.tsx`: download model; test-a-row form; run inference with onnxruntime-web and light up the new point in the cloud.
- Service worker caches the app and the Pyodide runtime so it works offline after first load. Installable manifest.

**Acceptance:** export, reload offline, predict a row successfully; install prompt works in Chrome or Edge.

*As built (M7a):* `export.py` and `ExportPanel.tsx`. The bundle always holds `model.pkl`, `score.py` (with `--check`, which re-scores up to 200 stored holdout rows), `requirements.txt`, `metadata.json`, the model card, and `fathom/preprocess.py` (needed to unpickle). kNN is saved without its search tree and rebuilt on load, because the tree is platform-specific; all 7 models load on desktop. ONNX takes dates as year/month/weekday inputs and keeps numbers 64-bit (custom converters for imputer and scaler). It ships only after a parity check in onnxruntime-web 1.31.1 (self-hosted, 14.2 MiB wasm) on up to 200 holdout rows. Gradient boosting with date inputs misses by 0.014, because the converter casts tree inputs to float32, so it ships without ONNX. The star marker shows in the PCA view only. Tie rule (M7b task 0): probabilities are compared strictly, but rows that are an exact tie are skipped for the label check and counted in the model card.

### M8: Polish and ship (Day 7)
- Guided camera tour through the scenes, plain-language explainers for each scene, 2 sample datasets (clear licenses only), loading screen with progress for the Pyodide download, error states.
- README with GIFs, architecture diagram, spike results, limitations, and Future work.
- 60-second demo video. Final deploy and a fresh-browser test.

**Acceptance:** a stranger can open the link and complete the flow without help; README is accurate and honest about limits.

### M9: Visual redesign, "the dive" (post-ship, added by the builder)
Added after M8b. Displaces no v1 feature; it risks the demo-ready state, so it is built on a branch and the README GIFs are re-recorded after it merges.
- **M9a (layout and tokens):** the page becomes one descent. Stages sit at depths (Surface → Checks → Models → Explore → Take it home), a depth gauge on the left shows progress and jumps between stages, and the background darkens with depth. Design tokens, self-hosted fonts (precached for offline use), restyled panels and buttons. No changes to the 3D scenes.
- **M9b (scenes):** a "Full-screen view" toggle opens the 3D cloud over the whole window, with the legend and toolbar floating on it (Esc closes); the cloud pulses once each time a model finishes training while it is open; a sonar ping reveals the points when the cloud first appears and when switching PCA/UMAP; the canvas background matches the theme. Effects are short, then the scene goes back to drawing only on change (cheap on Iris Xe); `prefers-reduced-motion` skips them.

**Acceptance:** the whole flow still works on both samples; tour steps still find their panels; "UMAP view (display only)" and "PCA view (used for boundaries)" labels stay visible; works offline after first load; no frame-rate drop in the 3D view.

### M10: Regression targets (stretch, post-ship, added by the builder)
Added after M9. It displaces no v1 feature. The open ship items (README GIFs, the 60-second video, the fresh-browser test, one real Kaggle-style CSV) are finished on `main` first. M10 touches almost every stage, so it's built on a branch (`m10-regression`) and merged only after both parts pass; README GIFs are re-recorded after the merge if the classification flow looks different. The other stretch goals (Modal fallback, `svm`, `mlp_tfjs`) stay in Future work.
- **Task type** comes from the target picker, which can now be overridden ("Treat as: categories / numbers"). `loadCsv` gets an optional `task: "classification" | "regression"` (default `"classification"`, so old calls behave the same). Family ids stay the same and map to regressors: `logreg` → `Ridge` (shown as "Linear regression"), `tree`, `forest`, `gboost` (`HistGradientBoostingRegressor`), `knn`. The baseline is `DummyRegressor("mean")`.
- **M10a (Surface, Checks, Models):** regression variants of the pre-flight checks; a holdout split and CV folds stratified on target quantile bins; metrics R², RMSE and MAE, ranked by CV RMSE; overfit gap on R²; a regression "too good to be true" rule; terrain height = CV R². The Explore and Take-it-home stages show "Regression support for this part is coming" instead of breaking.
- **M10b (Explore, Take it home):** a continuous colour scale in the cloud; a prediction surface instead of class regions; the largest errors glow; a residual-based error explorer; regression export (`score.py`, ONNX parity by tolerance); test-a-row shows a number; a regression sample dataset with a clear licence; tour and README updates.

**Acceptance:** a regression CSV goes through the whole flow with honest labels; classification behaves exactly as before (same check codes on both samples); works offline after first load; no frame-rate drop.

*As built (M10a, branch `m10-regression`):* `python/fathom/regression.py` holds the binned split (10 equal-count bins by rank, at least 10 rows each, fewer bins when rows are scarce), the binned row sample and folds, the scores and the largest-errors summary. Regression results and payloads carry `task: "regression"` (`SearchPayload.rankedBy: "rmse"`); classification payloads have no `task` field, so they and their check codes are byte-identical to `main` (pinned by `tests/fixtures/classification-baseline.json`). TypeScript types are unions: `RegModelResult`, `RegSearchPayload`, `RegTrialResult`, `RegTerrainPayload` next to the classification ones. The new check is `target_shape` (one value; far outliers beyond 3 × IQR over 1% of rows; |skew| > 2). Leakage thresholds stayed at the starting values (R² ≥ 0.95 or |ρ| ≥ 0.99 high, R² ≥ 0.90 warning): the strongest honest single feature measured R² 0.44 (50k `make_regression`). Python refuses `project`, `boundary`, `predictRow` and export for regression with the holding message, as a guard behind the UI. In the app's Pyodide (scikit-learn 1.8.0, pandas 3.0.2, run under Node), the 50k regression search took 25 s for 4 families.

*As built (M10b, branch `m10-regression`):* the holding panels, Python's refusals and `RegressionHolding.tsx` are gone; regression has the full tour with its own step texts and explainers. The cloud samples display rows evenly over target bins, colours by value on viridis (from 0.12, so the darkest end stays visible on the dark background) clipped at the 2nd–98th percentile, and has a colour bar, a range filter and a point count. The prediction surface predicts the inverse-PCA grid: "Bands" draws cells where the band (6 bands at the training target's sixths) changes, "Regions" colours every cell at low alpha; the worst 10% of absolute errors glow. Agreement is the share of points in the same band, plus the mean absolute difference (31–48% on diabetes, the 50k file and the greenhouse sample; 86% on the leak file). The error explorer gives the number and its percentile, neighbours' actual values, exact Ridge contributions (with `intercept`) or the swap, permutation importance by RMSE (`importanceLabel`), and a predicted-vs-actual canvas (`RegErrorSummary.scatter`, at most 2,000 holdout points). Export writes a `prediction` column; `score.py --check` uses 1e-6 × max(1, max|y|). ONNX ships when every prediction is within 1e-4 × the target's training standard deviation on up to 200 holdout rows. Tree regressors get a float32 cast before the trees (onnxruntime rejects a float64 TreeEnsembleRegressor output). The kNN regressor's last Cast is made float64 when skl2onnx casts it to float32 under a float64 output (any category or date column). Gradient boosting gets no ONNX (32-bit rounding moves its predictions by 0.4–4.3). The sample is `public/samples/greenhouse-yield.csv` from `scripts/make_greenhouse_sample.py` (seed 20261222, 5,000 rows, CC0, made up). `metadata.json` carries `task` for regression only, so classification bundles are unchanged.

### M11: Support vector machine family (stretch, added by the builder)
Stretch goal 3 ("more model families"), first item. It displaces nothing. The README GIFs, the 60-second video and the fresh-browser test are still open and come before shipping any stretch work to the live site. It's built on its own branch and stays off by default, so default runs (and their check codes) don't change.
- `svm` (already in `ModelFamily`) becomes a real family for both tasks. Classification: `SVC(kernel="rbf", probability=True)`. Regression: `SVR(kernel="rbf")`, with `epsilon` and `C` scaled to the training target (fixed rules, documented). It's labelled "Support vector machine (RBF)". It trains on at most 5,000 rows (2,000 for the terrain) and is marked slow, like kNN.
- It works everywhere the other families do: leaderboard, terrain (C × gamma), the 3D view, the surface, the error explorer (typical-value swap; no linear contributions), export (ONNX only when parity passes), and test-a-row.
- `mlp_tfjs` and the Modal fallback stay in Future work (M12 later took `mlp_tfjs` on).

**Acceptance:** `svm` trains, tunes, explains and exports for one classification and one regression dataset; default runs keep their check codes; SVM runs are deterministic; the row cap and the Platt-probability note are visible.

*As built (M11, branch `m11-svm`):* `SVM_MAX_ROWS = 5000` in `search.py` (`svm_rows`: seeded, stratified or target-binned); below the cap the SVM uses the search's own rows and folds. SVR's C and epsilon come from `svr_params` (Cherkassky–Ma) on each fold's training targets. SVM results carry `params.maxRows` and, for classification, `probaMismatch`. The terrain (`SVM_TERRAIN_MAX_ROWS = 2000`, probabilities off) uses C × gamma multipliers on "scale" (and, for regression, on the rule's C); the tuned model's params show the real values plus `gammaFactor` (`CFactor`). Export: SVR gets the float32 cast; SVC's probability Cast is made float64 when a category column is present. The greenhouse SVR misses ONNX parity (1.6e-4 against 1.4e-4) and ships the Python scorer. Default check codes are unchanged in the browser runtime (both classification samples, and the greenhouse sample, `88c2071c / 2ab8234f / fb758c0f`), and `tests/fixtures/regression-baseline.json` now pins regression like the classification fixture. Numbers: docs/spikes.md, M11.

### M12: Neural network in TensorFlow.js (`mlp_tfjs`, stretch, added by the builder)
Second item of stretch goal "more model families", and first on the cut list. It displaces nothing; it's opt-in, labelled experimental, built on its own branch, and can be dropped if its spike fails. The open ship items (GIFs, video, fresh-browser test) still come before stretch work goes live.
- **Spike D first:** TF.js on a CPU-only backend (`cpu` or `wasm`, single thread) in its own worker must give bit-identical weights for the same seed, and its predictions must match a scikit-learn copy of the same network. If either fails, stop and report; the fallback is scikit-learn's `MLPClassifier`/`MLPRegressor` in Pyodide under the same family id, labelled as such.
- **How it fits:** Python sends preprocessed, per-fold matrices to a new `tfjs.worker.ts`. TF.js trains a small dense network (ReLU hidden layers; one sigmoid unit for binary, softmax for multiclass, identity for regression with a standardised target). The trained weights go back to Python, which loads them into an equivalent scikit-learn `MLPClassifier`/`MLPRegressor` "shell". From there the leaderboard metrics, boundaries, explorer, export (ONNX/pickle) and test-a-row reuse the existing paths.
- **Protocol additions** (the only new names): `{ type: "matrices"; id; cvFolds; maxRows }` → per-fold and final matrices; `{ type: "registerExternal"; id; modelId; family: "mlp_tfjs"; weights; foldPredictions; fitSeconds; params }` → a normal `ModelResult`.
- Off by default; no terrain for `mlp_tfjs`; the Modal fallback stays in Future work.

**Acceptance:** with `mlp_tfjs` ticked, a neural-network row appears for one classification and one regression dataset, identical across two runs; TF.js and scikit-learn predictions match within tolerance and the UI says which engine made each number; default runs keep their check codes; offline still works.

*As built (M12, branch `m12-mlp`):* Spike D passed (docs/spikes.md, M12): backend `wasm` (SIMD, one thread), byte-identical twice and the same under Node as in Edge, about 3× faster than `cpu`; `cpu` is a lazy fallback where SIMD is missing (`params.backend` says which ran). TF.js 4.22.0, tfjs-core only (no `tfjs-layers`): a plain training loop with seeded Glorot starting weights and a seeded per-epoch shuffle (mulberry32), Dense 64 → 32, ReLU, L2 1e-4, Adam 1e-3, batch 64, 40 epochs, at most 10,000 rows (the search rows). `src/data/mlp.ts` (training, budget rule as search.py's), `src/worker/tfjs.worker.ts`, `src/worker/tfjsClient.ts`, `python/fathom/mlp_shell.py`. Two departures from the protocol line above: `registerExternal` also carries `finalPredictions` and `finalRows` (the final network's output on the first 500 search rows, so Python can measure `shellMaxDiff`), and its result is `{ result: ModelResult, tooGood }` so "too good to be true" is re-checked with the network included. The result carries `engine: "tfjs"` and `shellMaxDiff`; CV scores come from TF.js's fold networks, train and holdout scores from the shell (train = the final network on its own rows). A copy that misses the tolerance (1e-5 for probabilities, 1e-5 × target std for regression) makes the row "failed". Python's `search` never sees `mlp_tfjs` (the app leaves it out of the request), so default runs and their codes are unchanged. Precache gains the 425 KB SIMD `.wasm` and the 837 KB worker chunk (130 KB + 137 KB gzipped). `.gitattributes` keeps `public/samples/**` and `tests/fixtures/**` LF on every checkout.

### M13: Declutter (post-ship, added by the builder)
Makes the next action obvious on every stage; keeps "the dive". Displaces no v1 feature, but it pushes back the README GIFs and the 60-second video if they are still open: record them after M13a so they are recorded once. Front end only: no changes to Python, the worker protocol, results or check codes. Each part is built on its own branch. If behind, ship M13a and drop M13b.
- **M13a (quick wins):** seeds, check codes and timings move into a closed "Run details" row in each panel; a result summary sits above the leaderboard and above the findings; the engine status becomes a small pill that expands on stall or failure; folds, time budget and the opt-in models move under "Advanced settings"; repeated headings inside stages go.
- **M13b (structure):** a simpler leaderboard (rank, model, score bar, warnings) with "Show all metrics" and tappable column explanations; finished stages collapse to one line with "Change"; the 3D view comes first in Explore, with its controls in a side panel; Explore splits into "Your data", "Model's boundaries" and "Mistakes".

**Acceptance (M13a):** both classification samples and the greenhouse sample give the same check codes as `main`; warnings, errors, sampling notes, view labels and the boundary agreement stay visible without opening anything; the summary never presents a baseline win or a "too good to be true" result as a success; all 7 tour steps still find their panels; everything new works by keyboard and at 380 px wide.

**Acceptance (M13b):** the M13a checks still hold; no metric or explanation is lost, only moved; column explanations work by touch and keyboard; switching Explore tabs loses no loaded view, boundary or explanation.

*As built (M13a, branch `m13a-declutter`):* new `src/ui/RunDetails.tsx`, `EngineStatus.tsx`, `ResultSummary.tsx` and `summary.ts` (pure, tested in `tests/summary.test.ts`). The checks, leaderboard and cloud check codes match `main` on all three samples. The summary turns to a caution when the baseline wins, the test score is no better than the baseline's, the top model overfits, a score is missing, or the results look too good to be true. Two small additions: while loading on a first visit, "First visit downloads about 90 MB" stays visible next to the pill, and long names in menus no longer widen the page at 380 px. The large-file notice keeps its seed and sample check code in view, because it is a sampling note.

*As built (M13b, branch `m13b-declutter`, on top of M13a):* it also adds "Next: … ↓" buttons and the 3D-first Explore layout, which M13a did not build. Front end only; the checks, leaderboard, terrain and cloud codes match `main` on all three samples (greenhouse: terrain `fb758c0f`, cloud `359891db`, labelled in `tests/fixtures/regression-baseline.json`). The first stage shrinks when the user moves on ("Next" or "Check my data"), not when a file loads, because Fathom only guesses the target. Target warnings and the large-file warning stay under the line. A leaderboard row shows one badge; other earned badges are named in small text ("Also: …") and explained in the row's ⓘ, so none is hidden. The "Too good to be true?" badge marks the model the verdict names. The model tabs always use the PCA view. Boundary cubes are drawn on the "Model's boundaries" tab, glowing mistakes on both model tabs, neighbour lines on "Mistakes"; clicking a glowing dot opens "Mistakes". Helpers: `scoreBar`, `rowBadges`, `primaryBadge`, `tooGoodModelId` (`src/data/leaderboard.ts`), `src/ui/stageLines.ts`, `src/ui/exploreState.ts`, `src/ui/InfoTip.tsx`. There is no DOM test library in the repo, so page behaviour was checked by script in Edge and is in docs/manual-check.md (steps 37–48).

## 6. Cut list (drop in this order if behind)
1. TF.js neural net (`mlp_tfjs`).
2. Hyperparameter terrain.
3. Extra model families beyond 3–4.
4. Guided tour (keep short written explainers).
5. ONNX test-a-row (keep plain model download).
6. Offline caching (keep the deploy).

**Never cut:** pre-flight checks, leaderboard, 3D data cloud, decision boundaries, error explorer, README.

## 7. Risks

| Risk | Mitigation |
|---|---|
| Pyodide cold-start is slow or large | Loading screen, caching, measure in SPIKE C |
| ONNX export fails in Pyodide | Fallback in SPIKE A |
| GPU contention on integrated graphics | scikit-learn on CPU in the worker, small point counts, instancing |
| Memory limits in the browser | Size guard, subsampling, clear messaging |
| PCA boundary is only an approximation | Label it in the UI and README |
| UMAP vs PCA confuses beginners | Label each view, explain the difference in a tooltip |
| Scope creep | Follow the cut list; log new ideas in Future work |

## 8. Definition of done
- Deployed link works in a fresh Chrome or Edge profile.
- Flow works end to end on both sample datasets and on one real Kaggle-style CSV the builder downloads.
- All "Never cut" items present and verified.
- Spike results documented.
- README includes demo GIFs, limitations, and a short "what I learned" section.
