# M0 spike results

How these were measured: the dev-only page `/spike.html` (source in `src/spikes/`), served by `npm run preview` and driven by **headless Chrome 158** with a fresh profile. For "cold", the HTTP cache was cleared first. "Warm" is a second run in the same browser session. To re-run: open `/spike.html` and follow the steps on the page.

- **Date:** 2026-12-11
- **Machine:** Intel Core i5-1155G7 (4 cores, 8 threads), Intel Iris Xe Graphics, 11.7 GB RAM, Windows 11
- **Browser:** Chrome 158 (headless). _Builder: re-run once in a normal Edge or Chrome window and add the Task Manager memory figure below._
- **Pyodide:** 314.0.8 (Python 3.14.2), from the jsDelivr CDN. Pinned in `src/worker/pyodideVersion.ts`.

## Summary

| Spike | Result | Decision |
|---|---|---|
| A: ONNX export in Pyodide | **PASS** (LogisticRegression only) | ONNX export may go ahead in M7, but M7 must re-test every model family it exports. Fallback stays the SPEC one: a downloadable standalone Python scorer. |
| B: packages | **PASS** | All model families except `mlp_tfjs` can run in Pyodide. Use sklearn `HistGradientBoostingClassifier` for `gboost`. xgboost and lightgbm work, but they are optional extras. |
| C: performance | **PARTIAL**: works, but slow | It takes about 18 s before Python is ready. Training a RandomForest on 50k rows takes 23–30 s. M3 needs a time budget and must train on a subsample. |

## SPIKE A: ONNX export inside Pyodide: PASS (with caveats)

- `onnx` and `skl2onnx` are **not** in Pyodide's own package list.
- `micropip.install(["packaging", "skl2onnx"])` works. Installed versions: **onnx 1.23.2** (WebAssembly wheel from PyPI), **skl2onnx 1.21.0** (PyPI), protobuf 7.34.1 and packaging 26.1 (both from Pyodide). Install time is 1.3–2.6 s.
- On the first attempt, without `packaging`, the conversion failed with a "please `micropip.install("packaging")`" error. `packaging` must be installed explicitly.
- A seeded `LogisticRegression` trained on Iris converts with `skl2onnx.to_onnx`. The output is **670 bytes** and passes `onnx.checker.check_model`.

**Caveats for M7:**
1. Only LogisticRegression was tested. Trees, forests, HistGradientBoosting, kNN and SVM still need checking. xgboost and lightgbm would also need `onnxmltools` (not tested).
2. The `.onnx` file has not been run with onnxruntime-web yet.
3. The install fetches wheels from PyPI. No user data is sent, but it needs the network. Offline mode (M7) must cache these wheels, or bundle them if each file is under 25 MiB.
4. Results depend on PyPI keeping a WebAssembly `onnx` wheel that matches this Pyodide version. Keep the Pyodide version pinned.

## SPIKE B: packages: PASS

| Package | In Pyodide list | Version | Import OK | Note |
|---|---|---|---|---|
| scikit-learn | yes | 1.8.0 | yes | |
| xgboost | yes | 2.1.4 | yes | tiny seeded fit OK (2k rows) |
| lightgbm | yes | 4.6.0 | yes | tiny seeded fit OK (2k rows) |
| scipy | yes | 1.18.0 | yes | |
| pandas | yes | 3.0.2 | yes | |
| numpy | yes | 2.4.6 | yes | |

**Allowed model families:**
- `logreg`, `tree`, `forest`, `knn` and `svm` use scikit-learn.
- `gboost` uses scikit-learn's `HistGradientBoostingClassifier`. It needs no extra download and keeps ONNX export to one converter.
- `mlp_tfjs` is TF.js, not Pyodide, so it is unaffected. It is still first on the cut list.

## SPIKE C: performance (50,000 rows × 14 columns, seed 42): PARTIAL

| Step | Run 1 cold | Run 1 warm | Run 2 cold | Run 2 warm |
|---|---|---|---|---|
| `new Worker()` → Pyodide loaded | 3.78 s | 2.18 s | 3.22 s | 2.54 s |
| loadPackage numpy, pandas, scikit-learn | 5.14 s | 3.35 s | 4.29 s | 4.31 s |
| `import numpy, pandas, sklearn` | 8.64 s | 7.76 s | 9.56 s | 8.26 s |
| Generate the CSV in JS | 0.19 s | 0.19 s | 0.18 s | 0.18 s |
| `pd.read_csv` | 0.18 s | 0.17 s | 0.18 s | 0.17 s |
| Fit LogisticRegression | 0.80 s | 0.83 s | 0.75 s | 0.70 s |
| Fit RandomForest (100 trees, n_jobs=1) | 30.19 s | 24.64 s | 22.98 s | 22.53 s |

Main app, fresh profile, until the "Python ready" line appears: **19.6 s** and **18.2 s** (two runs).

**Memory:**
- Pyodide WebAssembly heap after the RandomForest fit: **387 MiB**.
- `performance.memory` is not available inside the worker, and in headless Chrome the main-thread value is meaningless.
- Worker process memory from Edge/Chrome Task Manager (Shift+Esc): _builder to fill in_.

**Checks:** the data has 50000 rows × 14 columns, which becomes 25 features after one-hot encoding. LogisticRegression training accuracy is 0.716. RandomForest training accuracy is 1.000; it memorizes the training data, as expected.

**Findings:**
1. Startup is mostly CPU time, not download time. Cold and warm runs differ by only about 1–2 s, and `import sklearn` alone takes about 8–9 s. Offline caching (M7) will not make startup much faster. **M8 must show a loading screen with stages**; the worker already sends `progress` events for this.
2. Pandas and LogisticRegression are fast enough on 50k rows.
3. A 100-tree RandomForest on 50k rows takes **23–30 s**, single-threaded. With 5-fold cross-validation across 4 model families, a full search would take minutes. For M3:
   - run the search on a stratified subsample (for example 10k rows), then refit the winner;
   - set a default `budgetSeconds`;
   - use fewer trees during the search.

## M4 measurements: 3D data cloud (seed 42)

Measured on the builder's laptop with headless Chrome (new headless mode) on the real GPU: WebGL renderer `ANGLE (Intel, Intel(R) Iris(R) Xe Graphics, Direct3D11)`, driven over the DevTools protocol by a throwaway script, dev server, `?fps=1`. Window 1280 px wide, device pixel ratio 1. Frames per second are frames actually drawn while the view is dragged continuously; the display caps them at 60.

| Scene | Points | fps while orbiting | fps when idle |
|---|---|---|---|
| Titanic-style fixture, PCA view | 900 | 54–58 | 0 (on-demand rendering) |
| 400k file → 50k sample, PCA view | 20,000 | 59–60 | 0 |
| Same, UMAP view (capped) | 10,000 | 56–60 | 0 |

**UMAP-js layout time** (25 features, `nNeighbors` 15, `nComponents` 3, default epoch counts):

| Points | Node 24 (same V8 engine) | Browser worker |
|---|---|---|
| 900 | 2.2 s | 2.1 s |
| 10,000 | 17.0–17.7 s | 21.1 s |
| 20,000 | 40.6–44.1 s | not run (over the limit) |

**Decision:** 20k points take more than 30 s, so UMAP is capped at **10,000 points** (`UMAP_MAX_POINTS` in `src/data/cloud.ts`), and the UI says "UMAP shows 10,000 of N points". The PCA view still shows up to 20,000.

**Other findings:**
1. UMAP-js's `fitAsync` waits for a `setTimeout` after every epoch. On Windows that costs about 11 ms per epoch (900 points: 7.8 s with `fitAsync` vs 2.2 s with a plain `step()` loop). The UMAP worker therefore uses `initializeFit` + `step()`, which gives the same result. A dedicated worker never needs to yield; cancelling terminates it.
2. drei's `<Html>` labels crashed React 19 (`removeChild … not a child of this node`) when they unmounted on a PCA ↔ UMAP switch. The axis labels are now plain DOM elements, moved to the projected axis ends on each drawn frame.
3. Same CSV + seed → same cloud: two separate page loads gave identical cloud check codes (Titanic: PCA `07e5ed55`, UMAP `769cb67a`).
4. Python `project()` on the 50k sample (desktop Python): about 0.5 s for PCA and 1.1 s for the UMAP input. The PCA payload's JSON part (labels, splits, original values) is about 2.9 MB for 20,000 rows × 14 columns.
5. Budget-skip check (`?searchBudget=5`, 50k sample): the baseline finished, and logistic regression, decision tree and gradient boosting were skipped after their first fold, each with its note. Random forest was skipped before it started ("the time budget was used up").

## M5 measurements: decision boundaries (seed 42)

Same setup as M4 (headless Chrome on the Iris Xe, ANGLE D3D11, dev server, `?fps=1`, 1280 px, DPR 1). Boundary times are Python's own timing inside Pyodide (the `ms` field); "first" includes the exact predictions for every displayed row, which are then cached per model, so a later grid-size change only redoes the grid.

| Scene | Drawn | fps while orbiting | fps when idle |
|---|---|---|---|
| Titanic, logistic regression, Boundary 20³ | 900 points + halos + boundary cells | 54–57 | 0 |
| Titanic, Regions 20³ | 900 + 8,000 cells | 55–58 | 0 |
| 50k sample, logistic regression, Boundary 20³ | 20,000 points + 5,566 halos + boundary cells | 54–57 | 0 |
| 50k sample, decision tree, Boundary 20³ | 20,000 + halos + cells | 54–57 | 0 |
| 50k sample, random forest, Boundary 32³ | 20,000 + halos + cells | 53–57 | 0 |
| 50k sample, decision tree, Boundary 32³ | 20,000 + halos + cells | 53–57 | 0 |
| 50k sample, decision tree, Regions 20³ | 20,000 + 8,000 cells + halos | 51–56 | 0 |

**Boundary time in the browser (50k sample, 20,000 displayed rows):** first request at 20³: logistic regression 0.17 s, decision tree 0.24 s, gradient boosting 0.67 s, random forest 0.75 s, baseline 0.23 s. At 32³ (points cached): 0.02–0.36 s. Titanic: under 0.1 s for every model. Nearest neighbours is not in the default model set; on desktop Python it took 1.0 s (20³) and 1.5 s (32³) on the 20,000 rows.

**Agreement** (how often the 3D picture predicts what the real model predicts on the displayed rows): Titanic 56% (logistic regression) to 65% (decision tree); 50k sample 61% (tree) to 66% (logistic regression, gradient boosting); the baseline is always 100%. The PCA view keeps 65% (Titanic) and 25% (50k sample) of the spread, so a large share of what the models use is squeezed out; the UI shows the agreement next to the boundary.

**Shared preprocessor:** holdout scores did not change on Titanic (its search rows already are the whole training split) and changed by at most 0.0002 F1 on the 50k sample (nearest neighbours only), compared with M3/M4 on desktop Python. The PCA cloud check codes are unchanged (Titanic PCA `07e5ed55`).

**Hover vs click:** 15/15 points on Titanic and 40/40 on the 20k cloud (20 before training, 20 with boundaries on) showed the same row in the tooltip and in the pinned panel. The M4 mismatch was most likely a stale tooltip: the hover state kept an instance index after the positions under it changed (for example when the UMAP layout replaced the PCA view under a still mouse). A hover now remembers the positions it was picked on and is dropped when they change, and the tooltip and the click both map instance → row through `rowForInstance` (`src/data/cloud.ts`).

## M6a measurements: error explorer and M5 carry-overs (seed 42)

Same laptop and GPU (`ANGLE (Intel, Intel(R) Iris(R) Xe Graphics, Direct3D11)`), dev server, `?fps=1`, 1280 px window, DPR 1, driven over the DevTools protocol by a throwaway script. "Headed" = a normal, visible Edge window (brought to the front); "headless" = new headless mode. On-demand rendering means fps while orbiting equals the rate of drag events the script sends; the script sends them back to back, so 60 is the display cap.

**M5 carry-overs (50k sample, 20,000 displayed rows, in the browser):**

| Measurement | Result |
|---|---|
| Boundary with nearest neighbours, first request at 20³ (includes exact predictions for all 20,000 displayed rows) | **22.1 s** |
| Same model at 32³ (point predictions cached; the 32,768 grid cells alone) | 15.4 s |
| First grid-32 request, empty per-row cache: decision tree | 0.37 s |
| First grid-32 request, empty per-row cache: gradient boosting | 1.06 s |

Nearest neighbours is about 20× slower in Pyodide than the 1.0–1.5 s measured on desktop Python in M5 (single-threaded WebAssembly, brute-force distances to the 10,000 search rows). It is still not in the default model set; a user who adds it waits about 20 s for its boundary, with the "Asking … about N grid points" message on screen.

**fps, 50k sample (20,000 points), headed window:**

| Scene | fps while orbiting | idle |
|---|---|---|
| Plain PCA cloud | 59–61 | 0 |
| Logistic regression, Boundary 20³ + halos | 45–60 | 0 |
| Same + error explorer (5 lines, ghost points) | 59–61 | 0 |

Headless gave 59–61 for all three. Titanic (900 points), headless: 30–34 with an earlier version of the script that paused 8 ms between drag events (the cap was the script, not the GPU: the plain cloud gave the same 30–32).

**Explanation time (`predictRow`, Python's own timing inside Pyodide):**

| Data | First call for a model | Later rows, same model (cached) |
|---|---|---|
| Titanic, logistic regression | 1.16 s | 0.02–0.04 s |
| Titanic, random forest | 1.72 s | – |
| 50k sample, logistic regression | 1.0–2.9 s (three runs) | 0.02–0.06 s |
| 50k sample, random forest | 2.0–3.6 s (three runs) | – |

The first call builds the nearest-neighbour index over the training split (40,000 rows on the 50k sample) and runs permutation importance (≤ 2,000 held-out rows × 5 repeats × each column); both are cached. The rest of a call (neighbours, typical-value swaps, PCA positions) takes about 0.05 s.

**Checks:** the confusion matrix matches the leaderboard (Titanic, logistic regression: 84 + 55 of 180 held-out rows correct; the held-out mistake list has 18 + 23 = 41 rows). Clicking a glowing point opened the explorer for the same row the pinned row panel showed, with the same prediction, on Titanic and the 50k sample for logistic regression and the random forest. Agreement was below 70% in every run (Titanic 56–61%, 50k sample 60–67%), so the "rough guide" sentence showed each time.

**Fixed during the check:** the explorer's `open` callback was a new function on every render, so the 3D picker re-registered its pointer listeners whenever the hover tooltip changed; a re-registration between pointer-down and pointer-up would drop the click. It is now stable (`useCallback`).

**Housekeeping:** the leftover dev server on port 5277 (PID 39836, this repo's Vite) was stopped. Free space on C: was 0.1 GB at the start; with the builder's approval, seven stale `fathom-edge-*` browser profiles in `%TEMP%` (from the M4/M5 checks) were deleted and the npm cache was cleared, giving about 9–10 GB. Parts of those seven profiles could not be deleted because seven old headless Edge processes from the earlier checks still hold them open. All of this milestone's temporary files (`.tmp/`) were deleted.

## M6b measurements: hyperparameter terrain (seed 42)

Same laptop, headless Edge on the Iris Xe, dev server, default 90 s budget, 6 × 6 grid, 3-fold CV. Times are Python's own (`seconds` in the TerrainPayload), including the refit of the best settings.

| Data (terrain rows) | Family | Settings tried | Time | Tuned holdout F1 | Default holdout F1 |
|---|---|---|---|---|---|
| Titanic (720) | Decision tree | 36 of 36 | 4.1 s | 0.716 | 0.669 |
| Titanic (720) | Gradient boosting | 36 of 36 | 18.8 s | 0.760 | 0.681 |
| Titanic (720) | Random forest | 36 of 36 | 21.7 s | 0.760 | 0.732 |
| 50k sample (5,000) | Decision tree | 36 of 36 | 13.8 s | 0.656 | 0.648 |
| 50k sample (5,000) | Gradient boosting | 36 of 36 | 56.1 s | 0.705 | 0.703 |
| 50k sample (5,000) | Random forest | 36 of 36 | 67.8 s | 0.689 | 0.697 |

The tuned random forest on the 50k sample is slightly worse on held-out rows than the default one: the terrain fixes 30 trees (the default model has 50) and picks its settings on 5,000 rows. That is an honest result, and the leaderboard shows both.

**Live and responsive:** trials arrived one by one (tree on the 50k sample: 2 after 1.1 s, 26 after 9.9 s, 36 after 13.8 s; gradient boosting about one every 1.5 s). While tuning, a page round-trip from the test script took at most 110 ms (Python runs in the worker). Orbiting the finished terrain: 58–61 fps (50k sample), 60 fps (Titanic); 0 when idle.

**Same CSV, same seed:** two tree tunes on Titanic gave the same terrain check code (`61511b7a`).

**Budget skip:** with the dev override `?searchBudget=8`, gradient boosting on Titanic tried 14 settings and showed "22 settings not tried (time budget)"; only quads with four finished corners were drawn.

**Tuned model in the other scenes:** "Decision tree (tuned)" was added to the leaderboard, appeared in the 3D view's Model menu, drew its boundary (0.03 s Titanic, 0.18 s on the 50k sample), and clicking a glowing point explained it (first call 0.9 s Titanic, 2.0 s on the 50k sample).

## SPIKE A re-test (M7a): ONNX export of every family, as the full pipeline

- **Date:** 2026-12-12. Same laptop.
- **Desktop:** Python 3.12.4 venv, scikit-learn 1.8.0, skl2onnx 1.21.0, onnx 1.23.2, onnxruntime 1.32.0 (prebuilt wheels only). Tests: `python/tests/test_export.py`.
- **Browser:** Pyodide 314.0.8; skl2onnx 1.21.0 + onnx 1.23.2 + packaging installed with micropip on the first export; the parity check runs in **onnxruntime-web 1.31.1** inside the Python worker, on inputs built by the same TypeScript code the test-a-row form uses (`src/data/onnxFeeds.ts`). Driven in headless Edge on the dev server.
- **Data:** the Titanic-style fixture (900 rows, 180 held out) and the planted dataset with a date column (`python/tests/planted.py` `base()`, 2,000 rows, 200 held out). Seed 42. Every model is the full fitted pipeline (imputers, scaler, `OneHotEncoder(min_frequency=0.01)`, date parts, estimator).
- **Parity rule:** on the held-out rows (at most 200), the ONNX file must give the same class on **every** row and every probability within **1e-4**. ONNX ships only then.

**What it took to convert the full pipeline** (each step found by a failed attempt):
1. The pipeline's Python-only steps (`FunctionTransformer` wrappers and the date-parts step) can't be converted. `export.py` converts a **mirror** of the fitted pipeline built from the same fitted objects: one ONNX input per used column; each date column becomes three numeric inputs `<column>__year`, `__month`, `__weekday` that are worked out **before** the graph (the documented workaround), and `onnx_inputs.json` says so.
2. skl2onnx's string imputer needs a string "missing" marker: categories are sent as strings with `""` for missing.
3. With float32 inputs every family converted and the classes matched, but probabilities did not: random forest up to **0.04** off, gradient boosting **0.014** (fails the 1e-4 rule).
4. With float64 inputs, onnxruntime has no float64 kernel for ONNX's `Imputer`, so numeric imputation became IsNaN/Where; ONNX's `Scaler` multiplies by 1/std (one unit in the last place off often enough to flip a tree split), so scaling became Sub/Div, exactly what numpy does. skl2onnx then casts the joined features to float32 for the estimator, as sklearn's trees do too. After this, the forest matched to 2e-7.
5. **Not fixed:** gradient boosting (`HistGradientBoostingClassifier`) compares float64 values with float64 split points, but the estimator receives float32 features, so a value that sits exactly on a split point can go the other way. Keeping float64 into the trees would need skl2onnx's float64 tree output, which onnxruntime rejects (the converter declares float64 probabilities; the operator returns float32). That model ships without ONNX when its parity fails.

**Results** (size of `model.onnx`; desktop: largest probability difference in onnxruntime; browser: converted in Pyodide, checked in onnxruntime-web):

| Family | Titanic: converts | size | desktop | browser | Date dataset: converts | size | desktop | browser |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | yes | 2.7 KB | 8.2e-8 ✓ | ✓ | yes | 2.6 KB | 1.1e-7 ✓ | ✓ |
| Decision tree | yes | 7.0 KB | 4.2e-8 ✓ | ✓ | yes | 7.7 KB | 4.0e-8 ✓ | ✓ |
| Gradient boosting | yes | 205 KB | 8.3e-8 ✓ | ✓ | yes | 226 KB | **0.014 ✗** | **✗ 0.014** |
| Random forest | yes | 529 KB | 1.8e-7 ✓ | **✗ 1 tie** | yes | 462 KB | 1.9e-7 ✓ | **✗ 1 tie** |
| Nearest neighbours | yes | 34 KB | 2.8e-8 ✓ | ✓ | yes | 89 KB | 2.8e-8 ✓ | ✓ |
| Random forest (tuned) | yes | 15.6 KB | 8.8e-8 ✓ | ✓ | yes | 357 KB* | 1.8e-7 ✓ | **✗ 2 ties** |
| Baseline | yes | 3.0 KB | 0 ✓ | ✓ | yes | 2.9 KB | 0 ✓ | ✓ |

\* desktop tuned on a 4 × 4 grid in the test; the browser used the full 6 × 6 grid. The browser-made ONNX files have the same sizes as the desktop ones, and run in desktop onnxruntime with the same answers as Python (Titanic: 180/180 rows, ≤ 8.3e-8).

- **"✗ tie":** the forest's probabilities for that held-out row are exactly 0.5 / 0.5. sklearn picks the first class; onnxruntime-web's float32 sum tipped to the other one. The rule above is strict, so these forests ship **without** ONNX, and the reason says it was a tie. Desktop onnxruntime 1.32.0 broke the same ties like sklearn; the cause of the difference was not isolated. A 50-tree forest on a two-class problem hits exact ties often, so forests will often lack ONNX in the browser. **Builder decision:** keep the strict rule (current), or accept rows where Python's top two classes are tied within 1e-4 and say so in the status line.
- **Errors:** no family failed to convert. A model skl2onnx can't convert gives a one-line reason, e.g. "The ONNX converter (skl2onnx) has no converter for Odd." (pytest `test_a_failed_conversion_gives_a_readable_reason`).
- **Browser timing:** the first export takes 5.9–6.2 s (exporter download and install about 3 s, then conversion, check and packing); later exports 0.1–0.9 s each. Dates in the 200 parity rows were split by the TypeScript parser, so the browser ✓ on the date dataset also checks that it agrees with pandas.

**onnxruntime-web:** version **1.31.1** (latest on npm on 2026-12-12), pinned exactly in `package.json`, imported lazily from its WASM-only entry (`onnxruntime-web/wasm`), one thread (`numThreads = 1`). Vite copies `ort-wasm-simd-threaded.wasm` (**14,848,852 bytes = 14.2 MiB**, under the 25 MiB limit) into `dist/assets`, so it is served from our own site, not jsDelivr. The worker (parity) and the page (test-a-row) share that one file. Its other builds (asyncify, JSEP: about 28 MB) are not used and not emitted.

## Cross-platform pickle check (M7a)

Bundles downloaded from the browser (Pyodide = 32-bit WebAssembly, Python 3.14.2), unzipped, then `python score.py --check <training CSV>` on **64-bit desktop Windows Python 3.12.4** (scikit-learn 1.8.0, pandas 3.0.2, numpy 2.4.6, scipy 1.18.1). `--check` re-scores the held-out rows and compares with the predictions Fathom made in the browser.

| Family | First attempt | After the fix | Titanic (180 rows) | Date dataset (200 rows) |
|---|---|---|---|---|
| Baseline | loads | – | same, 0 | same, 0 |
| Logistic regression | loads | – | same, 2.2e-16 | same, 2.2e-16 |
| Decision tree | loads | – | same, 0 | same, 0 |
| Gradient boosting | loads | – | same, 1.1e-16 | same, 0 |
| Random forest (+ tuned) | loads | – | same, 0 | same, 0 |
| Nearest neighbours | **fails**: `ValueError: Buffer dtype mismatch, expected 'const intp_t' but got 'long'` in `KDTree.__setstate__` | loads | same, 0 | same, 0 |

Tree models load across platforms. Nearest neighbours' KD-tree stores index arrays sized for the platform that built it, and 64-bit Python refuses 32-bit ones. **Fix:** the exported `model.pkl` leaves the tree out (a plain `pickle.load` then gives a working brute-force model) and records which tree it had; `score.py` rebuilds the identical tree from the stored training rows (same rows and leaf size give the same tree), so predictions match the browser's exactly. The model card says this.

## M7a: M6b carry-overs (seed 42)

- **Tuning CV leakage fixed:** the terrain now clones and refits the preprocessor on each fold's training rows (once per fold, shared by every trial). pytest `test_terrain_cv_refits_the_preprocessor_inside_each_fold` fails on the M6b code.
- **Tuned forest:** tuned with 30 trees, refitted with 50 like the default forest; the leaderboard note says "Tuned with 30 trees, final model uses 50." Held-out F1, tuned vs default: Titanic **0.760 vs 0.732**, 50k sample **0.689 vs 0.697**. Both are the same as in M6b to three decimals: with the settings the terrain picks (shallow trees), 30 and 50 trees give the same held-out F1 here (checked on desktop: Titanic 0.760 with either).

**50k sample terrain, re-measured** (headless Edge, dev server, default 90 s budget, 6 × 6 grid, 3-fold CV; wall time from pressing Tune to the result, including the final refit):

| Family | Settings tried | M7a (two runs) | M6b | Tuned holdout F1 | Default holdout F1 |
|---|---|---|---|---|---|
| Decision tree | 36 of 36 | 12.7 s / 13.8 s | 13.8 s | 0.656 | 0.648 |
| Gradient boosting | 36 of 36 | 49.1 s / 52.9 s | 56.1 s | 0.705 | 0.703 |
| Random forest | 36 of 36 | 75.8 s / 79.0 s | 67.8 s | 0.689 | 0.697 |

Per-fold preprocessing costs only three extra preprocessor fits per tune. The forest is slower because its final refit now grows 50 trees instead of 30. (M6b's times were Python's own `seconds`; these are wall times, so they include a little page overhead.) The settings count is read from the panel ("Tried 36 of 36 settings") on the second run; both runs found the same best settings. Tuned and default F1 are from the first run.

## M7b: parity tie rule (M7a carry-over)

**Rule.** Probabilities are still compared on every held-out row (largest difference ≤ 1e-4). For the class check, a row is skipped only when it is an **exact tie in Python**: its top two probabilities are equal to within 1e-9. Those rows are counted in `ExportPayload.onnx.tiedRowsSkipped`, in `metadata.json`, in the status line ("…; 1 tied row skipped in the label check") and in the model card. Same rule in `export.py` (`parity_result`, `tied_rows`) and `onnxFeeds.ts` (`compareParity`, `tiedRows`); tests on both sides.

**Re-run of the cases that lost ONNX in M7a** (production build in headless Edge, onnxruntime-web 1.31.1, every model exported):

| Data | Model | M7a | M7b |
|---|---|---|---|
| Titanic (180 rows) | Random forest (default) | no ONNX (1 tie) | **ONNX**, 1 tied row skipped |
| Dated (200 rows) | Random forest (default) | no ONNX (1 tie) | **ONNX**, 1 tied row skipped |
| Dated (200 rows) | Random forest (tuned) | no ONNX (2 ties) | **ONNX**, 2 tied rows skipped |
| Titanic | Decision tree | ONNX | ONNX, 1 tied row skipped (the engines happened to agree in M7a) |
| Dated | Decision tree | ONNX | ONNX, 3 tied rows skipped |
| Dated | Gradient boosting | no ONNX (0.014) | no ONNX, plain reason (below) |

Every other model on both datasets: ONNX, no ties.

**Gradient boosting with dates** stays a no-ONNX case. The reason now reads: "The ONNX format rounds numbers to 32-bit before the trees, which changed this model's predictions by up to 0.014. The Python scorer is exact." (For models without trees it says "before the model".)

**Known issue (not chased):** on exact-tie rows, the browser's onnxruntime-web sometimes picks the other class while desktop onnxruntime 1.32.0 agrees with scikit-learn. The likely cause is float32 summation order in the tree ensemble, but it hasn't been isolated. The tie rule makes it harmless: on those rows either class is a correct answer.

## M7b: self-hosted runtime and offline use

**Self-hosted files** (`npm run runtime`, before `vite build`):

| Folder | Files | Size | Largest |
|---|---|---|---|
| `/pyodide/314.0.8/` | 22 (5 core files, 9 start-up wheels, 7 exporter wheels, `fathom-files.json`) | 46.1 MiB | scipy wheel, 13.4 MiB |
| `/duckdb/1.33.1-dev57.0/` | 7 (eh and mvp workers, each `.wasm` in two parts of ≤ 20 MiB, `fathom-files.json`) | 75.2 MiB | `duckdb-eh.wasm.part0`, 20.0 MiB |
| all of `dist/` | 53 | 137.3 MiB | 20.0 MiB (limit 25 MiB; file count limit 20,000) |

- Every Pyodide wheel's SHA-256 matches `pyodide-lock.json`. The core files and the lock file are pinned in `scripts/runtime-files.mjs`; the npm package `pyodide@314.0.8` and jsDelivr give the same bytes. onnx 1.23.2 (`cp312-abi3-pyemscripten_2026_0_wasm32`) and skl2onnx 1.21.0 come from PyPI, pinned by SHA-256.
- A browser downloads about 76 MB for offline use: the Python group (46.1 MiB minus the exporter's 8.2 MB) plus DuckDB's eh build only (34.3 MiB). The mvp build is never fetched on a current browser.
- The ONNX exporter installs from our own site: onnx and skl2onnx by URL, one at a time; their dependencies come from the lock file, which points at our site too. PyPI is a fallback only. Checked offline: micropip installed both without any network.

**Service worker** (vite-plugin-pwa 2.0.0, Workbox 7.4.1, `injectManifest`, `registerType: "prompt"`):
- Precache: 19 entries, 16.0 MiB: the page, JS, CSS, icons, the manifest and the onnxruntime `.wasm` (14.2 MiB).
- Runtime `CacheFirst` for `/pyodide/314.0.8/*` (cache `fathom-pyodide-314.0.8`) and `/duckdb/1.33.1-dev57.0/*` (`fathom-duckdb-1.33.1-dev57.0`). Only GETs to our own site with a 200 answer are cached. A CSV the user loads never goes through `fetch`.
- After Python first loads, the page adds any missing runtime file to those caches itself. On the very first visit, the Python worker can start before the service worker controls the page. Those files are normally still in the HTTP cache, so this rarely downloads again.
- Bug found and fixed: `vite preview` sends `Vary: Origin`. A module `import()` carries an `Origin` header and `cache.add()` doesn't, so offline the cached `pyodide.mjs` was missed. Both sides now match with `ignoreVary`. The live site sends no `Vary` on assets.

**Offline runs** (production build with `vite preview`, headless Edge driven over the DevTools protocol; "offline" means the server process stopped):

| Run | Result |
|---|---|
| First visit (fresh profile) | Python ready in 18.7–19.4 s (3 runs). Status "Ready to work offline (Python cached)" about 1 s later. Requests: 0 to jsDelivr, all to our site. Caches: Pyodide 15 entries, DuckDB 4, precache 19. |
| Server stopped, Python cached only | Page loads from the service worker; Python ready in 14.8 s. Titanic flow: check, train 6 models, tune forest, test-a-row (Python), export ZIPs (Python scorer; no ONNX, plain reason), cloud + star, decision boundaries, error explorer (row 116 explained), fill from cloud row 741. |
| "Prepare for offline", then server stopped | Status "Ready to work offline (Python cached, ONNX exporter too)". Same flow, and ONNX export passes parity (180 rows); test-a-row "Predicted by the exported ONNX file". 0 failed requests. |
| Update | Profile with an older build's service worker; new build served. "Update ready – reload" banner after 2.9 s. After pressing it: the new worker controls the page, the banner is gone, the planted `fathom-pyodide-0.0.1` and `fathom-duckdb-0.0.0` caches are deleted (another site's cache is kept), and the precache holds only the new build's chunks. |

**Not verified here:** the installed app (needs a person: headless Edge does not offer install), the "Install app" button appearing, DevTools' own Offline checkbox (the scripted runs stop the server instead, which is stricter), Lighthouse, and `navigator.storage.persist()` being granted (headless Edge says no; installed apps usually get it).

**Cold loads of the live site** (fresh profile each time, HTTP cache disabled, headless Edge on this laptop's connection; time from navigation to "Python ready"):

| Build | Pyodide from | Min | Median | Max | Runs |
|---|---|---|---|---|---|
| `dc8c0d6` (M7a) | jsDelivr | 17.7 s | 18.4 s | 19.6 s | 5 of 5 ready |
| `30dc10e` (M7b) | this site | 20.7 s | 21.3 s | 21.8 s | 5 of 5 ready |

On this connection today jsDelivr was fast and steady (the 23–80 s loads and the 120 s stall seen before did not happen), and the self-hosted first visit is about 3 s slower. The likely cause: on a first visit the service worker also downloads its 16 MiB app shell (mostly the onnxruntime `.wasm`) at the same time. The gains are elsewhere: no dependence on a third-party CDN, a narrower spread, and every later visit loads from the device (Python ready in about 14–15 s offline in the preview runs, with no download). The watchdog is unchanged.

**Live deploy checks (`30dc10e`):**
- Cloudflare Workers Builds ran `npm run build`, including the downloads (so outbound HTTPS works during the build). It was live about 2 minutes after the push.
- Headers from `public/_headers`: `/`, `/sw.js` and `/manifest.webmanifest` get `Cache-Control: no-cache`; `/assets/*`, `/pyodide/*` and `/duckdb/*` get `public, max-age=31536000, immutable`.
- Content types (set by Cloudflare from the extension): `.mjs` `text/javascript`, `.wasm` `application/wasm`, the manifest `application/manifest+json`. The DuckDB `.part` files have none, which is fine: they are fetched as bytes and joined into an `application/wasm` blob.
- Network during the cold loads: 25–27 Pyodide requests and 5–6 DuckDB requests, all to `fathom.shiwin-dev.workers.dev`; none to jsDelivr.

## M8a: onnxruntime `.wasm` out of the precache (M7b carry-over), CSV findings

**Change:** the onnxruntime `.wasm` (14.2 MiB) is no longer precached on the first visit. It has its own versioned runtime cache, `fathom-ort-1.31.1` (`CacheFirst`), which the page fills after Python is ready, and the offline status counts it with the ONNX exporter. Precache: 21 entries, 2.0 MiB (was 19 entries, 16.0 MiB). The two sample CSVs and their `LICENSES.md` are precached.

**Cold loads of the live site** (same method as M7b: fresh profile, HTTP cache disabled, headless Edge, navigation to "Python ready"; both runs on 2026-12-12, about an hour apart):

| Build | Precache | Min | Median | Max | Runs |
|---|---|---|---|---|---|
| `0417dec` (before) | 16.0 MiB, includes ORT `.wasm` | 29.3 s | 30.9 s | 34.1 s | 5 of 5 ready |
| `c0e2710` (after) | 2.0 MiB | 28.2 s | 28.8 s | 29.0 s | 5 of 5 ready |

About 2 s faster at the median, with a much narrower spread. This connection was slower today than on the M7b day (21.3 s median then), and the two runs could not be interleaved (only one build is live at a time), so part of the gap may be network variance. Kept, because it also stops downloading 14 MB on the first visit for anyone who never exports ONNX. Checked in the preview: after "Python ready" the `fathom-ort-1.31.1` cache holds the `.wasm`, and the status reads "Ready to work offline (Python cached)".

**CSV findings:**
- **DuckDB-WASM (1.33.1-dev57.0) does not reject malformed CSVs.** With a ragged row or an unclosed quote, its sniffer picks another reading and reports success. Examples: a file whose 7th line had 5 values loaded as 1 row × 5 unnamed columns; a ragged file loaded as one column with `|` as the delimiter; `header=true, strict_mode=true` with a pinned delimiter gave 0 rows and no error. Fix: `src/data/csvShape.ts` scans the bytes once before DuckDB (quote-aware; delimiter from the header line) and the app names the line ("line 4 has 2 values, but the header (line 1) has 3", or the line where a quote is never closed). It takes about 0.5 s for 100 MB.
- **"NA" handling differs between the engines.** DuckDB's `read_csv` treats only empty fields as missing; pandas (used for training) also treats `NA`, `N/A`, `null` and others as missing. The Penguins sample was converted (`NA` → empty field, 19 cells), so both engines agree on it. For a user's CSV with `NA` text, the profile shows a text column while Python sees numbers with gaps. Not changed in M8a.
- pandas reads the file with a comma delimiter, while DuckDB sniffs `;`, tab or `|` too. A semicolon CSV therefore profiles correctly but would not train correctly. Not changed in M8a.

## M8b: DuckDB and pandas read CSVs the same way

**Checked first:** DuckDB-WASM 1.33.1-dev57.0 accepts a list for `read_csv(..., nullstr=[...])`, and applies it to quoted values (`"NA"`) too, as pandas does. A column whose only non-numbers are NA words becomes `DOUBLE` or `BIGINT`.

**Change:**
- `NA_STRINGS` (`src/data/csvShape.ts`) is pandas 3.0.2's default list (19 strings, including the empty field). DuckDB gets it as `nullstr`. `python/tests/test_na_strings.py` fails if the list and pandas drift apart.
- When the header line's delimiter isn't a comma, Python gets DuckDB's comma export of the whole table, in the file's row order (`exportCsv(table, "file")`). Comma files still send the original bytes. The worker protocol is unchanged.

**Before / after** (dev server, headless Edge, seed 42; test files `tests/fixtures/na-words*.csv`, 120 rows with `NA`, `N/A`, `null`, `NaN`, `None` and empty cells):

| File | Before | After |
|---|---|---|
| Titanic-style fixture (comma, no NA words) | check codes `3d97805d` / `42fb2ce5`, logistic regression 0.752 | identical; PCA cloud code `07e5ed55`, the same as in M4–M6 |
| `na-words.csv` (comma) | profile: `x1`, `x2` shown as *Text* with 5.8% / 1.7% missing; `colour` had 4 values (`NA` counted as a colour). Python trained on the right data: codes `2468c5b4` / `36c37909` | profile: `x1`, `x2` *Number* with 11.7% / 8.3% missing, `colour` 3 values with 6.7% missing. Python codes and leaderboard unchanged |
| `na-words-semicolon.csv` | profile as above, but Python read one column named `x1;x2;colour;label`; the checks never finished (no Train button within 5 min) | same profile, codes and leaderboard as the comma file |
| the same data, tab-separated | not run | same as the comma file |

**Still not handled:** numbers with decimal commas (`1,5` in a semicolon file) stay text in both engines.

## M10b: regression ONNX and cross-platform pickles (seed 42)

**ONNX regression parity.** Rule: every prediction within 1e-4 × the training target's standard deviation, on up to 200 holdout rows; no tie rule. Desktop `.venv` (scikit-learn 1.8.0, skl2onnx 1.21.0, onnxruntime 1.32.0) and the app (onnxruntime-web 1.31.1, headless Edge) agree on which models ship.

| Model | diabetes (89 rows, limit 7.8e-3) | 50k file (200 rows, limit 1.4e-2) | greenhouse sample (200 rows, limit 1.4e-4) |
|---|---|---|---|
| Ridge | 2.8e-14 desktop, 0 in browser | 4.3e-5 | 5.1e-7 |
| Decision tree | 6.1e-6 | 8.8e-6 | 2.3e-7 |
| Gradient boosting | **no ONNX**: off by up to 3.8 | **no ONNX**: off by up to 4.3 | **no ONNX**: off by up to 0.44 |
| Random forest | 1.8e-5 (0.75 MB) | 2.4e-5 (9.0 MB) | 6.6e-7 (3.8 MB) |
| Nearest neighbours | 0 | 5.7e-14 | 2.7e-15 desktop, 1.8e-15 browser |
| Baseline | 0 | 1.8e-8 | 2.0e-7 |
| Tuned model | forest_tuned 2.2e-5 | forest_tuned 3.5e-5 | forest_tuned 5.1e-7 desktop; tree_tuned 2.3e-7 browser |

Two converter fixes were needed:
- **Tree regressors:** skl2onnx kept float64 into `TreeEnsembleRegressor`, and both onnxruntimes refuse its float64 output. Fix: a `CastTransformer(float32)` before the trees in the ONNX mirror. scikit-learn's trees compare float32 features anyway.
- **kNN regressor with any category or date column:** the preprocessing then hands float32 to the kNN, skl2onnx casts the neighbours' targets to float32 before `ReduceMean`, but it still declares a float64 output, so the session fails ("Type (tensor(double)) of output arg (variable) of node (Re_ReduceMean)…"). Numbers-only data (diabetes) was not affected. Fix: `_match_output_cast` makes that one Cast float64. Test: `test_knn_onnx_runs_with_a_category_column`.

Gradient boosting fails for the same reason as in M7a: the converter rounds the inputs to float32 before the trees, which moves a sum of many trees by far more than the tolerance. The app says so with the real number and ships the Python scorer.

**Not regression, already on `main`:** on the breast cancer sample (numbers only), the classification decision tree and gradient boosting get no ONNX ("Type (tensor(double)) of output arg (probabilities) of node (TreeEnsembleClassifier)"). `main`'s `export.py` gives the same failure on desktop. It was left alone because classification must not change in M10b. The likely fix is the same float32 cast. The bundle falls back to the Python scorer.

**Cross-platform pickles.** Bundles made in the browser (Pyodide 314.0.8, scikit-learn 1.8.0), unzipped and checked on Windows with `.venv` (scikit-learn 1.8.0) using `python score.py --check <csv>`:

| Dataset | Models | Result |
|---|---|---|
| greenhouse sample | Ridge, tree, gradient boosting, forest, kNN, baseline, tree_tuned | 7 of 7 "OK: this folder works on this computer" |
| diabetes | Ridge, tree, gradient boosting, forest, baseline | 5 of 5 OK |
| 50k file | Ridge, tree, gradient boosting, forest, baseline | 5 of 5 OK |
| penguins, breast cancer (classification) | the default 5 each | 10 of 10 OK |

Desktop-made bundles (same machine) pass for every family, plus forest_tuned, on all three regression files.

## M11: support vector machines (seed 42)

Measured on the target laptop (i5-1155G7, Iris Xe). "Browser" is the app's own Pyodide 314.0.8 (scikit-learn 1.8.0) run under Node 24, the same V8 engine as the browser worker; "desktop" is `.venv` (scikit-learn 1.8.0).

**Fit times.** One fit, synthetic data (20 columns; 3 classes for SVC):

| Rows | SVC, probabilities on (browser / desktop) | SVC, probabilities off (terrain) | SVR (browser / desktop) |
|---|---|---|---|
| 1,000 | 0.35 s / 0.15 s | 0.07 s | 0.10 s / 0.06 s |
| 5,000 | 6.3 s / 2.9 s | 1.2 s | 3.2 s / 2.5 s |

On the 50k files the SVM trains on its 5,000-row sample: 33.2 s (classification, 50,000 rows of `planted.base`) and 33.7 s (regression, `regression-50k.csv`) in the browser for 5 folds plus the final fit. With the 4 default families first, the whole search took 51 s and 58 s, inside the 90 s budget. Probabilities cost about 5 times a plain fit (libsvm's Platt scaling runs its own 5-fold cross-validation), so the terrain fits without them.

**Leaderboard and terrain (browser, 90 s budgets).**

| Dataset | SVM rank (of 5 models + baseline) | Training time | `probaMismatch` | Terrain |
|---|---|---|---|---|
| Penguins | 2nd (after logistic regression) | 0.4 s | 1 of 69 | 36 of 36, 1.8 s |
| Breast cancer | 2nd (after logistic regression) | 0.5 s | 2 of 114 | 36 of 36, 3.0 s |
| Greenhouse sample | 3rd (after gradient boosting, forest) | 14.6 s | – | 36 of 36, 72 s |
| 50k regression | 3rd (after Ridge, gradient boosting) | 33.7 s | – | 36 of 36, 79 s |
| 50k classification | 3rd (after gradient boosting, forest) | 33.2 s | 18 of 10,000 | 36 of 36, 65 s |

The first regression terrains stopped early (10 and 15 settings skipped) because the refit reserve counted a Platt step that SVR doesn't have; the reserve now adds it for SVC only. Two runs gave identical search and terrain payloads on Penguins, breast cancer and the greenhouse sample.

**ONNX.** Rules unchanged (classification: same class on every row except exact ties, probabilities within 1e-4; regression: within 1e-4 × the training target's standard deviation). Files made in the browser, checked with onnxruntime 1.32.0 (desktop) and onnxruntime-web 1.31.1 (wasm, under Node); both gave the same decision.

| Dataset | Result |
|---|---|
| Penguins | ONNX, probabilities within 2.2e-7 (69 rows) |
| Breast cancer | ONNX, 4.2e-7 (114 rows) |
| 50k classification | ONNX, 5.8e-7 (200 rows) |
| 50k regression | ONNX, 3.2e-3 (limit 1.4e-2) |
| Greenhouse sample | **no ONNX**: off by up to 1.6e-4 in onnxruntime-web, 1.7e-4 on desktop (limit 1.4e-4); plain reason, Python scorer |

Two converter changes were needed:
- **SVR:** onnxruntime has no float64 `SVMRegressor` ("Could not find an implementation for SVMRegressor(1)"), so SVR gets the same `CastTransformer(float32)` as the tree regressors. On the greenhouse sample, that 32-bit rounding is just past the limit.
- **SVC with a category column:** skl2onnx ends the probabilities in a Cast to float32 under a float64 output, and onnxruntime refuses the file (the kNN regressor's M10b problem, on output 1). `_match_output_cast(onx, 1)` makes that Cast float64, for SVC only. SVC's ONNX label follows `predict` (the vote), like scikit-learn's, not the highest probability.

`onnx_inputs.json` now gives SVC's real `probabilitiesType` (float64). **Not changed (already on `main`):** the other classifiers always write `"float32"`, but on numbers-only data (breast cancer) logistic regression and kNN output float64 too. The browser reads both, so only the doc is wrong.

**Cross-platform pickles.** SVM bundles made in the browser, unzipped and checked with `python score.py --check <csv>` on desktop: 5 of 5 "OK: this folder works on this computer" (Penguins, breast cancer, greenhouse, both 50k files; largest differences 3.3e-16 to 4.6e-12). SVC and SVR need no fix like kNN's: libsvm's arrays load on 64-bit Python as they are.

## M12, Spike D: a neural network in TensorFlow.js (seed 42)

**Result: passes.** The network repeats byte for byte, and a scikit-learn copy with the same weights reproduces its predictions, so `mlp_tfjs` was built. Measured on the target laptop (i5-1155G7, Iris Xe) in headless Edge, in a module Web Worker, on the search rows Fathom itself uses (preprocessed by the shared preprocessor).

**Versions (checked 2026-12-23).** `@tensorflow/tfjs-core`, `tfjs-backend-wasm` and `tfjs-backend-cpu` 4.22.0 are the latest releases (January 2025; no release since, a maintenance risk to keep in mind). `tfjs-layers` is not used: the network is a plain training loop on tfjs-core (matMul, ReLU, Adam, L2), so its starting weights come from our own seeded generator (mulberry32, Glorot uniform) and each epoch's order from a second seeded generator. TF.js's own `fit` shuffle uses `Math.random`. Core-only builds need `import "@tensorflow/tfjs-core/dist/register_all_gradients"`, and chained methods (`.toFloat()`) are not registered, so the code calls `tf.cast`.

**Determinism.** Two trainings with the same data and seed, 40 epochs, compared as SHA-1 of every weight byte:

| Data (search rows × features) | `cpu` (2 runs) | `wasm`, SIMD, one thread (2 runs) | Same weights twice |
|---|---|---|---|
| Penguins (275 × 10, 3 classes) | 1.02 s, 0.69 s | 0.44 s, 0.26 s | yes, both backends |
| Breast cancer (455 × 30, binary) | 1.49 s, 1.21 s | 0.49 s, 0.43 s | yes, both |
| Greenhouse (4,000 × 10, regression) | 10.1 s, 8.2 s | 3.3 s, 2.9 s | yes, both |
| 50k regression file, its 10,000 search rows × 15 | 22.3 s, 22.6 s | 7.3 s, 7.0 s | yes, both |

The two backends give different weights from each other (different summation order), but each repeats exactly. Each also gives the same bytes under Node 24 as in Edge (Penguins: `cpu` `9a3afdaa444a` in both; `wasm` `6fbacafa60d0` in both), so Vitest pins training under Node. **Chosen: `wasm`** (SIMD on, threads off): bit-identical and about 3× faster. A browser without WebAssembly SIMD falls back to `cpu`, which gives different (but again repeatable) numbers; the result's `params.backend` says which ran. Not verified: Firefox and Safari, and CPUs other than this one (WebAssembly arithmetic is specified exactly, but that is not a measurement).

**Shell parity.** The TF.js weights loaded into `MLPClassifier` / `MLPRegressor` (hidden 64 → 32, ReLU) with no transpose (a Dense kernel is row-major inputs × outputs, the layout of `coefs_[i]`); `out_activation_` is `logistic` (binary, one unit), `softmax` (multiclass) or `identity` (regression, with the target's scale folded into the last layer). Largest difference on the first 500 rows: probabilities 5.1e-8 to 1.3e-7 (limit 1e-5); regression 3.8e-7 to 1.1e-4 in target units (limit 1e-5 × the target's std: 1.4e-5 greenhouse, 1.4e-3 on the 50k file). In the app (`shellMaxDiff`): Penguins 1.3e-7, breast cancer 9.1e-8, greenhouse 5.3e-7, 50k file 6.7e-5.

**Cost in the app** (whole network: 5 folds plus the final fit, 90 s budget, default families first):

| Data | Network time | Whole search | Rank (with the 4 default families + baseline) | Same check code twice |
|---|---|---|---|---|
| Penguins | 2.1–2.6 s | 5.5–8.0 s | 1st (CV F1 0.992) | yes (`c3123fd9`) |
| Breast cancer | 2.5 s | 6.8 s | 2nd, after logistic regression | – |
| Greenhouse | 18.9–19.3 s | 26–31 s | 1st (CV RMSE 1.034) | yes (`a104819e`) |
| 50k regression file | 40.4 s | 63.4 s | 2nd, after Ridge | – |

**Bundle.** The worker chunk is 837 KB (130 KB gzipped) and the SIMD `.wasm` 425 KB (137 KB gzipped); both load only when the network is ticked and are precached for offline use (the precache grew from 2,422 to 3,913 KiB). The `cpu` fallback chunk (245 KB, 35 KB gzipped) is fetched only without SIMD. The main bundle and Python's worker contain no TF.js code.

**Export.** skl2onnx's MLP converter passes the usual parity check: Penguins (69 rows), breast cancer (114 rows), greenhouse (200 rows, within 6.9e-7, limit 1.4e-4). Browser-made bundles pass `score.py --check` on desktop `.venv` (Penguins: 69 of 69, largest difference 2.2e-16; greenhouse: 200 of 200, 8.9e-16).

**UI.** Dragging the 3D cloud while the network trains: 30–37 fps, against about 30 fps idle (headless Edge caps the rate, so this compares the two rather than giving the laptop's 60 fps). Offline after one load: the network trains (same code as online), exports with ONNX and tests a row.

**Too good to be true.** `registerExternal` re-checks the rule with the network included. On Penguins the network's CV F1 is 0.992, above the 0.99 threshold, so with the network ticked the banner now shows on Penguins (logistic regression's 0.988 stays just under it). The rule is unchanged; runs without the network are unaffected.
