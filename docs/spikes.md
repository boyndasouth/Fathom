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
