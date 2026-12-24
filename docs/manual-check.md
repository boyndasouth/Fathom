# Manual check (headed browser)

A short click-through for a person at the laptop, in a normal Edge or Chrome window. Automated runs
can lose clicks when their window loses focus, so this pass is done by hand after each milestone.
It takes about 15 minutes. Note anything that looks wrong, with the step number.

**Setup:** `npm run dev`, open the URL it prints (add `?fps=1` to see frames per second), and keep the
window in front. Use `tests/fixtures/titanic-style.csv`.

1. **Load.** Wait for the small "Ready" pill above the drop zone (press it for versions and load time), then drop the Titanic file (or press the file button). A column table appears and the target is `Survived`. Press **Next: check the data ↓**: the first stage shrinks to "titanic-style.csv · 900 rows · predicting Survived (classification)" with **Change**.
2. **Check.** Press **Check my data**. The stage shrinks to a count and one line per High or Warning finding (for example, `PassengerId` looks like an ID). **Show all checks** opens the full cards and the column plan.
3. **Train.** Press **Train models**. Rows fill in one by one; the page stays scrollable while it runs. When it finishes, one sentence above the table names the top model and compares it with the baseline. Folds, time budget and the opt-in models are under **Advanced settings**; seeds, check codes and timings are under **Run details** in each panel.
4. **Explore.** Press **Explore your data**. The PCA cloud shows 900 points. Drag to turn it, scroll to zoom, hover a dot (tooltip), click a dot (row panel beside the view).
5. **Boundaries.** Open the **Model's boundaries** tab. Tick **Show decision boundaries**. Coloured cubes and glowing halos appear. Below the agreement figure, the sentence "The 3D picture is a rough guide…" shows (agreement is under 70% here). Switch the Model menu between logistic regression and the decision tree: the cubes change.
6. **Click a glowing point.** Click a dot with a halo. The **Mistakes** tab opens: white lines join the row to its 5 most similar rows, and the **Error explorer** below shows the prediction, the neighbour table, the "Why this prediction" bars with the method named, and the confusion table.
   - Logistic regression says "Linear contribution (exact for this model)".
   - Tree, forest and gradient boosting say "Change when this value is replaced by a typical one (approximate)".
7. **Mistakes list.** Click a row in **Mistakes on held-out rows**. The same view opens for that row. Open "What … relies on overall" (permutation importance).
8. **Tune.** In **Tune a model**, keep **Decision tree**, press **Tune**. Spheres pop onto the terrain one by one, and the surface grows between finished corners only. Check the labels: "Height zoomed to … F1", the red/blue legend, and "N of 36 settings finished". Hover a sphere: settings, CV F1 ± std, train F1, time.
9. **Add the tuned model.** Press **Add tuned model to leaderboard**. A "Decision tree (tuned)" row appears in the leaderboard, with the "Best of N settings…" note above the button. In the **Model's boundaries** tab, pick it in the Model menu: boundaries draw, and clicking a glowing point explains it.
10. **Gradient boosting tune.** Pick **Gradient boosting** and tune again. Either all 36 settings finish or "N settings not tried (time budget)" shows.
11. **Export (M7a).** In **Export and test a row**, keep the top-ranked model and press **Download model (.zip)**. The first time, "Preparing the exporter (first time only)" shows for a few seconds, then a ZIP downloads. Under the button: either "Includes ONNX (checked against Python on 180 rows)." or "No ONNX for this model: … The Python scorer is included." Press **Show files**: `model.pkl`, `score.py`, `requirements.txt`, `metadata.json`, `README.md`, `fathom/…`, and `model.onnx` + `onnx_inputs.json` only when ONNX is included. Export two more models (one of them **Random forest**: it may say "…; 1 tied row skipped in the label check", meaning Python's top two classes were exactly equal on that row).
12. **Score on your computer.** Unzip one ZIP, open a terminal in its folder, run `pip install -r requirements.txt` (or use a venv that has those versions), then `python score.py --check <path to tests/fixtures/titanic-style.csv>`. It prints "180 of 180 … OK: this folder works on this computer." Then `python score.py <same CSV> > predictions.csv` and open it: `predicted`, `proba_0`, `proba_1`.
13. **Test a row.** Press **Fill with typical values**, then **Predict this row**. The result names the engine: "Predicted by the exported ONNX file (onnxruntime-web …)" for a model whose ZIP has ONNX, otherwise "Predicted in Python (no ONNX file)". Change a value (for example Sex) and predict again: the probabilities change.
14. **Your row in 3D.** In the 3D view, a ★ star in the predicted class's colour shows, and the legend has "★ Your row · predicted …". Click a dot, press **Fill from the selected cloud row**, predict: the star jumps onto that dot.
15. **Parity (dev only).** Open the page with `?parity=1`, export a model that includes ONNX, and predict a row: a green "Dev parity check: … Match." line shows.
16. **Footer.** The page footer shows `Build <hash>`; on the live site (https://fathom.shiwin-dev.workers.dev/) it matches the latest commit on `main`.

**Offline and install (M7b).** Use `npm run build && npm run preview` (the service worker is off in `npm run dev`), or the live site.

17. **Offline status.** Load the page once with internet and wait for "Ready". Under **Offline use**: "Ready to work offline (Python cached). ONNX export needs one online export first. The Python scorer works offline." and the storage used (about 90 MB). F12 → Network: Pyodide (`/pyodide/…`) and DuckDB (`/duckdb/…`) come from this site; nothing from `cdn.jsdelivr.net`.
18. **Prepare for offline.** Press **Prepare for offline (includes the ONNX exporter)**: the status becomes "Ready to work offline (Python cached, ONNX exporter too)."
19. **Offline.** F12 → Network → set **Offline**, then reload normally (F5, not Ctrl+Shift+R, which skips the service worker). Python reaches ready; repeat steps 1–5, 11 and 13 with the network off. Also close the tab and open the address again while offline.
20. **Install.** With the network back on, press **Install app** (Edge/Chrome) and accept. The app opens in its own window; the button is gone and "Running as an installed app." shows. Set Windows offline (Airplane mode or unplug), open Fathom from the Start menu, and repeat steps 1, 4 and 13.
21. **Update.** After a new deploy (or a new `npm run build && npm run preview`), reload once: "A new version of Fathom is ready. Update ready – reload" shows at the top. Press it: the page reloads, the banner is gone, and the footer shows the new hash.

**Samples, loading, help and errors (M8a).** Use `npm run build && npm run preview`, or the live site.

22. **Loading screen.** Open the page in a new InPrivate window. While Python loads, the pill counts up ("Getting ready… 40%") with "First visit downloads about 90 MB" next to it. Press the pill: a progress bar, the elapsed seconds, a step list that ticks off "Python (Pyodide)", numpy, pandas, scipy, scikit-learn and "Starting scikit-learn and Fathom's code", and "First visit downloads about 90 MB…". The drop zone works during loading. In a normal window that has visited before, the note says "Loading from this device…".
23. **Samples.** Under the drop zone press **Palmer Penguins**. The file shows as "penguins.csv (sample data)", the target is already **species**, and a "Sample data: … CC0" line with a **Sources and licenses** link shows (the link opens `samples/LICENSES.md`). Some numeric columns show 0.6% missing. Check and train. Then press **Breast Cancer Wisconsin (Diagnostic)**: the target is **diagnosis**, and the checks say `"id" looks like an ID column`. Drop your own CSV: the credit line goes away.
24. **Explainers.** After training a sample, open **What am I looking at?** in Explore (the cloud), next to the decision boundaries, in Tune and in the Error explorer. Each opens 2–3 short paragraphs and closes again with **Hide the explanation**. The cloud's text names "PCA view (used for boundaries)" and "UMAP view (display only)".
25. **Tour before training.** Reload, then press **Take the tour** (top of the page) before loading anything. Step 1 highlights the drop zone. The later steps show what to do first instead of an empty highlight, starting with "Load a file or press a sample dataset first…"; after loading a sample, steps 3–7 say "Run the pre-flight checks first: press Check my data." **Back** works; **Skip the tour** closes it.
26. **Tour after training.** Load a sample, check, train and open **Explore your data**, then press **Restart the tour**. Each of the 7 steps highlights its panel and scrolls it into view (step 1 highlights the one-line stage); steps 4, 5 and 6 each open their own Explore tab. On steps 4–6 the 3D view turns smoothly to a new angle (about 1 s), and you can still drag it afterwards. **Escape** closes the tour.
27. **Reduced motion.** Windows Settings → Accessibility → Visual effects → turn **Animation effects** off, then reload. Restart the tour: the 3D view jumps to each angle without easing, and the page scrolls without smooth scrolling. Turn the setting back on.
28. **Broken CSV.** Make a file with `a,b,label`, `1,2,x`, `3,4` and `5,6,y` on four lines and drop it: "Fathom couldn't read this file as a table: line 3 has 2 values, but the header (line 1) has 3." plus what to fix. Change line 3 to `3,"4,y`: the message names the quote on line 3 instead.
29. **Forced error states (dev only, `npm run dev`).** Open each and read the message; each says what happened and one thing to do next: `?fail=wasm` (browser can't run Fathom), `?fail=python` (Python couldn't start + **Reload**), `?fail=oom` (ran out of memory), `?fail=offline` (offline and not stored yet), `?fail=duckdb` (table engine couldn't start), `?fail=csv` then press a sample (couldn't read the file, around line 7), `?nowebgl=1` then train and explore (a flat 2D view with "Boundaries need 3D drawing (WebGL)…"). Storage-full can't be forced in dev (offline use is off there); it was checked by script.

**Fresh-browser test (M8b).** On the live site, in a **new** Chrome or Edge profile (Settings → Profiles → Add; not just a new tab), so nothing is cached and no extensions run. Keep F12 → Console open.

30. **First visit.** Open https://fathom.shiwin-dev.workers.dev/. "First visit downloads about 90 MB" shows next to the "Getting ready…" pill, which then turns to "Ready". The footer hash matches the latest commit on `main`.
31. **Penguins, end to end.** Press **Palmer Penguins** → **Check my data** → **Train models** → **Explore your data** → tick **Show decision boundaries** → click a glowing point if there is one (there may be none: the models get almost every row right) → **Tune** a decision tree → **Download model (.zip)** → **Predict this row**. Each step works without reading any instructions.
32. **Breast Cancer, end to end.** Same flow with **Breast Cancer Wisconsin (Diagnostic)**. The checks flag the `id` column; training leaves it out.
33. **A real CSV.** Download a classification dataset from Kaggle (or anywhere) yourself, for example one with a Yes/No or category column to predict. Don't commit it. Load it, pick the target, check, train, explore, export. Note anything confusing.
34. **NA words.** Drop `tests/fixtures/na-words.csv` (target **label**). In the column table, **x1** and **x2** are *Number*, with 11.7% and 8.3% missing, and **colour** has 3 distinct values (its `NA` cells count as missing, not as a fourth colour). Check and train.
35. **Semicolons.** Drop `tests/fixtures/na-words-semicolon.csv` (the same data with `;`). The column table, the check code and the leaderboard are the same as in step 34.
36. **Console.** Through steps 30–35, the console shows no red errors.

**Declutter (M13b).** Use the Titanic-style file or a sample, trained.

37. **Short leaderboard.** The table shows rank, model, a score with a bar, and one badge. Press **Show all metrics**: every column comes back. Reload and train again: the choice is remembered. Close the tab and open a new one: the short table is back.
38. **ⓘ buttons.** Open one by click, by tap (phone or F12 device mode), and with Enter and Space. Esc, a press elsewhere and Tab each close it. In full screen, Esc closes an open ⓘ first and the full-screen view second.
39. **Change.** On the one-line first stage press **Change**: a note says that changing the file, the target or the sample clears your checks and models. **Keep as is** closes it with everything still there. Press **Change** again and pick another target: the results are cleared and the stage stays open.
40. **Tabs.** Before training, **Model's boundaries** and **Mistakes** are greyed out and say "Train models first". After training, turn the view and switch between the tabs: the angle stays the same. The arrow keys move between tabs. For a number target the middle tab is **Model's predictions**.
41. **Too good to be true.** Load a CSV where one column gives the answer away: the red banner shows, the sentence says not to trust the scores, the model it names has a "Too good to be true?" badge, and the High finding stays in view in the checks.
42. **Keyboard only.** Put the mouse away and go from a sample to **Download model** with Tab, Enter, Space and the arrow keys. After each **Next**, the focus is on the new stage's heading.

**Screen reader (NVDA, free from nvaccess.org).** Nobody has run this yet. Start NVDA, open the page in Edge or Chrome, and use Tab and the arrow keys (NVDA+Q quits).

43. **Status.** On load NVDA says "Fathom is getting ready" once, not every percent, and later "Fathom is ready".
44. **Stages.** H moves through the stage headings in order. After a **Next** button, NVDA reads the new stage's title.
45. **ⓘ.** On a leaderboard header, NVDA reads for example "About F1 (CV) and the bar, button, collapsed". Press Space: it says "expanded" and reads the explanation. Esc closes it.
46. **Tabs.** On the Explore tabs, NVDA reads "tab", which one is selected, and that the model tabs are unavailable before training.
47. **Badges.** Reading a leaderboard row gives the model, its score and its badge text.
48. **Problems.** Open `?fail=duckdb` in `npm run dev`: the error is read out without moving to it.

**Done when:** every step behaved as described, no step lost a click, and the browser console (F12) shows no red errors.
