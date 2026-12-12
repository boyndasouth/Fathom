# Manual check (headed browser)

A short click-through for a person at the laptop, in a normal Edge or Chrome window. Automated runs
can lose clicks when their window loses focus, so this pass is done by hand after each milestone.
It takes about 10 minutes. Note anything that looks wrong, with the step number.

**Setup:** `npm run dev`, open the URL it prints (add `?fps=1` to see frames per second), and keep the
window in front. Use `tests/fixtures/titanic-style.csv`.

1. **Load.** Wait for "Python ready", then drop the Titanic file (or press the file button). A column table appears and the target is `Survived`.
2. **Check.** Press **Check my data**. Findings appear (for example, `PassengerId` looks like an ID).
3. **Train.** Press **Train models**. Rows fill in one by one; the page stays scrollable while it runs.
4. **Explore.** Press **Explore your data**. The PCA cloud shows 900 points. Drag to turn it, scroll to zoom, hover a dot (tooltip), click a dot (row panel on the right).
5. **Boundaries.** Tick **Show decision boundaries**. Coloured cubes and glowing halos appear. Below the agreement figure, the sentence "The 3D picture is a rough guide…" shows (agreement is under 70% here). Switch the Model menu between logistic regression and the decision tree: the cubes change.
6. **Click a glowing point.** Click a dot with a halo. White lines join it to its 5 most similar rows, and the **Error explorer** below shows the prediction, the neighbour table, the "Why this prediction" bars with the method named, and the confusion table.
   - Logistic regression says "Linear contribution (exact for this model)".
   - Tree, forest and gradient boosting say "Change when this value is replaced by a typical one (approximate)".
7. **Mistakes list.** Click a row in **Mistakes on held-out rows**. The same view opens for that row. Open "What … relies on overall" (permutation importance).
8. **Tune.** In **Tune a model**, keep **Decision tree**, press **Tune**. Spheres pop onto the terrain one by one, and the surface grows between finished corners only. Check the labels: "Height zoomed to … F1", the red/blue legend, and "N of 36 settings finished". Hover a sphere: settings, CV F1 ± std, train F1, time.
9. **Add the tuned model.** Press **Add tuned model to leaderboard**. A "Decision tree (tuned)" row appears in the leaderboard, with the "Best of N settings…" note above the button. In the 3D view's Model menu, pick it: boundaries draw, and clicking a glowing point explains it.
10. **Gradient boosting tune.** Pick **Gradient boosting** and tune again. Either all 36 settings finish or "N settings not tried (time budget)" shows.
11. **Export (M7a).** In **Export and test a row**, keep the top-ranked model and press **Download model (.zip)**. The first time, "Preparing the exporter (first time only, needs internet)" shows for a few seconds, then a ZIP downloads. Under the button: either "Includes ONNX (checked against Python on 180 rows)." or "No ONNX for this model: … The Python scorer is included." Press **Show files**: `model.pkl`, `score.py`, `requirements.txt`, `metadata.json`, `README.md`, `fathom/…`, and `model.onnx` + `onnx_inputs.json` only when ONNX is included. Export two more models (one of them **Random forest**: it may say its class differed on a row "where two classes were exactly equally likely").
12. **Score on your computer.** Unzip one ZIP, open a terminal in its folder, run `pip install -r requirements.txt` (or use a venv that has those versions), then `python score.py --check <path to tests/fixtures/titanic-style.csv>`. It prints "180 of 180 … OK: this folder works on this computer." Then `python score.py <same CSV> > predictions.csv` and open it: `predicted`, `proba_0`, `proba_1`.
13. **Test a row.** Press **Fill with typical values**, then **Predict this row**. The result names the engine: "Predicted by the exported ONNX file (onnxruntime-web …)" for a model whose ZIP has ONNX, otherwise "Predicted in Python (no ONNX file)". Change a value (for example Sex) and predict again: the probabilities change.
14. **Your row in 3D.** In **Explore your data**, a ★ star in the predicted class's colour shows, and the legend has "★ Your row · predicted …". Click a dot, press **Fill from the selected cloud row**, predict: the star jumps onto that dot.
15. **Parity (dev only).** Open the page with `?parity=1`, export a model that includes ONNX, and predict a row: a green "Dev parity check: … Match." line shows.
16. **Footer.** The page footer shows `Build <hash>`; on the live site (https://fathom.shiwin-dev.workers.dev/) it matches the latest commit on `main`.

**Done when:** every step behaved as described, no step lost a click, and the browser console (F12) shows no red errors.
