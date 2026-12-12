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
11. **Footer.** The page footer shows `Build <hash>`; on the live site (https://fathom.shiwin-dev.workers.dev/) it matches the latest commit on `main`.

**Done when:** every step behaved as described, no step lost a click, and the browser console (F12) shows no red errors.
