// M6b "Tune": try a grid of settings for one model family and watch the cross-validated score fill
// in as a 3D terrain. The 3D code is loaded only when a tune starts.
import { lazy, Suspense, useEffect, useState } from "react";
import { fmtAmount, isNetworkModel, NETWORK_NO_TUNE } from "../data/leaderboard";
import { optimisticNote, settingsText, skippedNote, terrainCheckCode, terrainScoreLabel, trialNums } from "../data/terrain";
import { runTune, TUNE_BUDGET } from "../data/tune";
import { pythonBusy, useStore } from "../state/store";
import { TUNE_FAMILIES, type TuneFamily } from "../worker/protocol";
import Explainer from "./Explainer";
import RunDetails from "./RunDetails";

const Terrain = lazy(() => import("../scenes/Terrain"));

const fmt3 = (x: number | undefined) => (x === undefined ? "–" : x.toFixed(3));

const FAMILY_LABEL: Record<TuneFamily, string> = {
  tree: "Decision tree (fastest)",
  gboost: "Gradient boosting",
  forest: "Random forest",
  svm: "Support vector machine (slow)",
};

/** Rows the terrain cross-validates on, at most (terrain.py: TERRAIN_MAX_ROWS, SVM_TERRAIN_MAX_ROWS). */
const TERRAIN_ROWS: Record<TuneFamily, number> = { tree: 5000, gboost: 5000, forest: 5000, svm: 2000 };

function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => {
    const t = setInterval(() => setNow(performance.now()), 200);
    return () => clearInterval(t);
  }, []);
  return <span className="elapsed">{((now - since) / 1000).toFixed(0)} s</span>;
}

export default function TunePanel() {
  const search = useStore((s) => s.search);
  const tune = useStore((s) => s.tune);
  const busy = useStore(pythonBusy);
  const worker = useStore((s) => s.workerStatus);
  const addTuned = useStore((s) => s.addTunedToLeaderboard);
  const [family, setFamily] = useState<TuneFamily>("tree");
  const [budget, setBudget] = useState<number>(TUNE_BUDGET.default);
  if (search.kind === "idle" && tune.kind === "idle") return null;

  let blocked: string | null = null;
  if (worker.kind !== "ready") blocked = "Python isn't ready.";
  else if (busy) blocked = "Wait until training or tuning finishes (Python is busy).";
  else if (search.kind !== "done") blocked = "Train models first, so the tuned model has something to compare with.";

  const live = tune.kind === "running" || tune.kind === "error" ? { start: tune.start, trials: tune.trials } : null;
  const done = tune.kind === "done" ? tune.payload : null;
  const axes = done ? { x: done.x, y: done.y, total: done.x.values.length * done.y.values.length } : live?.start ? { x: live.start.x, y: live.start.y, total: live.start.total } : null;
  const trials = done ? done.trials : (live?.trials ?? []);
  const untuned = done && search.kind === "done" ? search.payload.results.find((r) => r.modelId === done.family) : undefined;
  const stale = tune.kind === "done" && (search.kind !== "done" || search.runId !== tune.runId);
  const bestTrial = done?.best ? done.trials.find((t) => t.i === done.best!.i && t.j === done.best!.j) : undefined;
  // M10a: the height is CV R² for a regression terrain.
  const scoreLabel = terrainScoreLabel(done ?? live?.start);
  const target = useStore.getState().targetColumn ?? "target";
  const taskNow = search.kind === "done" ? (search.payload.task ?? "classification") : "classification";
  const shownFamily = done?.family ?? live?.start?.family ?? family;
  const shownTask = done?.task ?? live?.start?.task ?? taskNow;

  return (
    <section className="tune-panel">
      <h2>Tune a model</h2>
      <Explainer scene="terrain" />
      <p className="hint">
        Every model has settings (hyperparameters), like how deep a tree may grow. Fathom tries a grid of two settings for one model, scores each
        with {3}-fold cross-validation on up to {TERRAIN_ROWS[family].toLocaleString("en-US")} training rows, and draws the scores as a landscape: higher
        ground is a better score
        {scoreLabel === "R²" ? " (height = R², because this is regression)" : ""}. Held-out rows are never used.
      </p>
      {search.kind === "done" && search.payload.results.some((r) => isNetworkModel(r.modelId)) && (
        <p className="hint network-no-tune">Neural network (TensorFlow.js): {NETWORK_NO_TUNE}</p>
      )}
      {family === "svm" && (
        <p className="hint svm-axes">
          Support vector machine: C is how hard it tries to fit every training row; gamma is how far one row&apos;s influence reaches (bigger = more
          local, wigglier boundaries). gamma is shown as a multiple of scikit-learn&apos;s default (1 × default)
          {taskNow === "regression" ? ", and C as a multiple of a rule-of-thumb value worked out from the target's spread" : ""}. Tuning skips the
          probabilities to save time; the final model adds them.
        </p>
      )}
      <div className="search-row">
        <label>
          Model{" "}
          <select value={family} disabled={busy} onChange={(e) => setFamily(e.target.value as TuneFamily)}>
            {TUNE_FAMILIES.map((f) => (
              <option key={f} value={f}>
                {FAMILY_LABEL[f]}
              </option>
            ))}
          </select>
        </label>
        <label>
          Time budget{" "}
          <input
            type="range"
            min={TUNE_BUDGET.min}
            max={TUNE_BUDGET.max}
            step={TUNE_BUDGET.step}
            value={budget}
            disabled={busy}
            onChange={(e) => setBudget(Number(e.target.value))}
          />{" "}
          {budget} s
        </label>
        <button type="button" disabled={blocked !== null} onClick={() => void runTune(family, budget)}>
          Tune
        </button>
        {blocked && <span className="hint">{blocked}</span>}
      </div>

      {tune.kind === "running" && (
        <div className="preflight-progress" role="status" aria-live="polite">
          <progress max={100} value={tune.pct} /> {tune.stage}… <Elapsed since={tune.startedAt} />
        </div>
      )}
      {tune.kind === "error" && (
        <p className="error" role="alert">
          Tuning failed: {tune.message}
        </p>
      )}

      {axes && (
        <Suspense fallback={<p className="busy">Loading the 3D viewer…</p>}>
          <Terrain x={axes.x} y={axes.y} trials={trials} total={axes.total} scoreLabel={scoreLabel} family={shownFamily} task={shownTask} />
        </Suspense>
      )}

      {done && (
        <div className="tune-result">
          <p>
            Tried {done.trials.length} of {axes!.total} settings in {done.seconds.toFixed(0)} s on {done.rows.toLocaleString("en-US")} training rows ({done.cvFolds}-fold
            cross-validation).
            {skippedNote(done.skipped) && <strong> {skippedNote(done.skipped)}.</strong>}
          </p>
          {bestTrial && done.tuned && (
            <>
              <p>
                Best settings:{" "}
                <strong>{settingsText(bestTrial.params, done.family, done.task)}</strong>{" "}
                (CV {scoreLabel} {trialNums(bestTrial).score.toFixed(3)}).{" "}
                {done.tuned.task === "regression" ? (
                  <>
                    Held-out RMSE (in “{target}” units, lower is better): tuned <strong>{fmtAmount(done.tuned.holdout?.rmse)}</strong>
                    {untuned?.task === "regression" && untuned.holdout && (
                      <>
                        , Fathom&apos;s default {untuned.label.toLowerCase()} <strong>{fmtAmount(untuned.holdout.rmse)}</strong>
                      </>
                    )}
                    . Held-out R²: tuned <strong>{fmt3(done.tuned.holdout?.r2)}</strong>
                    {untuned?.task === "regression" && untuned.holdout && <>, default {fmt3(untuned.holdout.r2)}</>}.
                  </>
                ) : (
                  <>
                    Held-out F1: tuned <strong>{done.tuned.holdout!.f1.toFixed(3)}</strong>
                    {untuned?.task !== "regression" && untuned?.holdout && (
                      <>
                        , Fathom&apos;s default {untuned.label.toLowerCase()} <strong>{untuned.holdout.f1.toFixed(3)}</strong>
                      </>
                    )}
                    .
                  </>
                )}
              </p>
              <p className="hint">{optimisticNote(done.trials.length)}</p>
              {stale ? (
                <p className="hint">Models were trained again since this tune, so its model is gone. Tune again to add one.</p>
              ) : tune.kind === "done" && tune.added ? (
                <p className="notice-ok tune-added">Added to the leaderboard as “{done.tuned.label}”. It is also in the Model menu of the 3D view.</p>
              ) : (
                <button type="button" disabled={busy} onClick={() => addTuned()}>
                  Add tuned model to leaderboard
                </button>
              )}
            </>
          )}
          <RunDetails>
            Terrain check code {terrainCheckCode(done)} (the same data and seed give the same code when every setting finishes)
          </RunDetails>
        </div>
      )}
    </section>
  );
}
