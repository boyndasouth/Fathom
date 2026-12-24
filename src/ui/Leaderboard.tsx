import { useEffect, useState } from "react";
import {
  BUDGET,
  engineNote,
  FAMILY_CHOICES,
  familyChoices,
  FOLD_CHOICES,
  fmtAmount,
  isOverfit,
  overfitWhy,
  PLATT_NOTE,
  probaMismatchNote,
  rankResults,
  rowBadges,
  rowCapNote,
  scoreBar,
  scoreBarNote,
  tooGoodModelId,
} from "../data/leaderboard";
import { runSearch } from "../data/search";
import { useStore } from "../state/store";
import type { AnyModelResult, AnySearchPayload, ModelResult, RegModelResult, SearchFamily, Task } from "../worker/protocol";
import InfoTip from "./InfoTip";
import ResultSummary from "./ResultSummary";
import RunDetails from "./RunDetails";
import { ALL_METRICS, readFlag, writeFlag } from "./sessionFlag";
import { advancedSummary } from "./summary";

const fmt = (x: number | null | undefined, digits = 3) => (x === null || x === undefined ? "–" : x.toFixed(digits));

function ElapsedTimer({ since }: { since: number }) {
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => {
    const t = setInterval(() => setNow(performance.now()), 100);
    return () => clearInterval(t);
  }, []);
  return <span className="elapsed">{((now - since) / 1000).toFixed(1)} s</span>;
}

/** M11: a support vector machine's row cap (when it applied) and, for classification, how its probabilities are made.
 *  M12: which engine made the neural network's numbers. */
function ModelNotes({ r, rows, holdout }: { r: AnyModelResult; rows: number | null; holdout: number | null }) {
  const cap = rowCapNote(r, rows);
  const platt = r.task !== "regression" && r.family === "svm";
  const mismatch = r.task !== "regression" ? probaMismatchNote(r.probaMismatch, holdout) : null;
  const engine = engineNote(r);
  if (!cap && !platt && !engine) return null;
  return (
    <>
      {engine && <div className="hint engine-note">{engine} Its cross-validation scores come from TensorFlow.js itself.</div>}
      {cap && <div className="hint row-cap-note">{cap}.</div>}
      {platt && (
        <div className="hint platt-note">
          {PLATT_NOTE}
          {mismatch && ` ${mismatch}`}
        </div>
      )}
    </>
  );
}

function ResultRow({ r, rank, rows, holdout }: { r: ModelResult; rank: number | null; rows: number | null; holdout: number | null }) {
  const baseline = r.family === "baseline";
  if (r.status !== "done" || !r.cv) {
    return (
      <tr className={`model-${r.status}`}>
        <td className="num">–</td>
        <th scope="row">{r.label}</th>
        <td colSpan={5} className="model-note">
          {r.status === "skipped_budget" ? "Skipped. " : "Failed. "}
          {r.note}
        </td>
      </tr>
    );
  }
  return (
    <tr className={baseline ? "model-baseline" : undefined}>
      <td className="num">{rank}</td>
      <th scope="row">
        {r.label}
        {isOverfit(r) && (
          <>
            <span className="badge badge-warn">Scores much better on data it has seen: may be memorising</span>{" "}
            <InfoTip label={`Why ${r.label} may be memorising`}>{overfitWhy(r)}</InfoTip>
          </>
        )}
        {baseline && <div className="hint">No skill: the score to beat.</div>}
        <ModelNotes r={r} rows={rows} holdout={holdout} />
      </th>
      <td className="num">
        {fmt(r.cv.f1)} <span className="std">± {fmt(r.cvF1Std)}</span>
      </td>
      <td className="num">{fmt(r.cv.accuracy)}</td>
      <td className="num">{fmt(r.cv.rocAuc)}</td>
      <td className="num">{fmt(r.holdout?.f1)}</td>
      <td className="num">{r.fitSeconds === undefined ? "–" : `${r.fitSeconds.toFixed(1)} s`}</td>
    </tr>
  );
}

/** M10a: one regression row. Errors are in the target's units; R² is 1 for perfect, 0 for "no better than the average". */
function RegResultRow({ r, rank, target, rows }: { r: RegModelResult; rank: number | null; target: string; rows: number | null }) {
  const baseline = r.family === "baseline";
  if (r.status !== "done" || !r.cv) {
    return (
      <tr className={`model-${r.status}`}>
        <td className="num">–</td>
        <th scope="row">{r.label}</th>
        <td colSpan={5} className="model-note">
          {r.status === "skipped_budget" ? "Skipped. " : "Failed. "}
          {r.note}
        </td>
      </tr>
    );
  }
  return (
    <tr className={baseline ? "model-baseline" : undefined}>
      <td className="num">{rank}</td>
      <th scope="row">
        {r.label}
        {isOverfit(r) && (
          <>
            <span className="badge badge-warn">Scores much better on data it has seen: may be memorising</span>{" "}
            <InfoTip label={`Why ${r.label} may be memorising`}>{overfitWhy(r)}</InfoTip>
          </>
        )}
        {baseline && <div className="hint">Always guesses the average of “{target}”. No skill: the error to beat.</div>}
        <ModelNotes r={r} rows={rows} holdout={null} />
      </th>
      <td className="num">
        {fmtAmount(r.cv.rmse)} <span className="std">± {fmtAmount(r.cvRmseStd)}</span>
      </td>
      <td className="num">{fmt(r.cv.r2)}</td>
      <td className="num">{fmtAmount(r.cv.mae)}</td>
      <td className="num">{fmtAmount(r.holdout?.rmse)}</td>
      <td className="num">{r.fitSeconds === undefined ? "–" : `${r.fitSeconds.toFixed(1)} s`}</td>
    </tr>
  );
}

function RegResultsTable({ results, folds, rows, target }: { results: RegModelResult[]; folds: number; rows: number | null; target: string }) {
  const ranked = rankResults(results);
  const doneCount = ranked.filter((r) => r.status === "done").length;
  return (
    <>
      <p className="ranked-by">
        Ranked by RMSE: the typical size of an error, in “{target}” units, averaged over {folds} folds
        {rows === null ? "" : ` on ${rows.toLocaleString("en-US")} rows`}. Lower is better.
      </p>
      <div className="table-wrap">
        <table className="columns leaderboard">
          <thead>
            <tr>
              <th className="num">Rank</th>
              <th>Model</th>
              <th className="num">
                RMSE (CV) ± spread <InfoTip label="About RMSE (CV) ± spread">Root mean squared error in cross-validation, in “{target}” units. Big errors count extra. 0 is perfect.</InfoTip>
              </th>
              <th className="num">
                R² (CV) <InfoTip label="About R² (CV)">R² in cross-validation: 1 is perfect, 0 is no better than always guessing the average, below 0 is worse than that.</InfoTip>
              </th>
              <th className="num">
                MAE (CV) <InfoTip label="About MAE (CV)">Mean absolute error in cross-validation: the average miss, in “{target}” units.</InfoTip>
              </th>
              <th className="num">
                RMSE on test rows <InfoTip label="About RMSE on test rows">RMSE on the 20% of rows kept aside and never used during the search, in “{target}” units.</InfoTip>
              </th>
              <th className="num">
                Training time <InfoTip label="About Training time">Time for all folds plus the final fit.</InfoTip>
              </th>
            </tr>
          </thead>
          <tbody>
            {ranked.map((r, i) => (
              <RegResultRow key={r.modelId} r={r} rank={i < doneCount ? i + 1 : null} target={target} rows={rows} />
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

/** M13b: the short table: rank, model, the ranked score with a bar, and one badge. The rest is in the row's ⓘ. */
function ShortTable({ results, folds, rows, holdout, task, target, tooGood }: {
  results: AnyModelResult[];
  folds: number;
  rows: number | null;
  holdout: number | null;
  task: Task;
  target: string;
  tooGood: AnySearchPayload["tooGood"] | null;
}) {
  const ranked = rankResults(results);
  const baseline = ranked.find((r) => r.family === "baseline" && r.status === "done");
  const suspect = tooGood ? tooGoodModelId(results, tooGood) : null;
  const metric = task === "regression" ? "RMSE (CV)" : "F1 (CV)";
  return (
    <>
      <p className="ranked-by">
        {task === "regression"
          ? `Ranked by RMSE: the typical size of an error, in “${target}” units, averaged over ${folds} folds`
          : `Ranked by F1 (macro), averaged over ${folds} folds`}
        {rows === null ? "" : ` on ${rows.toLocaleString("en-US")} rows`}.{task === "regression" && " Lower is better."}
      </p>
      <div className="table-wrap">
        <table className="columns leaderboard leaderboard-short">
          <thead>
            <tr>
              <th className="num">Rank</th>
              <th>Model</th>
              <th>
                {metric} <InfoTip label={`About ${metric} and the bar`}>{scoreBarNote(task, target)}</InfoTip>
              </th>
              <th>Note</th>
            </tr>
          </thead>
          <tbody>
            {ranked.map((r, i) => {
              const done = r.status === "done" && Boolean(r.cv);
              const [badge, ...others] = rowBadges(r, r.modelId === suspect, rows);
              const bar = scoreBar(r, baseline);
              const over = done && isOverfit(r);
              const notes = done && (over || r.modelId === suspect || r.family === "svm" || engineNote(r) !== null || rowCapNote(r, rows) !== null);
              return (
                <tr key={r.modelId} className={!done ? `model-${r.status}` : r.family === "baseline" ? "model-baseline" : undefined}>
                  <td className="num">{done ? i + 1 : "–"}</td>
                  <th scope="row">
                    {r.label}{" "}
                    {notes && (
                      <InfoTip label={`About ${r.label}`}>
                        {r.modelId === suspect && <div>{tooGood!.reason}</div>}
                        {over && <div>{overfitWhy(r)}</div>}
                        <ModelNotes r={r} rows={rows} holdout={holdout} />
                      </InfoTip>
                    )}
                    {r.family === "baseline" && done && <div className="hint">No skill: the {task === "regression" ? "error" : "score"} to beat.</div>}
                    {others.length > 0 && <div className="hint also">Also: {others.map((o) => o.text).join("; ")}</div>}
                    {!done && r.note && <div className="hint model-note">{r.note}</div>}
                  </th>
                  <td className="score-cell">
                    {done ? (
                      <>
                        <span className="score-num">{bar.label}</span>
                        <span className="score-track" aria-hidden="true">
                          <span className="score-fill" style={{ width: `${(bar.value * 100).toFixed(1)}%` }} />
                        </span>
                      </>
                    ) : (
                      "–"
                    )}
                  </td>
                  <td>{badge && <span className={`badge row-badge badge-${badge.kind}`}>{badge.text}</span>}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </>
  );
}

/** The short table, or every metric when asked for (remembered until the tab is closed). */
function ResultsView(props: {
  results: AnyModelResult[];
  folds: number;
  rows: number | null;
  holdout?: number | null;
  task: Task;
  target: string;
  tooGood?: AnySearchPayload["tooGood"];
}) {
  const [all, setAll] = useState(() => readFlag(ALL_METRICS));
  const { tooGood = null, holdout = null, ...rest } = props;
  return (
    <>
      {all ? <AnyResultsTable {...rest} holdout={holdout} /> : <ShortTable {...rest} holdout={holdout} tooGood={tooGood} />}
      <button
        type="button"
        className="all-metrics"
        aria-pressed={all}
        onClick={() => {
          writeFlag(ALL_METRICS, !all);
          setAll(!all);
        }}
      >
        Show all metrics
      </button>
    </>
  );
}

/** Classification and regression results never mix: one search, one task. */
function AnyResultsTable({
  results,
  folds,
  rows,
  holdout = null,
  task,
  target,
}: {
  results: AnyModelResult[];
  folds: number;
  rows: number | null;
  holdout?: number | null;
  task: Task;
  target: string;
}) {
  if (task === "regression") {
    return <RegResultsTable results={results.filter((r): r is RegModelResult => r.task === "regression")} folds={folds} rows={rows} target={target} />;
  }
  return <ResultsTable results={results.filter((r): r is ModelResult => r.task !== "regression")} folds={folds} rows={rows} holdout={holdout} />;
}

function ResultsTable({ results, folds, rows, holdout }: { results: ModelResult[]; folds: number; rows: number | null; holdout: number | null }) {
  const ranked = rankResults(results);
  const doneCount = ranked.filter((r) => r.status === "done").length;
  return (
    <>
      <p className="ranked-by">
        Ranked by F1 (macro), averaged over {folds} folds{rows === null ? "" : ` on ${rows.toLocaleString("en-US")} rows`}.
      </p>
      <div className="table-wrap">
        <table className="columns leaderboard">
          <thead>
            <tr>
              <th className="num">Rank</th>
              <th>Model</th>
              <th className="num">
                F1 (CV) ± spread <InfoTip label="About F1 (CV) ± spread">Cross-validation F1 (macro): every class counts equally. 1 is perfect.</InfoTip>
              </th>
              <th className="num">
                Accuracy <InfoTip label="About Accuracy">Share of rows predicted correctly, in cross-validation.</InfoTip>
              </th>
              <th className="num">
                ROC-AUC <InfoTip label="About ROC-AUC">How well the model ranks rows by class; 0.5 is guessing, 1 is perfect. Blank when it can't be computed.</InfoTip>
              </th>
              <th className="num">
                F1 on test rows <InfoTip label="About F1 on test rows">F1 (macro) on the 20% of rows kept aside and never used during the search.</InfoTip>
              </th>
              <th className="num">
                Training time <InfoTip label="About Training time">Time for all folds plus the final fit.</InfoTip>
              </th>
            </tr>
          </thead>
          <tbody>
            {ranked.map((r, i) => (
              // rankResults puts every finished model first, so its position is its rank.
              <ResultRow key={r.modelId} r={r} rank={i < doneCount ? i + 1 : null} rows={rows} holdout={holdout} />
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function TooGoodBanner({ tooGood }: { tooGood: AnySearchPayload["tooGood"] }) {
  if (!tooGood.flagged) return null;
  return (
    <div className="finding finding-high too-good" role="alert">
      <strong>These scores look too good to be true</strong>
      <p>{tooGood.reason}</p>
      {tooGood.relatedFinding && (
        <p>
          <span className="fix-label">See the pre-flight check:</span> {tooGood.relatedFinding}
        </p>
      )}
    </div>
  );
}

export default function Leaderboard() {
  const pf = useStore((s) => s.preflight);
  const search = useStore((s) => s.search);
  const tune = useStore((s) => s.tune);
  const worker = useStore((s) => s.workerStatus);
  const seed = useStore((s) => s.seed);
  const target = useStore((s) => s.targetColumn) ?? "target";
  const [chosen, setChosen] = useState<Set<SearchFamily>>(
    () => new Set(FAMILY_CHOICES.filter((c) => c.defaultOn).map((c) => c.family)),
  );
  const [folds, setFolds] = useState<number>(5);
  const [budget, setBudget] = useState<number>(BUDGET.default);
  if (pf.kind === "idle" || pf.kind === "running") {
    return (
      <section className="leaderboard-panel">
        <p className="hint">Run “Check my data” first; training uses the data and plan from those checks.</p>
      </section>
    );
  }
  if (pf.kind === "error") return null;
  const task = pf.task;
  const choices = familyChoices(task);

  const running = search.kind === "running";
  const tuning = tune.kind === "running";
  let blocked: string | null = null;
  if (worker.kind !== "ready") blocked = "Python isn't ready.";
  else if (tuning) blocked = "Wait for tuning to finish (Python is busy).";
  else if (chosen.size === 0) blocked = "Pick at least one model.";

  const toggle = (f: SearchFamily) =>
    setChosen((prev) => {
      const next = new Set(prev);
      if (next.has(f)) next.delete(f);
      else next.add(f);
      return next;
    });
  // M13a: the default models stay in view; the opt-in ones, folds and budget sit under "Advanced settings".
  const extras = choices.filter((c) => !c.defaultOn);
  const choice = (c: (typeof choices)[number]) => (
    <span key={c.family} className="model-choice">
      <label>
        <input type="checkbox" checked={chosen.has(c.family)} onChange={() => toggle(c.family)} /> {c.label}
        {c.slowNote && <span className="hint slow-note"> ({c.slowNote})</span>}
        {c.note && <span className="hint family-note"> ({c.note})</span>}
      </label>
      <InfoTip label={`About ${c.label}`}>{c.hint}</InfoTip>
    </span>
  );
  const start = () => {
    const models = FAMILY_CHOICES.map((c) => c.family).filter((f) => chosen.has(f));
    void runSearch(models, folds, budget);
  };

  return (
    <section className="leaderboard-panel">
      <p className="hint">
        Each model is trained several times on different parts of the data and tested on the part it didn't see
        (cross-validation).{" "}
        {task === "regression"
          ? `This is regression: every model predicts a number, and errors are measured in “${target}” units. A plain “baseline” that always guesses the average is included so you can see what no skill scores.`
          : "A plain “baseline” that always guesses the most common class is included so you can see what no skill scores."}{" "}
        Everything runs on your device.
      </p>
      <fieldset className="search-options" disabled={running}>
        <legend>Models</legend>
        {choices.filter((c) => c.defaultOn).map(choice)}
        <details className="advanced">
          <summary>
            Advanced settings <span className="hint">({advancedSummary(folds, budget, extras.filter((c) => chosen.has(c.family)).length)})</span>
          </summary>
          <div className="extra-models">
            More models (off unless ticked): <br />
            {extras.map(choice)}
          </div>
        <div className="search-row">
          <label>
            Folds{" "}
            <select value={folds} onChange={(e) => setFolds(Number(e.target.value))}>
              {FOLD_CHOICES.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
          </label>
          <label>
            Time budget{" "}
            <input
              type="range"
              min={BUDGET.min}
              max={BUDGET.max}
              step={BUDGET.step}
              value={budget}
              onChange={(e) => setBudget(Number(e.target.value))}
            />{" "}
            {budget} s
          </label>
        </div>
        <p className="hint">Models that would go past the time budget are skipped, with a note saying so.</p>
        </details>
      </fieldset>
      <button type="button" className="primary" disabled={blocked !== null || running} onClick={start}>
        {search.kind === "done" ? "Train again" : "Train models"}
      </button>
      {blocked && <span className="hint">{blocked}</span>}

      {search.kind === "running" && (
        <>
          <div className="preflight-progress" role="status" aria-live="polite">
            <progress max={100} value={search.pct} /> {search.stage}… <ElapsedTimer since={search.startedAt} />
          </div>
          {search.partials.length > 0 && <ResultsView results={search.partials} folds={search.cvFolds} rows={null} task={task} target={target} />}
        </>
      )}
      {search.kind === "error" && (
        <>
          <p className="error" role="alert">
            Training failed: {search.message}
          </p>
          {search.partials.length > 0 && <ResultsView results={search.partials} folds={folds} rows={null} task={task} target={target} />}
        </>
      )}
      {search.kind === "done" && (
        <>
          <TooGoodBanner tooGood={search.payload.tooGood} />
          <ResultSummary payload={search.payload} target={target} />
          <ResultsView
            results={search.payload.results}
            folds={search.payload.cvFolds}
            rows={search.payload.searchRows}
            holdout={search.payload.holdoutRows}
            tooGood={search.payload.tooGood}
            task={search.payload.task ?? "classification"}
            target={target}
          />
          <RunDetails>
            Searched {search.payload.searchRows.toLocaleString("en-US")} training rows; tested on{" "}
            {search.payload.holdoutRows.toLocaleString("en-US")} rows kept aside · {search.payload.seconds.toFixed(1)} s ·
            seed {seed} · result check code {search.checkCode} (the same data and seed give the same code, unless the
            time budget skipped a model)
          </RunDetails>
        </>
      )}
    </section>
  );
}
