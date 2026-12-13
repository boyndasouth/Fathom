import { useEffect, useState } from "react";
import {
  BUDGET,
  FAMILY_CHOICES,
  FOLD_CHOICES,
  isOverfit,
  OVERFIT_GAP,
  rankResults,
} from "../data/leaderboard";
import { runSearch } from "../data/search";
import { useStore } from "../state/store";
import type { ModelResult, SearchFamily, SearchPayload } from "../worker/protocol";

const fmt = (x: number | null | undefined, digits = 3) => (x === null || x === undefined ? "–" : x.toFixed(digits));

function ElapsedTimer({ since }: { since: number }) {
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => {
    const t = setInterval(() => setNow(performance.now()), 100);
    return () => clearInterval(t);
  }, []);
  return <span className="elapsed">{((now - since) / 1000).toFixed(1)} s</span>;
}

function ResultRow({ r, rank }: { r: ModelResult; rank: number | null }) {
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
          <span
            className="badge badge-warn"
            title={`Training-row F1 ${fmt(r.trainF1)} vs cross-validation F1 ${fmt(r.cv.f1)}: a gap over ${OVERFIT_GAP.toFixed(2)}.`}
          >
            Scores much better on data it has seen: may be memorising
          </span>
        )}
        {baseline && <div className="hint">No skill: the score to beat.</div>}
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

function ResultsTable({ results, folds, rows }: { results: ModelResult[]; folds: number; rows: number | null }) {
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
              <th className="num" title="Cross-validation F1 (macro): every class counts equally. 1 is perfect.">
                F1 (CV) ± spread
              </th>
              <th className="num" title="Share of rows predicted correctly, in cross-validation.">Accuracy</th>
              <th className="num" title="How well the model ranks rows by class; 0.5 is guessing, 1 is perfect. Blank when it can't be computed.">
                ROC-AUC
              </th>
              <th className="num" title="F1 (macro) on the 20% of rows kept aside and never used during the search.">
                F1 on test rows
              </th>
              <th className="num" title="Time for all folds plus the final fit.">Training time</th>
            </tr>
          </thead>
          <tbody>
            {ranked.map((r, i) => (
              // rankResults puts every finished model first, so its position is its rank.
              <ResultRow key={r.modelId} r={r} rank={i < doneCount ? i + 1 : null} />
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function TooGoodBanner({ tooGood }: { tooGood: SearchPayload["tooGood"] }) {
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
  const [chosen, setChosen] = useState<Set<SearchFamily>>(
    () => new Set(FAMILY_CHOICES.filter((c) => c.defaultOn).map((c) => c.family)),
  );
  const [folds, setFolds] = useState<number>(5);
  const [budget, setBudget] = useState<number>(BUDGET.default);
  if (pf.kind === "idle" || pf.kind === "running") {
    return (
      <section className="leaderboard-panel">
        <h2>Train and compare models</h2>
        <p className="hint">Run “Check my data” first; training uses the data and plan from those checks.</p>
      </section>
    );
  }
  if (pf.kind === "error") return null;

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
  const start = () => {
    const models = FAMILY_CHOICES.map((c) => c.family).filter((f) => chosen.has(f));
    void runSearch(models, folds, budget);
  };

  return (
    <section className="leaderboard-panel">
      <h2>Train and compare models</h2>
      <p className="hint">
        Each model is trained several times on different parts of the data and tested on the part it didn't see
        (cross-validation). A plain “baseline” that always guesses the most common class is included so you can see
        what no skill scores. Everything runs on your device.
      </p>
      <fieldset className="search-options" disabled={running}>
        <legend>Models</legend>
        {FAMILY_CHOICES.map((c) => (
          <label key={c.family} title={c.hint}>
            <input type="checkbox" checked={chosen.has(c.family)} onChange={() => toggle(c.family)} /> {c.label}
            {c.slowNote && <span className="hint slow-note"> ({c.slowNote})</span>}
          </label>
        ))}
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
          {search.partials.length > 0 && <ResultsTable results={search.partials} folds={search.cvFolds} rows={null} />}
        </>
      )}
      {search.kind === "error" && (
        <>
          <p className="error" role="alert">
            Training failed: {search.message}
          </p>
          {search.partials.length > 0 && <ResultsTable results={search.partials} folds={folds} rows={null} />}
        </>
      )}
      {search.kind === "done" && (
        <>
          <TooGoodBanner tooGood={search.payload.tooGood} />
          <ResultsTable
            results={search.payload.results}
            folds={search.payload.cvFolds}
            rows={search.payload.searchRows}
          />
          <p className="timing">
            Searched {search.payload.searchRows.toLocaleString("en-US")} training rows; tested on{" "}
            {search.payload.holdoutRows.toLocaleString("en-US")} rows kept aside · {search.payload.seconds.toFixed(1)} s ·
            seed {seed} · result check code {search.checkCode} (the same data and seed give the same code, unless the
            time budget skipped a model)
          </p>
        </>
      )}
    </section>
  );
}
