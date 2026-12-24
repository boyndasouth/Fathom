// M6a: the error explorer's panel under the 3D view: the mistakes list, one row's explanation
// (prediction, similar rows, what pushed the prediction, overall importance) and the confusion matrix.
// Every number is labelled with the method that produced it.
// M10b: RegErrorPanel is the regression version: errors in target units, the largest errors instead of
// mistakes, and a predicted-vs-actual chart of held-out rows instead of the confusion matrix.
import { useEffect, useMemo, useRef, useState } from "react";
import {
  allNoEffect,
  barShares,
  confusionCellLabel,
  pctSure,
  percentileText,
  scatterPoints,
  scatterRange,
  type MistakeEntry,
  type MistakeList,
  type RegMistakeEntry,
  type RegMistakeList,
} from "../data/errors";
import { errorSentence } from "../data/boundary";
import { fmtAmount, isSvmModel, PLATT_NOTE, SVM_SWAP_NOTE } from "../data/leaderboard";
import EngineNote from "./EngineNote";
import type { ErrorExplorerState } from "../scenes/useErrorExplorer";
import type { CellValue, ErrorSummary, PredictRowPayload, RegErrorSummary, RegPredictRowPayload } from "../worker/protocol";
import Explainer from "./Explainer";
import InfoTip from "./InfoTip";

const fmt = (n: number) => n.toLocaleString("en-US");
const show = (v: CellValue | undefined) => (v === null || v === undefined ? "(missing)" : typeof v === "number" ? String(Number(v.toPrecision(6))) : v);

const NEIGHBOUR_NOTE = "Similar in all columns; they may look far apart in this 3D squeeze.";
const CONFUSION_MAX = 12;

function MistakeButton({ m, active, onOpen, disabled }: { m: MistakeEntry; active: boolean; onOpen(m: MistakeEntry): void; disabled: boolean }) {
  return (
    <li>
      <button type="button" className={active ? "mistake mistake-on" : "mistake"} disabled={disabled} onClick={() => onOpen(m)}>
        <span>Row {fmt(m.rowId)}</span>
        <span>
          actually <strong>{m.actual}</strong>, predicted <strong>{m.predicted}</strong>
          {m.confidence !== null && <span className="hint"> ({pctSure(m.confidence)})</span>}
        </span>
      </button>
    </li>
  );
}

function SignedBars({ items, positiveHint, negativeHint, format = (v) => v.toFixed(3) }: {
  items: { column: string; effect: number; value?: CellValue }[];
  positiveHint: string;
  negativeHint: string;
  /** How the size of an effect is written (regression: in target units). */
  format?: (abs: number) => string;
}) {
  const shares = barShares(items);
  return (
    <>
      <p className="hint bars-key">
        What the colours mean{" "}
        <InfoTip label="What the colours mean">
          <div>Blue, to the right (+): {positiveHint}</div>
          <div>Orange, to the left (−): {negativeHint}</div>
        </InfoTip>
      </p>
      <ul className="signed-bars">
        {items.map((c, i) => (
          <li key={c.column}>
            <span className="bar-label">
              {c.column}
              {"value" in c && <span className="hint"> = {show(c.value)}</span>}
            </span>
            <span className="bar-track">
              <span className={c.effect >= 0 ? "bar bar-pos" : "bar bar-neg"} style={{ width: `${(shares[i] * 50).toFixed(1)}%` }} />
            </span>
            <span className="bar-value">
              {c.effect >= 0 ? "+" : "−"}
              {format(Math.abs(c.effect))}
            </span>
          </li>
        ))}
      </ul>
    </>
  );
}

function Explanation({ p, seen, modelLabel }: { p: PredictRowPayload; seen: boolean; modelLabel: string }) {
  const [showGlobal, setShowGlobal] = useState(false);
  const wrong = p.actual !== undefined && p.actual !== p.predicted;
  const sure = p.proba?.[p.predicted];
  const cols = p.neighbours.length ? Object.keys(p.neighbours[0].values) : [];
  const linear = p.method === "linear_contribution";
  return (
    <div className="explain">
      <p className={wrong ? "row-pred row-pred-wrong" : "row-pred"}>
        <strong>Row {p.rowId !== undefined ? fmt(p.rowId) : "(new)"}</strong>: {modelLabel} predicted <strong>{p.predicted}</strong>
        {sure !== undefined && ` (${pctSure(sure)})`}
        {p.actual !== undefined && (
          <>
            , actually <strong>{p.actual}</strong> {wrong ? "(wrong)" : "(correct)"}
          </>
        )}
        {seen && <span className="hint"> · seen during training</span>}
      </p>
      {p.proba && Object.keys(p.proba).length > 2 && (
        <p className="hint">
          Probabilities:{" "}
          {Object.entries(p.proba)
            .sort((a, b) => b[1] - a[1])
            .map(([c, v]) => `${c} ${(v * 100).toFixed(0)}%`)
            .join(", ")}
        </p>
      )}
      {p.proba && isSvmModel(p.modelId) && <p className="hint platt-note">{PLATT_NOTE}</p>}

      <h4>The 5 most similar training rows</h4>
      <p className="hint">
        {p.neighbourSummary}. Nearest neighbours in all columns (after Fathom&apos;s preprocessing), training rows only. {NEIGHBOUR_NOTE}
      </p>
      <div className="table-scroll">
        <table className="columns neighbours">
          <thead>
            <tr>
              <th>Row</th>
              <th>Distance</th>
              <th>Label</th>
              <th>Model says</th>
              {cols.map((c) => (
                <th key={c}>{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr className="is-target">
              <th scope="row">This row</th>
              <td>–</td>
              <td>{p.actual ?? "?"}</td>
              <td>{p.predicted}</td>
              {cols.map((c) => (
                <td key={c}>{show(p.rowValues[c])}</td>
              ))}
            </tr>
            {p.neighbours.map((n) => (
              <tr key={n.rowId}>
                <th scope="row">{fmt(n.rowId)}</th>
                <td>{n.distance.toFixed(2)}</td>
                <td>{n.actual}</td>
                <td className={n.predicted !== n.actual ? "cell-wrong" : undefined}>{n.predicted}</td>
                {cols.map((c) => (
                  <td key={c}>{show(n.values[c])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="hint">Columns shown: the {cols.length} that differ most between this row and its neighbours.</p>

      <h4>Why this prediction</h4>
      <p className="hint">
        <strong>Method: {p.methodLabel}.</strong>{" "}
        {linear
          ? `Each bar is the column's weight times its rescaled value. Bars to the right pushed the model towards ${p.predicted}; bars to the left pushed it away. Category parts are added back into their column.`
          : `Fathom put each column back to a typical training value (middle number or most common category), one at a time, and asked the model again. A bar is how much the chance of ${p.predicted} dropped: to the right, this value supported ${p.predicted}; to the left, it held it back. The columns work together, so this is an approximation.`}
        {isSvmModel(p.modelId) && ` ${SVM_SWAP_NOTE}`}
      </p>
      <EngineNote modelId={p.modelId} />
      {allNoEffect(p.contributions) ? (
        <p className="notice">
          {linear
            ? "No column pushes this prediction either way."
            : `Replacing any single column with a typical value doesn't change this prediction: this row already looks typical to the model, or several columns only matter together.`}
        </p>
      ) : (
        <SignedBars items={p.contributions} positiveHint={`Pushed towards ${p.predicted}`} negativeHint={`Pushed away from ${p.predicted}`} />
      )}

      {p.globalImportance && p.globalImportance.length > 0 && (
        <div className="global-importance">
          <button type="button" className="link" aria-expanded={showGlobal} onClick={() => setShowGlobal((s) => !s)}>
            {showGlobal ? "▾" : "▸"} What {modelLabel} relies on overall
          </button>
          {showGlobal && (
            <>
              <p className="hint">
                <strong>Method: Permutation importance on held-out rows.</strong> Fathom shuffles one column at a time among the held-out rows
                (at most 2,000) and measures how much accuracy drops, 5 times each. A bar near zero means the model barely uses that column.
              </p>
              <SignedBars
                items={p.globalImportance.map((g) => ({ column: g.column, effect: g.mean }))}
                positiveHint="Accuracy drops when this column is shuffled"
                negativeHint="Accuracy slightly rises when shuffled: the model doesn't use it"
              />
            </>
          )}
        </div>
      )}
    </div>
  );
}

function Confusion({ e }: { e: ErrorSummary }) {
  if (e.classes.length > CONFUSION_MAX) {
    return <p className="hint">The confusion table is hidden: this model has {e.classes.length} classes (more than {CONFUSION_MAX}).</p>;
  }
  const total = e.confusion.reduce((s, r) => s + r.reduce((a, b) => a + b, 0), 0);
  return (
    <div className="table-scroll">
      <table className="columns confusion">
        <caption className="hint">
          Held-out rows ({fmt(total)}): each row of the table is the real class, each column what the model predicted. The diagonal is
          correct.
        </caption>
        <thead>
          <tr>
            <th />
            {e.classes.map((c) => (
              <th key={c} scope="col">
                Predicted {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {e.confusion.map((row, a) => (
            <tr key={e.classes[a]}>
              <th scope="row">Actually {e.classes[a]}</th>
              {row.map((v, p) => (
                <td key={p} className={a === p ? "cell-right" : v > 0 ? "cell-wrong" : undefined} title={confusionCellLabel(e.classes[a], e.classes[p], v)}>
                  {fmt(v)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function ErrorPanel({ explorer, list, errors, modelId, labelOf, boundaryOn, onOpen }: {
  explorer: ErrorExplorerState;
  list: MistakeList;
  errors: ErrorSummary | undefined;
  modelId: string | null;
  /** A model's display name. */
  labelOf(modelId: string): string;
  /** Training-row mistakes need the boundary's predictions for the drawn points. */
  boundaryOn: boolean;
  onOpen(m: MistakeEntry): void;
}) {
  const st = explorer.state;
  const target = st.kind === "closed" ? null : st.target;
  const disabled = explorer.blocked !== null;
  const holdout = list.entries.slice(0, list.holdoutShown);
  const train = list.entries.slice(list.holdoutShown);
  const modelLabel = modelId ? labelOf(modelId) : "";
  const staleModel = target !== null && modelId !== null && target.modelId !== modelId;
  return (
    <section className="error-explorer" aria-label="Error explorer">
      <h3>Error explorer{modelId && `: ${modelLabel}`}</h3>
      <Explainer scene="errors" />
      <p className="hint">
        Click a row below, or a glowing point in the 3D view (tick “Mark its mistakes” first). Explanations use all your columns, not the 3D picture.
        Pick the model with the Model menu above.
      </p>
      {explorer.blocked && <p className="hint">{explorer.blocked}</p>}
      <div className="error-grid">
        <div className="mistakes">
          <h4>Mistakes on held-out rows</h4>
          {!errors ? (
            <p className="hint">No mistake list for this model.</p>
          ) : holdout.length === 0 ? (
            <p className="hint">This model gets every held-out row right.</p>
          ) : (
            <>
              <p className="hint">
                {list.holdoutTotal > list.holdoutShown ? `The ${fmt(list.holdoutShown)} most confident of ${fmt(list.holdoutTotal)}` : `All ${fmt(list.holdoutTotal)}`}, most
                confidently wrong first. These rows were never used for training.
              </p>
              <ul className="mistake-list">
                {holdout.map((m) => (
                  <MistakeButton key={`h${m.rowId}`} m={m} active={target?.rowId === m.rowId} onOpen={onOpen} disabled={disabled} />
                ))}
              </ul>
            </>
          )}
          <h4>Seen during training</h4>
          {!boundaryOn || list.trainTotal === null ? (
            <p className="hint">Tick “Mark its mistakes in the 3D view” to also list the drawn training rows this model gets wrong.</p>
          ) : list.trainTotal === 0 ? (
            <p className="hint">No drawn training row is wrong.</p>
          ) : (
            <>
              <p className="hint">
                {list.trainTotal > list.trainShown ? `${fmt(list.trainShown)} of ${fmt(list.trainTotal)}` : `All ${fmt(list.trainTotal)}`} drawn training rows it gets wrong,
                by row number. The model learned from these, so mistakes here are rarer and less telling.
              </p>
              <ul className="mistake-list">
                {train.map((m) => (
                  <MistakeButton key={`t${m.rowId}`} m={m} active={target?.rowId === m.rowId} onOpen={onOpen} disabled={disabled} />
                ))}
              </ul>
            </>
          )}
        </div>
        <div className="explain-pane">
          {st.kind === "closed" && <p className="hint">Pick a mistake to see why the model made it.</p>}
          {st.kind === "loading" && (
            <p className="busy" role="status">
              Explaining row {fmt(st.target.rowId)}…
            </p>
          )}
          {st.kind === "error" && <p className="error">Couldn&apos;t explain row {fmt(st.target.rowId)}: {st.message}</p>}
          {st.kind === "done" && (
            <>
              <div className="explain-head">
                <button type="button" className="close" onClick={explorer.close} aria-label="Close the explanation">
                  ×
                </button>
              </div>
              {staleModel && (
                <p className="notice">
                  This explanation is for another model.{" "}
                  <button type="button" disabled={disabled} onClick={() => modelId && explorer.open({ ...st.target, modelId })}>
                    Explain row {fmt(st.target.rowId)} with {modelLabel}
                  </button>
                </p>
              )}
              {st.payload.task !== "regression" && <Explanation p={st.payload} seen={st.target.seen} modelLabel={labelOf(st.payload.modelId)} />}
            </>
          )}
          {errors && (
            <>
              <h4>Right and wrong, by class</h4>
              <Confusion e={errors} />
            </>
          )}
        </div>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------- M10b: regression

function RegMistakeButton({ m, active, onOpen, disabled }: { m: RegMistakeEntry; active: boolean; onOpen(m: RegMistakeEntry): void; disabled: boolean }) {
  return (
    <li>
      <button type="button" className={active ? "mistake mistake-on" : "mistake"} disabled={disabled} onClick={() => onOpen(m)}>
        <span>Row {fmt(m.rowId)}</span>
        <span>{errorSentence(m.predicted, m.actual)}</span>
      </button>
    </li>
  );
}

function RegExplanation({ p, seen, modelLabel, targetName }: { p: RegPredictRowPayload; seen: boolean; modelLabel: string; targetName: string }) {
  const [showGlobal, setShowGlobal] = useState(false);
  const cols = p.neighbours.length ? Object.keys(p.neighbours[0].values) : [];
  const linear = p.method === "linear_contribution";
  return (
    <div className="explain">
      <p className="row-pred">
        <strong>Row {p.rowId !== undefined ? fmt(p.rowId) : "(new)"}</strong>: {modelLabel} predicted{" "}
        <strong>
          {targetName} = {fmtAmount(p.predicted)}
        </strong>
        {p.actual !== undefined && <> ({errorSentence(p.predicted, p.actual).replace(/^Predicted [^,]+, /, "")})</>}
        {seen && <span className="hint"> · seen during training</span>}
      </p>
      <p className="hint">{percentileText(p.percentile)} (by their actual {targetName}).</p>

      <h4>The 5 most similar training rows</h4>
      <p className="hint">
        {p.neighbourSummary}. Nearest neighbours in all columns (after Fathom&apos;s preprocessing), training rows only. {NEIGHBOUR_NOTE}
      </p>
      <div className="table-scroll">
        <table className="columns neighbours">
          <thead>
            <tr>
              <th>Row</th>
              <th>Distance</th>
              <th>Actual</th>
              <th>Model says</th>
              {cols.map((c) => (
                <th key={c}>{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr className="is-target">
              <th scope="row">This row</th>
              <td>–</td>
              <td>{p.actual !== undefined ? fmtAmount(p.actual) : "?"}</td>
              <td>{fmtAmount(p.predicted)}</td>
              {cols.map((c) => (
                <td key={c}>{show(p.rowValues[c])}</td>
              ))}
            </tr>
            {p.neighbours.map((n) => (
              <tr key={n.rowId}>
                <th scope="row">{fmt(n.rowId)}</th>
                <td>{n.distance.toFixed(2)}</td>
                <td>{fmtAmount(n.actual)}</td>
                <td>{fmtAmount(n.predicted)}</td>
                {cols.map((c) => (
                  <td key={c}>{show(n.values[c])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="hint">Columns shown: the {cols.length} that differ most between this row and its neighbours.</p>

      <h4>Why this prediction</h4>
      <p className="hint">
        <strong>Method: {p.methodLabel}.</strong>{" "}
        {linear
          ? `Each bar is the column's weight times its rescaled value, in ${targetName} units: "+12.3" means this value adds 12.3 to the prediction. The bars plus a starting value of ${fmtAmount(p.intercept ?? NaN)} add up to the prediction exactly. Category parts are added back into their column.`
          : `Fathom put each column back to a typical training value (middle number or most common category), one at a time, and asked the model again. A bar is how much the prediction changed, in ${targetName} units: to the right, this value raised the prediction; to the left, it lowered it. The columns work together, so this is an approximation.`}
        {isSvmModel(p.modelId) && ` ${SVM_SWAP_NOTE}`}
      </p>
      <EngineNote modelId={p.modelId} />
      {allNoEffect(p.contributions) ? (
        <p className="notice">
          {linear
            ? "No column moves this prediction either way."
            : "Replacing any single column with a typical value doesn't change this prediction: this row already looks typical to the model, or several columns only matter together."}
        </p>
      ) : (
        <SignedBars items={p.contributions} positiveHint="Raised the prediction" negativeHint="Lowered the prediction" format={fmtAmount} />
      )}

      {p.globalImportance && p.globalImportance.length > 0 && (
        <div className="global-importance">
          <button type="button" className="link" aria-expanded={showGlobal} onClick={() => setShowGlobal((s) => !s)}>
            {showGlobal ? "▾" : "▸"} What {modelLabel} relies on overall
          </button>
          {showGlobal && (
            <>
              <p className="hint">
                <strong>Method: {p.importanceLabel ?? "Permutation importance on held-out rows (increase in RMSE)"}.</strong> Fathom shuffles one
                column at a time among the held-out rows (at most 2,000) and measures how much the RMSE (the typical size of an error, in{" "}
                {targetName} units) grows, 5 times each. A bar near zero means the model barely uses that column.
              </p>
              <SignedBars
                items={p.globalImportance.map((g) => ({ column: g.column, effect: g.mean }))}
                positiveHint="Errors grow when this column is shuffled"
                negativeHint="Errors shrink slightly when shuffled: the model doesn't use it"
                format={fmtAmount}
              />
            </>
          )}
        </div>
      )}
    </div>
  );
}

const SCATTER_SIZE = 320;
const SCATTER_PAD = 40;

/** Predicted vs actual for held-out rows: a canvas (at most 2,000 points) with the "predicted = actual" diagonal. */
export function PredVsActual({ errors, targetName }: { errors: RegErrorSummary; targetName: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const pts = useMemo(() => scatterPoints(errors), [errors]);
  const [lo, hi] = useMemo(() => scatterRange(pts), [pts]);
  const [hover, setHover] = useState<number | null>(null);
  const size = SCATTER_SIZE;
  const inner = size - SCATTER_PAD - 12;
  const toX = (v: number) => SCATTER_PAD + ((v - lo) / (hi - lo)) * inner;
  const toY = (v: number) => 12 + inner - ((v - lo) / (hi - lo)) * inner;

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const css = getComputedStyle(canvas);
    const token = (name: string, fallback: string) => css.getPropertyValue(name).trim() || fallback;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);
    const x0 = SCATTER_PAD;
    const y1 = 12 + inner;
    ctx.strokeStyle = token("--line-strong", "#4a7f8c");
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x0, 12);
    ctx.lineTo(x0, y1);
    ctx.lineTo(x0 + inner, y1);
    ctx.stroke();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = token("--ink-dim", "#b3c7d0");
    ctx.beginPath();
    ctx.moveTo(toX(lo), toY(lo));
    ctx.lineTo(toX(hi), toY(hi));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = pts.actual.length > 500 ? 0.45 : 0.75;
    ctx.fillStyle = token("--accent", "#5ec8e5");
    for (let i = 0; i < pts.actual.length; i++) {
      ctx.beginPath();
      ctx.arc(toX(pts.actual[i]), toY(pts.predicted[i]), 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    if (hover !== null) {
      ctx.strokeStyle = token("--ink", "#e6f0f4");
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(toX(pts.actual[hover]), toY(pts.predicted[hover]), 5, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.fillStyle = token("--ink-dim", "#b3c7d0");
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(fmtAmount(lo), x0, y1 + 14);
    ctx.textAlign = "right";
    ctx.fillText(fmtAmount(hi), x0 + inner, y1 + 14);
    ctx.save();
    ctx.translate(x0 - 6, y1);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "left";
    ctx.fillText(fmtAmount(lo), 0, 0);
    ctx.textAlign = "right";
    ctx.fillText(fmtAmount(hi), inner, 0);
    ctx.restore();
    // toX/toY are rebuilt from lo, hi and inner, which are dependencies already.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pts, lo, hi, inner, size, hover]);

  const onMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * size;
    const y = ((e.clientY - r.top) / r.height) * size;
    let best: number | null = null;
    let bestD = 10 * 10;
    for (let i = 0; i < pts.actual.length; i++) {
      const d = (toX(pts.actual[i]) - x) ** 2 + (toY(pts.predicted[i]) - y) ** 2;
      if (d < bestD) {
        best = i;
        bestD = d;
      }
    }
    setHover(best);
  };

  return (
    <figure className="pred-vs-actual">
      <span className="pva-axis-y">↑ Predicted {targetName}</span>
      <div className="pva-stage" style={{ width: size }}>
        <canvas
          ref={ref}
          style={{ width: size, height: size }}
          role="img"
          aria-label={`Predicted against actual ${targetName} for ${pts.actual.length} held-out rows`}
          onPointerMove={onMove}
          onPointerLeave={() => setHover(null)}
        />
        <span className="pva-axis pva-axis-x">Actual {targetName} →</span>
        {hover !== null && (
          <div className="cloud-tooltip" style={{ left: toX(pts.actual[hover]) + 10, top: toY(pts.predicted[hover]) + 10 }}>
            Row {fmt(pts.rowIds[hover])}: {errorSentence(pts.predicted[hover], pts.actual[hover])}
          </div>
        )}
      </div>
      <figcaption className="hint">
        {fmt(pts.actual.length)} held-out rows (never used for training). Dots on the dashed line were predicted exactly; above it, too high; below
        it, too low. MAE {fmtAmount(errors.mae)} (average size of an error), RMSE {fmtAmount(errors.rmse)} (large errors count extra), median
        error {fmtAmount(errors.medianAbsError)}, all in {targetName} units.
      </figcaption>
    </figure>
  );
}

export function RegErrorPanel({ explorer, list, errors, modelId, labelOf, surfaceOn, targetName, onOpen }: {
  explorer: ErrorExplorerState;
  list: RegMistakeList;
  errors: RegErrorSummary | undefined;
  modelId: string | null;
  labelOf(modelId: string): string;
  /** Training-row errors need the surface's predictions for the drawn points. */
  surfaceOn: boolean;
  targetName: string;
  onOpen(m: RegMistakeEntry): void;
}) {
  const st = explorer.state;
  const target = st.kind === "closed" ? null : st.target;
  const disabled = explorer.blocked !== null;
  const holdout = list.entries.slice(0, list.holdoutShown);
  const train = list.entries.slice(list.holdoutShown);
  const modelLabel = modelId ? labelOf(modelId) : "";
  const staleModel = target !== null && modelId !== null && target.modelId !== modelId;
  return (
    <section className="error-explorer" aria-label="Error explorer">
      <h3>Error explorer{modelId && `: ${modelLabel}`}</h3>
      <Explainer scene="errors" />
      <p className="hint">
        Click a row below, or a glowing point in the 3D view (tick “Mark its largest errors” first). Errors are in {targetName} units, and explanations use all
        your columns, not the 3D picture. Pick the model with the Model menu above.
      </p>
      {explorer.blocked && <p className="hint">{explorer.blocked}</p>}
      <div className="error-grid">
        <div className="mistakes">
          <h4>Largest errors on held-out rows</h4>
          {!errors ? (
            <p className="hint">No error list for this model.</p>
          ) : (
            <>
              <p className="hint">
                The {fmt(list.holdoutShown)} held-out rows with the largest errors, worst first. These rows were never used for training.
              </p>
              <ul className="mistake-list">
                {holdout.map((m) => (
                  <RegMistakeButton key={`h${m.rowId}`} m={m} active={target?.rowId === m.rowId} onOpen={onOpen} disabled={disabled} />
                ))}
              </ul>
            </>
          )}
          <h4>Seen during training</h4>
          {!surfaceOn || list.trainTotal === null ? (
            <p className="hint">Tick “Mark its largest errors in the 3D view” to also list the drawn training rows with the largest errors.</p>
          ) : (
            <>
              <p className="hint">
                The {fmt(list.trainShown)} drawn training rows (of {fmt(list.trainTotal)}) with the largest errors. The model learned from these, so
                its errors here are usually smaller and less telling.
              </p>
              <ul className="mistake-list">
                {train.map((m) => (
                  <RegMistakeButton key={`t${m.rowId}`} m={m} active={target?.rowId === m.rowId} onOpen={onOpen} disabled={disabled} />
                ))}
              </ul>
            </>
          )}
        </div>
        <div className="explain-pane">
          {st.kind === "closed" && <p className="hint">Pick a row to see why the model predicted what it did.</p>}
          {st.kind === "loading" && (
            <p className="busy" role="status">
              Explaining row {fmt(st.target.rowId)}…
            </p>
          )}
          {st.kind === "error" && <p className="error">Couldn&apos;t explain row {fmt(st.target.rowId)}: {st.message}</p>}
          {st.kind === "done" && (
            <>
              <div className="explain-head">
                <button type="button" className="close" onClick={explorer.close} aria-label="Close the explanation">
                  ×
                </button>
              </div>
              {staleModel && (
                <p className="notice">
                  This explanation is for another model.{" "}
                  <button type="button" disabled={disabled} onClick={() => modelId && explorer.open({ ...st.target, modelId })}>
                    Explain row {fmt(st.target.rowId)} with {modelLabel}
                  </button>
                </p>
              )}
              {st.payload.task === "regression" && (
                <RegExplanation p={st.payload} seen={st.target.seen} modelLabel={labelOf(st.payload.modelId)} targetName={targetName} />
              )}
            </>
          )}
          {errors && (
            <>
              <h4>Predicted against actual</h4>
              <PredVsActual errors={errors} targetName={targetName} />
            </>
          )}
        </div>
      </div>
    </section>
  );
}
