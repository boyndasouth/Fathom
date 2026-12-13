// M6a: the error explorer's panel under the 3D view: the mistakes list, one row's explanation
// (prediction, similar rows, what pushed the prediction, overall importance) and the confusion matrix.
// Every number is labelled with the method that produced it.
import { useState } from "react";
import { allNoEffect, barShares, confusionCellLabel, pctSure, type MistakeEntry, type MistakeList } from "../data/errors";
import type { ErrorExplorerState } from "../scenes/useErrorExplorer";
import type { CellValue, ErrorSummary, PredictRowPayload } from "../worker/protocol";
import Explainer from "./Explainer";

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

function SignedBars({ items, positiveHint, negativeHint }: { items: { column: string; effect: number; value?: CellValue }[]; positiveHint: string; negativeHint: string }) {
  const shares = barShares(items);
  return (
    <ul className="signed-bars">
      {items.map((c, i) => (
        <li key={c.column} title={c.effect >= 0 ? positiveHint : negativeHint}>
          <span className="bar-label">
            {c.column}
            {"value" in c && <span className="hint"> = {show(c.value)}</span>}
          </span>
          <span className="bar-track">
            <span className={c.effect >= 0 ? "bar bar-pos" : "bar bar-neg"} style={{ width: `${(shares[i] * 50).toFixed(1)}%` }} />
          </span>
          <span className="bar-value">
            {c.effect >= 0 ? "+" : "−"}
            {Math.abs(c.effect).toFixed(3)}
          </span>
        </li>
      ))}
    </ul>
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
      </p>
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
        Click a glowing point in the 3D view (turn on decision boundaries) or a row below. Explanations use all your columns, not the 3D picture.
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
            <p className="hint">Turn on decision boundaries to also list the drawn training rows this model gets wrong.</p>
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
              <Explanation p={st.payload} seen={st.target.seen} modelLabel={labelOf(st.payload.modelId)} />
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
