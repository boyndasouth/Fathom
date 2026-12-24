import { useEffect, useRef, useState } from "react";
import { runChecks } from "../data/checks";
import { MAX_CLASSES } from "../data/profile";
import { useStore } from "../state/store";
import type { ColumnPlan, Finding, Severity } from "../worker/protocol";
import RunDetails from "./RunDetails";
import { findingLines } from "./stageLines";
import { findingsSummary } from "./summary";

const GROUPS: { severity: Severity; label: string; blurb: string }[] = [
  { severity: "high", label: "High", blurb: "Fix these before trusting any model trained on this data." },
  { severity: "warning", label: "Warning", blurb: "Worth a look; these can make scores look better or worse than they really are." },
  { severity: "info", label: "Info", blurb: "Small things, good to know." },
];

const KIND_LABEL: Record<ColumnPlan["kind"], string> = {
  numeric: "Number",
  categorical: "Category",
  date: "Date",
  text: "Text",
};

const ACTION_LABEL: Record<ColumnPlan["action"], string> = {
  impute_scale: "Fill gaps, rescale",
  impute_onehot: "Fill gaps, one yes/no column per category",
  date_parts: "Year, month, day of week",
  drop: "Left out",
};

function FindingCard({ f }: { f: Finding }) {
  return (
    <li className={`finding finding-${f.severity}`}>
      <strong>{f.title}</strong>
      <p>{f.explanation}</p>
      <p>
        <span className="fix-label">Suggested fix:</span> {f.fix}
      </p>
    </li>
  );
}

function ColumnReport({ columns, target }: { columns: ColumnPlan[]; target: string }) {
  const kept = columns.filter((c) => c.action !== "drop").length;
  return (
    <details className="column-plan">
      <summary>
        What we'll do to each column ({kept} used, {columns.length - kept} left out; “{target}” is the target)
      </summary>
      <div className="table-wrap">
        <table className="columns">
          <thead>
            <tr>
              <th>Column</th>
              <th>Looks like</th>
              <th>What happens</th>
              <th>Why</th>
            </tr>
          </thead>
          <tbody>
            {columns.map((c) => (
              <tr key={c.column} className={c.action === "drop" ? "dropped" : undefined}>
                <th scope="row">{c.column}</th>
                <td>{KIND_LABEL[c.kind]}</td>
                <td>{ACTION_LABEL[c.action]}</td>
                <td>{c.reason}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

export default function PreflightPanel() {
  const profile = useStore((s) => s.profile);
  const target = useStore((s) => s.targetColumn);
  const task = useStore((s) => s.taskType);
  const col = useStore((s) => s.profile?.columns.find((c) => c.name === s.targetColumn));
  const worker = useStore((s) => s.workerStatus);
  const busy = useStore((s) => s.busy);
  const seed = useStore((s) => s.seed);
  const pf = useStore((s) => s.preflight);
  // M13b: finished checks shrink to the count and one line per High or Warning finding. New checks shrink again.
  const [openFor, setOpenFor] = useState<unknown>(null);
  const toggleBtn = useRef<HTMLButtonElement>(null);
  const toggled = useRef(false);
  const showAll = openFor === pf;
  useEffect(() => {
    if (toggled.current) toggleBtn.current?.focus({ preventScroll: true });
    toggled.current = false;
  }, [showAll]);
  if (!profile || !target) return null;

  const running = pf.kind === "running";
  let blocked: string | null = null;
  if (worker.kind !== "ready") blocked = "Waiting for Python to finish loading.";
  else if (task === null) blocked = "Pick a target column first.";
  else if (task === "classification" && col?.type === "number" && col.unique > MAX_CLASSES)
    blocked = `“${target}” has more than ${MAX_CLASSES} different values: treat it as numbers (regression), or pick another column.`;
  else if (busy) blocked = "Wait for the file to finish loading.";

  const droppedNote = pf.kind === "done" && pf.droppedMissingTarget > 0 && (
    <p className="notice">
      {pf.droppedMissingTarget.toLocaleString("en-US")} row{pf.droppedMissingTarget === 1 ? " has" : "s have"}{" "}
      no value in “{target}”, so {pf.droppedMissingTarget === 1 ? "it was" : "they were"} left out.
    </p>
  );
  const showAllButton = (
    <button
      type="button"
      ref={toggleBtn}
      aria-expanded={showAll}
      onClick={() => {
        toggled.current = true;
        setOpenFor(showAll ? null : pf);
      }}
    >
      {showAll ? "Show less" : "Show all checks"}
    </button>
  );

  if (pf.kind === "done" && !showAll) {
    return (
      <section className="preflight preflight-short">
        <p className="findings-summary">{findingsSummary(pf.payload.findings)}</p>
        {pf.payload.findings.length === 0 && <p className="hint">These checks catch common mistakes; they can't prove the data is perfect.</p>}
        <ul className="finding-lines">
          {findingLines(pf.payload.findings).map((f, i) => (
            <li key={i} className={`finding finding-${f.severity}`}>
              <strong>{f.label}:</strong> {f.title}
            </li>
          ))}
        </ul>
        {droppedNote}
        {showAllButton}
      </section>
    );
  }

  return (
    <section className="preflight">
      <p className="hint">
        {task === "regression"
          ? "Before training, Fathom looks for common mistakes: a column that gives away the answer, duplicate rows, ID columns, a target with a long tail or extreme values, and test rows that also appear in training. Nothing is changed; you get suggestions."
          : "Before training, Fathom looks for common mistakes: a column that gives away the answer, duplicate rows, ID columns, rare classes, and test rows that also appear in training. Nothing is changed; you get suggestions."}
      </p>
      <button type="button" className="primary" disabled={blocked !== null || running} onClick={() => void runChecks()}>
        {pf.kind === "done" ? "Check again" : "Check my data"}
      </button>
      {pf.kind === "done" && showAllButton}
      {blocked && <span className="hint">{blocked}</span>}

      {pf.kind === "running" && (
        <div className="preflight-progress" role="status" aria-live="polite">
          <progress max={100} value={pf.pct} /> {pf.stage}…
        </div>
      )}
      {pf.kind === "error" && (
        <p className="error" role="alert">
          The checks failed: {pf.message}
        </p>
      )}
      {pf.kind === "done" && (
        <div className="preflight-result">
          {droppedNote}
          {pf.task === "regression" && (
            <p className="hint regression-note">
              Checks for a number target (regression): the “rare classes” check is skipped, because a number target has no
              classes. Fathom checks the spread of “{target}” instead (a long tail, or values far from the rest).
            </p>
          )}
          {pf.payload.findings.length === 0 ? (
            <p className="notice notice-ok">
              <strong>No problems found.</strong> These checks catch common mistakes; they can't prove the data is
              perfect.
            </p>
          ) : (
            <>
              <p className="findings-summary">{findingsSummary(pf.payload.findings)}</p>
              {GROUPS.map((g) => {
                const items = pf.payload.findings.filter((f) => f.severity === g.severity);
                if (items.length === 0) return null;
                return (
                  <div key={g.severity} className={`finding-group group-${g.severity}`}>
                    <h3>
                      {g.label} ({items.length})
                    </h3>
                    <p className="hint">{g.blurb}</p>
                    <ul>
                      {items.map((f, i) => (
                        <FindingCard key={`${f.check}-${i}`} f={f} />
                      ))}
                    </ul>
                  </div>
                );
              })}
            </>
          )}
          <ColumnReport columns={pf.payload.columns} target={target} />
          <RunDetails>
            Checked {pf.payload.rows.toLocaleString("en-US")} rows{pf.sampled ? " (the sample)" : ""} in{" "}
            {(pf.payload.ms / 1000).toFixed(1)} s · seed {seed} · result check code {pf.checkCode} (the same data and
            seed always give the same code)
          </RunDetails>
        </div>
      )}
    </section>
  );
}
