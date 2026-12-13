// Loading screen for Python (M8a): the steps, a progress bar and the elapsed time. The rest of the page
// stays usable meanwhile: a CSV can be dropped and profiled while Python loads.
import { useOffline } from "../offline/offline";
import { downloadNote, LOAD_STEPS, stepStates } from "./loadingProgress";

export default function LoadingPanel({ stage, pct, elapsed }: { stage: string; pct: number; elapsed: number }) {
  const cached = useOffline((s) => s.status !== "not_cached");
  const states = stepStates(pct);
  return (
    <div className="loading-panel">
      <p>
        <strong>Loading Python…</strong> {elapsed.toFixed(1)} s <span className="stage">({stage})</span>
      </p>
      <progress max={100} value={Math.max(2, Math.min(100, pct))} aria-label="Python loading progress" />
      <ol className="load-steps">
        {LOAD_STEPS.map((s, i) => (
          <li key={s.id} className={`load-${states[i]}`}>
            <span aria-hidden="true">{states[i] === "done" ? "✓" : states[i] === "current" ? "…" : "·"}</span> {s.label}
          </li>
        ))}
      </ol>
      <p className="hint">{downloadNote(cached)} You can load a file now; training starts once Python is ready.</p>
    </div>
  );
}
