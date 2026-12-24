// M13a: Python and the table engine (DuckDB) as one small pill. Press it for the loading steps and versions.
// A stall or an error is always shown in full, with what to do next; it can't be folded away.
import { useEffect, useState } from "react";
import { devFail } from "../data/devFlags";
import { useOffline } from "../offline/offline";
import { useStore } from "../state/store";
import { startPython } from "../worker/client";
import { duckdbError, joinText, pythonError } from "./errorText";
import LoadingPanel from "./LoadingPanel";

export default function EngineStatus() {
  const status = useStore((s) => s.workerStatus);
  const db = useStore((s) => s.dbStatus);
  const cached = useOffline((s) => s.status !== "not_cached");
  const [wanted, setWanted] = useState(false);
  const [elapsed, setElapsed] = useState(0);

  // Elapsed-seconds timer while Python loads. If this keeps ticking, the UI is not blocked.
  useEffect(() => {
    if (status.kind !== "loading") return;
    const start = performance.now();
    const t = setInterval(() => setElapsed((performance.now() - start) / 1000), 100);
    return () => clearInterval(t);
  }, [status.kind]);

  const problem = status.kind === "error" || status.kind === "stalled" || db.kind === "error";
  const ready = status.kind === "ready" && db.kind === "ready";
  const state = problem ? "problem" : ready ? "ready" : "loading";
  const open = problem || wanted;
  const pct = status.kind === "loading" ? ` ${Math.round(Math.max(0, Math.min(100, status.pct ?? 0)))}%` : "";
  const label = problem ? "Something needs your attention" : ready ? "Ready" : `Getting ready…${pct}`;

  return (
    <div className={`engine-status engine-${state}`}>
      {/* Says each change once; the percentage is left out so a screen reader isn't interrupted all the time. */}
      <span className="visually-hidden" role="status">
        {problem ? "" : ready ? "Fathom is ready." : "Fathom is getting ready."}
      </span>
      {problem ? (
        <span className="engine-pill">{label}</span>
      ) : (
        <button type="button" className="engine-pill" aria-expanded={open} onClick={() => setWanted((w) => !w)}>
          {label}
        </button>
      )}
      {state === "loading" && !open && !cached && (
        <span className="hint">First visit downloads about 90 MB. You can load a file now.</span>
      )}
      {open && (
        <div className="engine-details" role={problem ? "alert" : undefined}>
          {status.kind === "loading" &&
            (problem ? <p>Python is still loading.</p> : <LoadingPanel stage={status.stage} pct={status.pct ?? 0} elapsed={elapsed} />)}
          {status.kind === "ready" && (
            <p>
              Python ready (Pyodide {status.pyodideVersion}, scikit-learn {status.sklearnVersion}) in {elapsed.toFixed(1)} s
            </p>
          )}
          {status.kind === "error" && (
            <p>
              <span className="error">
                {joinText(
                  pythonError(status.message, {
                    online: navigator.onLine && devFail() !== "offline",
                    cached,
                    loading: true,
                  }),
                )}
              </span>{" "}
              <button type="button" onClick={() => location.reload()}>
                Reload
              </button>
            </p>
          )}
          {status.kind === "stalled" && (
            <p>
              Python is taking too long to load. This is usually a slow download.{" "}
              <button type="button" onClick={() => startPython()}>
                Try again
              </button>
              <span className="stage">Reloading the page also works.</span>
            </p>
          )}
          <p className="stage">
            {db.kind === "loading" && "Table engine (DuckDB) loading…"}
            {db.kind === "ready" && "Table engine (DuckDB) ready"}
            {db.kind === "error" && <span className="error">{joinText(duckdbError(db.message))}</span>}
          </p>
        </div>
      )}
    </div>
  );
}
