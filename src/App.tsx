import { useEffect, useState } from "react";
import { isEvt, type Req } from "./worker/protocol";

type Status =
  | { kind: "loading"; stage: string }
  | { kind: "ready"; pyodideVersion: string; sklearnVersion: string | null }
  | { kind: "error"; message: string };

export default function App() {
  const [status, setStatus] = useState<Status>({ kind: "loading", stage: "Starting" });
  const [elapsed, setElapsed] = useState(0);

  // Start the worker once per mount; terminate it on unmount (StrictMode mounts twice in dev).
  useEffect(() => {
    const worker = new Worker(new URL("./worker/pyodide.worker.ts", import.meta.url), {
      type: "module",
    });
    let sklearnVersion: string | null = null;

    worker.onmessage = (e: MessageEvent<unknown>) => {
      const evt = e.data;
      if (!isEvt(evt)) {
        console.warn("Ignoring unknown message from worker", evt);
        return;
      }
      switch (evt.type) {
        case "progress": {
          const m = /^Imported scikit-learn (\S+)$/.exec(evt.stage);
          if (m) sklearnVersion = m[1];
          setStatus({ kind: "loading", stage: evt.stage });
          break;
        }
        case "ready":
          setStatus({ kind: "ready", pyodideVersion: evt.pyodideVersion, sklearnVersion });
          break;
        case "error":
          setStatus({ kind: "error", message: evt.message });
          break;
        case "result":
          break;
      }
    };
    worker.onerror = (e) => setStatus({ kind: "error", message: e.message || "The Python worker crashed." });

    const init: Req = { type: "init" };
    worker.postMessage(init);
    return () => worker.terminate();
  }, []);

  // Elapsed-seconds timer while loading. If this keeps ticking, the UI is not blocked.
  useEffect(() => {
    if (status.kind !== "loading") return;
    const start = performance.now();
    const t = setInterval(() => setElapsed((performance.now() - start) / 1000), 100);
    return () => clearInterval(t);
  }, [status.kind]);

  return (
    <main>
      <h1>Fathom</h1>
      <p className="tagline">Don't just trust your model. Fathom it.</p>
      <p className={`status status-${status.kind}`} role="status" aria-live="polite">
        {status.kind === "loading" && (
          <>
            Loading Python… {elapsed.toFixed(1)} s <span className="stage">({status.stage})</span>
          </>
        )}
        {status.kind === "ready" && (
          <>
            Python ready (Pyodide {status.pyodideVersion}, scikit-learn {status.sklearnVersion ?? "unknown"})
            {" "}in {elapsed.toFixed(1)} s
          </>
        )}
        {status.kind === "error" && <>Python failed to load: {status.message}</>}
      </p>
    </main>
  );
}
