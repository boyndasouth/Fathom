import { useEffect, useState } from "react";
import { getDb } from "./data/duckdb";
import { useStore } from "./state/store";
import ColumnTable from "./ui/ColumnTable";
import Dropzone from "./ui/Dropzone";
import SizeWarning from "./ui/SizeWarning";
import TargetPicker from "./ui/TargetPicker";
import { isEvt, type Req } from "./worker/protocol";

export default function App() {
  const status = useStore((s) => s.workerStatus);
  const dbStatus = useStore((s) => s.dbStatus);
  const busy = useStore((s) => s.busy);
  const error = useStore((s) => s.error);
  const [elapsed, setElapsed] = useState(0);

  // Python worker: start once per mount, terminate on unmount (StrictMode mounts twice in dev).
  // It warms up in the background while the user reads the profile. The CSV is not sent yet (M2).
  useEffect(() => {
    const { setWorkerStatus } = useStore.getState();
    const worker = new Worker(new URL("./worker/pyodide.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (e: MessageEvent<unknown>) => {
      const evt = e.data;
      if (!isEvt(evt)) {
        console.warn("Ignoring unknown message from worker", evt);
        return;
      }
      switch (evt.type) {
        case "progress":
          setWorkerStatus({ kind: "loading", stage: evt.stage });
          break;
        case "ready":
          setWorkerStatus({ kind: "ready", pyodideVersion: evt.pyodideVersion, sklearnVersion: evt.sklearnVersion });
          break;
        case "error":
          setWorkerStatus({ kind: "error", message: evt.message });
          break;
        case "result":
          break;
      }
    };
    worker.onerror = (e) => setWorkerStatus({ kind: "error", message: e.message || "The Python worker crashed." });
    const init: Req = { type: "init" };
    worker.postMessage(init);
    return () => worker.terminate();
  }, []);

  // DuckDB: start early in its own worker so it is warm when a file is dropped.
  useEffect(() => {
    const { setDbStatus } = useStore.getState();
    getDb().then(
      () => setDbStatus({ kind: "ready" }),
      (err: unknown) => setDbStatus({ kind: "error", message: err instanceof Error ? err.message : String(err) }),
    );
  }, []);

  // Elapsed-seconds timer while Python loads. If this keeps ticking, the UI is not blocked.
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
            Python ready (Pyodide {status.pyodideVersion}, scikit-learn {status.sklearnVersion}) in{" "}
            {elapsed.toFixed(1)} s
          </>
        )}
        {status.kind === "error" && <>Python failed to load: {status.message}</>}
        <br />
        <span className="stage">
          {dbStatus.kind === "loading" && "Table engine (DuckDB) loading…"}
          {dbStatus.kind === "ready" && "Table engine (DuckDB) ready"}
          {dbStatus.kind === "error" && `Table engine (DuckDB) failed to load: ${dbStatus.message}`}
        </span>
      </p>

      <Dropzone />
      {busy && (
        <p className="busy" role="status">
          {busy}
        </p>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <SizeWarning />
      <TargetPicker />
      <ColumnTable />
    </main>
  );
}
