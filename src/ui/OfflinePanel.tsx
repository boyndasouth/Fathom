// "Offline use" (M7b): whether Fathom works offline yet, how much it stores, an "Install app" button,
// and "Prepare for offline" (fetches the ONNX exporter too). The update banner is in UpdateBanner.
import { useEffect } from "react";
import { formatMB, offlineStatusLines } from "../offline/cacheNames";
import { afterPythonReady, prepareForOffline, refreshOffline, useOffline } from "../offline/offline";
import { installApp, useInstall } from "../offline/register";
import { useStore } from "../state/store";

export function UpdateBanner() {
  const ready = useOffline((s) => s.updateReady);
  const apply = useOffline((s) => s.applyUpdate);
  if (!ready || !apply) return null;
  return (
    <p className="update-banner" role="status">
      A new version of Fathom is ready.{" "}
      <button type="button" onClick={apply}>
        Update ready – reload
      </button>
    </p>
  );
}

export default function OfflinePanel() {
  const pythonReady = useStore((s) => s.workerStatus.kind === "ready");
  const dbReady = useStore((s) => s.dbStatus.kind === "ready");
  const o = useOffline();
  const prompt = useInstall((s) => s.prompt);
  const installed = useInstall((s) => s.installed);

  // After Python (and DuckDB) loaded once: make sure their files are cached, ask to keep the storage.
  useEffect(() => {
    if (pythonReady && dbReady) void afterPythonReady();
  }, [pythonReady, dbReady]);

  useEffect(() => {
    void refreshOffline();
  }, []);

  const supported = typeof navigator !== "undefined" && "serviceWorker" in navigator;
  const lines = !supported
    ? ["This browser can't keep Fathom for offline use (no service workers)."]
    : import.meta.env.DEV
      ? ["Offline use is off in development (npm run dev). Use npm run build && npm run preview to test it."]
      : o.error && o.status === "not_cached"
        ? ["Not cached: Fathom couldn't be stored on this device (see below)."]
        : offlineStatusLines(o.status);

  return (
    <section className="offline-panel" aria-labelledby="offline-h">
      <h2 id="offline-h">Offline use</h2>
      <p className={`offline-status offline-${o.status}`} role="status">
        <strong>Offline status:</strong> {lines.join(" ")}
      </p>
      <p className="hint">
        After one visit with internet, Fathom (Python, scikit-learn, the table engine and this page) works without it:
        loading a CSV, checks, training, exploring, exporting the Python scorer and testing a row. Your data is never
        uploaded or stored; reopening the app means loading your CSV again.
      </p>
      {o.usedBytes !== null && (
        <p className="hint">
          Stored on this device for Fathom: {formatMB(o.usedBytes)}
          {o.needed && ` (the Python runtime and table engine are about ${formatMB(o.needed.appBytes)}; the ONNX exporter adds ${formatMB(o.needed.exporterBytes)})`}
          .{" "}
          {o.persisted === true && "The browser will keep it unless you clear site data."}
          {o.persisted === false && "The browser may clear it if the disk gets full."}
        </p>
      )}
      <p className="offline-actions">
        {supported && !import.meta.env.DEV && o.status !== "fully_cached" && (
          <button type="button" onClick={() => void prepareForOffline()} disabled={o.preparing || !o.swActive}>
            {o.preparing ? "Preparing…" : "Prepare for offline (includes the ONNX exporter)"}
          </button>
        )}
        {prompt && !installed && (
          <button type="button" onClick={() => void installApp()}>
            Install app
          </button>
        )}
        {installed && <span className="hint">Running as an installed app.</span>}
      </p>
      {o.error && <p className="error">{o.error}</p>}
    </section>
  );
}
