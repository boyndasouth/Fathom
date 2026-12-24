import { useEffect } from "react";
import { getDb } from "./data/duckdb";
import { useStore } from "./state/store";
import ColumnTable from "./ui/ColumnTable";
import Dropzone from "./ui/Dropzone";
import ExplorePanel from "./ui/ExplorePanel";
import ExportPanel from "./ui/ExportPanel";
import OfflinePanel, { UpdateBanner } from "./ui/OfflinePanel";
import Leaderboard from "./ui/Leaderboard";
import TunePanel from "./ui/TunePanel";
import PreflightPanel from "./ui/PreflightPanel";
import SizeWarning from "./ui/SizeWarning";
import TargetPicker from "./ui/TargetPicker";
import { startPython, stopPython } from "./worker/client";
import { devFail } from "./data/devFlags";
import EngineStatus from "./ui/EngineStatus";
import Tour, { TourButton } from "./ui/Tour";
import { capabilityProblem, joinText } from "./ui/errorText";
import DepthGauge from "./ui/DepthGauge";
import DepthZone from "./ui/DepthZone";

// Checked once: without WebAssembly or Web Workers nothing else can run.
const CAPABILITY = capabilityProblem({
  wasm: typeof WebAssembly === "object" && devFail() !== "wasm",
  worker: typeof Worker === "function",
});

export default function App() {
  const busy = useStore((s) => s.busy);
  const error = useStore((s) => s.error);

  // Python worker: start once per mount, terminate on unmount (StrictMode mounts twice in dev).
  // It warms up in the background while the user reads the profile. A watchdog offers
  // "Try again" if loading stalls (see worker/client.ts).
  useEffect(() => {
    if (CAPABILITY) return;
    startPython();
    return () => stopPython();
  }, []);

  // DuckDB: start early in its own worker so it is warm when a file is dropped.
  useEffect(() => {
    const { setDbStatus } = useStore.getState();
    if (CAPABILITY) return;
    if (devFail() === "duckdb") {
      setDbStatus({ kind: "error", message: "Error: dev ?fail=duckdb" });
      return;
    }
    getDb().then(
      () => setDbStatus({ kind: "ready" }),
      (err: unknown) => setDbStatus({ kind: "error", message: err instanceof Error ? err.message : String(err) }),
    );
  }, []);

  return (
    <div className="dive">
      <DepthGauge />
      <main>
        <UpdateBanner />
        <header className="hero">
          <h1>Fathom</h1>
          <p className="tagline">
            Don't just trust your model. Fathom it. <TourButton />
          </p>
          <p className="hero-note">Everything runs in this browser. Your data never leaves your device.</p>
        </header>
        <DepthZone id="surface">
          {CAPABILITY ? (
            <p className="error" role="alert">
              {joinText(CAPABILITY)}
            </p>
          ) : (
            <EngineStatus />
          )}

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
        </DepthZone>
        <DepthZone id="checks">
          <PreflightPanel />
        </DepthZone>
        <DepthZone id="models">
          <Leaderboard />
          <TunePanel />
        </DepthZone>
        <DepthZone id="explore">
          <ExplorePanel />
        </DepthZone>
        <DepthZone id="export">
          <ExportPanel />
        </DepthZone>
        <footer className="seabed">
          <OfflinePanel />
          <p className="build-stamp">Build {__BUILD_COMMIT__}</p>
        </footer>
        <Tour />
      </main>
    </div>
  );
}
