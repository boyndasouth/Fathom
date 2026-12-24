// "Explore your data": asks Python for the projections and shows the 3D data cloud (M4).
// The 3D code (three.js) is loaded only when the user opens this panel.
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { UMAP_MAX_POINTS } from "../data/cloud";
import { activeTask } from "../data/task";
import type { CloudView, UmapState } from "../scenes/DataCloud";
import { pythonBusy, useStore, type PreflightState } from "../state/store";
import { newJobId, runJob } from "../worker/client";
import { isAnyProjectPayload, type AnyProjectPayload, type ProjectMethod } from "../worker/protocol";
import { runUmap, type UmapRun } from "../worker/umapClient";
import Explainer from "./Explainer";
import { cloudHint, useExploreTab } from "./exploreState";

const DataCloud = lazy(() => import("../scenes/DataCloud"));

type PcaState =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "done"; payload: AnyProjectPayload }
  | { kind: "error"; message: string };

const TRAINING_NOTE = "Training or tuning is running, so the UMAP layout waits until it finishes (both would compete for your processor).";

async function fetchProjection(method: ProjectMethod): Promise<AnyProjectPayload> {
  const payload = await runJob({ type: "project", id: newJobId(`project-${method}`), method, dims: 3 });
  // M10b: a regression projection carries target values instead of classes.
  if (!isAnyProjectPayload(payload)) throw new Error("Python sent back an unexpected answer for the data cloud.");
  return payload;
}

function Explorer() {
  const seed = useStore((s) => s.seed);
  const worker = useStore((s) => s.workerStatus);
  const training = useStore(pythonBusy);
  const regression = useStore(activeTask) === "regression";
  const [pca, setPca] = useState<PcaState>({ kind: "idle" });
  const [umap, setUmap] = useState<UmapState>({ kind: "idle" });
  const [view, setView] = useState<CloudView>("pca");
  const umapRun = useRef<UmapRun | null>(null);
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    useExploreTab.getState().setTab("data"); // new checks start at the first tab
    return () => {
      alive.current = false;
      umapRun.current?.cancel();
    };
  }, []);

  const open = useCallback(async () => {
    setPca({ kind: "loading" });
    try {
      const payload = await fetchProjection("pca");
      if (alive.current) setPca({ kind: "done", payload });
    } catch (err) {
      if (alive.current) setPca({ kind: "error", message: err instanceof Error ? err.message : String(err) });
    }
  }, []);

  // UMAP starts only when asked for, and never while a model search is running.
  const umapStarted = useRef(false);
  const startUmap = useCallback(
    async (base: AnyProjectPayload) => {
      if (umapStarted.current || pythonBusy(useStore.getState())) return;
      umapStarted.current = true;
      setUmap({ kind: "running", stage: "Preparing the features", pct: 0 });
      try {
        const input = await fetchProjection("umap");
        // Same seed and data: Python picks the same display rows for both views.
        if (input.n !== base.n || input.rowIds.some((id, i) => id !== base.rowIds[i])) {
          throw new Error("the UMAP rows don't match the PCA rows. Run the checks again.");
        }
        if (!alive.current) return;
        const m = Math.min(input.n, UMAP_MAX_POINTS);
        const run = runUmap(input.values, m, input.dims, seed, (stage, pct) => {
          if (alive.current) setUmap({ kind: "running", stage, pct });
        });
        umapRun.current = run;
        const { coords, ms } = await run.promise;
        console.info(`[fathom] UMAP laid out ${m.toLocaleString("en-US")} points in ${(ms / 1000).toFixed(1)} s`);
        if (alive.current) setUmap({ kind: "done", coords, n: m, ms });
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        if (alive.current && message !== "cancelled") setUmap({ kind: "error", message });
      }
    },
    [seed],
  );

  const chooseView = useCallback(
    (v: CloudView) => {
      setView(v);
      if (v === "umap" && pca.kind === "done") void startUmap(pca.payload);
    },
    [pca, startUmap],
  );

  // UMAP was asked for during training: start it as soon as training ends.
  useEffect(() => {
    if (view !== "umap" || pca.kind !== "done") return;
    const base = pca.payload;
    return useStore.subscribe((s) => {
      if (!pythonBusy(s)) void startUmap(base);
    });
  }, [view, pca, startUmap]);

  const intro = (
    <>
      <p className="hint">{cloudHint(regression)}</p>
      <Explainer scene="cloud" />
    </>
  );
  if (pca.kind === "idle" || pca.kind === "error") {
    let blocked: string | null = null;
    if (worker.kind !== "ready") blocked = "Python isn't ready.";
    else if (training) blocked = "Wait for training or tuning to finish (Python is busy).";
    return (
      <>
        {intro}
        <button type="button" className="primary" disabled={blocked !== null} onClick={() => void open()}>
          Explore your data
        </button>
        {blocked && <span className="hint">{blocked}</span>}
        {pca.kind === "error" && (
          <p className="error" role="alert">
            Couldn't build the data cloud: {pca.message}
          </p>
        )}
      </>
    );
  }
  if (pca.kind === "loading") {
    return (
      <p className="busy" role="status">
        Preparing your rows for the 3D view…
      </p>
    );
  }
  return (
    <Suspense fallback={<p className="busy">Loading the 3D viewer…</p>}>
      <DataCloud pca={pca.payload} umap={umap} view={view} onView={chooseView} umapBlocked={training ? TRAINING_NOTE : null} />
    </Suspense>
  );
}

// A fresh explorer for every pre-flight run: new checks may mean new data in Python.
const runIds = new WeakMap<object, number>();
let nextRunId = 0;
const runId = (pf: PreflightState) => {
  if (!runIds.has(pf)) runIds.set(pf, ++nextRunId);
  return runIds.get(pf)!;
};

export default function ExplorePanel() {
  const pf = useStore((s) => s.preflight);
  if (pf.kind !== "done") return null;
  return (
    <section className="explore-panel">
      <Explorer key={runId(pf)} />
    </section>
  );
}
