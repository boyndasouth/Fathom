// M5 boundary state: which model, which mode, the computed grids, and the requests to Python.
// Requests start from user actions only (never from an effect) and never while training runs.
// M10b: the same state drives the regression prediction surface (RegBoundaryPayload).
import { useCallback, useMemo, useRef, useState } from "react";
import { GRID_DEFAULT, GRID_FINE, type BoundaryMode } from "../data/boundary";
import { pythonBusy, useStore } from "../state/store";
import { newJobId, runJob } from "../worker/client";
import {
  isAnyBoundaryPayload,
  taskOf,
  type AnyBoundaryPayload,
  type AnyModelResult,
  type AnyProjectPayload,
  type AnySearchPayload,
} from "../worker/protocol";

export interface BoundaryControlsState {
  /** Trained models, best first (the leaderboard's order). */
  models: AnyModelResult[];
  /** The picked model (defaults to the top-ranked one). */
  modelId: string | null;
  on: boolean;
  mode: BoundaryMode;
  fine: boolean;
  onlyMistakes: boolean;
  /** The boundary (or regression surface) on screen, or null. */
  active: AnyBoundaryPayload | null;
  /** Label of the model being computed, or null. */
  loading: string | null;
  error: string | null;
  /** Why boundaries can't be drawn right now, or null. */
  blocked: string | null;
  setOn(on: boolean): void;
  pick(modelId: string): void;
  setMode(mode: BoundaryMode): void;
  setFine(fine: boolean): void;
  setOnlyMistakes(on: boolean): void;
}

export const gridFor = (mode: BoundaryMode, fine: boolean) => (mode === "boundary" && fine ? GRID_FINE : GRID_DEFAULT);

/** Boundary state for one PCA cloud. Requests start from user actions only, never during training. */
export function useBoundaries(pca: AnyProjectPayload): BoundaryControlsState {
  const search = useStore((s) => s.search);
  const busy = useStore(pythonBusy);
  // Only a search of the same task as the cloud (Python holds one dataset, so they always match).
  const searchPayload: AnySearchPayload | null = search.kind === "done" && taskOf(search.payload) === taskOf(pca) ? search.payload : null;
  // The search run: adding a tuned model changes the payload but not the run (other models are unchanged).
  const runId = search.kind === "done" ? search.runId : null;
  const models = useMemo<AnyModelResult[]>(() => (searchPayload ? (searchPayload.results as AnyModelResult[]).filter((r) => r.status === "done") : []), [searchPayload]);
  const [on, setOnState] = useState(false);
  const [picked, setPicked] = useState<string | null>(null);
  const [mode, setModeState] = useState<BoundaryMode>("boundary");
  const [fine, setFineState] = useState(false);
  const [onlyMistakes, setOnlyMistakes] = useState(false);
  const [shown, setShown] = useState<{ payload: AnyBoundaryPayload; forRun: number } | null>(null);
  const [loading, setLoading] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  // Boundaries already computed for this search, by "modelId:gridSize". A new search empties it.
  const cache = useRef<{ owner: number | null; map: Map<string, AnyBoundaryPayload> }>({ owner: null, map: new Map() });
  const ticket = useRef(0);

  const modelId = models.some((m) => m.modelId === picked) ? picked : (models[0]?.modelId ?? null);
  const blocked =
    busy
      ? "Boundaries wait until training or tuning finishes (Python is busy)."
      : models.length === 0
        ? "Train models first (below), then come back to see how each one splits your data."
        : null;

  const load = useCallback(
    async (id: string | null, g: number) => {
      if (!id || runId === null || pythonBusy(useStore.getState())) return;
      if (cache.current.owner !== runId) cache.current = { owner: runId, map: new Map() };
      const key = `${id}:${g}`;
      const mine = ++ticket.current;
      const hit = cache.current.map.get(key);
      setError(null);
      if (hit) {
        setShown({ payload: hit, forRun: runId });
        setLoading(null);
        return;
      }
      setLoading(models.find((m) => m.modelId === id)?.label ?? id);
      try {
        const payload = await runJob({ type: "boundary", id: newJobId(`boundary-${id}`), modelId: id, gridSize: g });
        if (!isAnyBoundaryPayload(payload, pca.n) || taskOf(payload) !== taskOf(pca)) throw new Error("Python sent back an unexpected answer for the boundary.");
        if (payload.projectionCode !== pca.projectionCode) {
          throw new Error("this boundary was computed for a different data cloud. Close and open the 3D view again.");
        }
        console.info(`[fathom] boundary ${id} at ${g}³ in ${(payload.ms / 1000).toFixed(2)} s, agreement ${(payload.agreement * 100).toFixed(1)}%`);
        cache.current.map.set(key, payload);
        if (mine === ticket.current) setShown({ payload, forRun: runId });
      } catch (err) {
        if (mine === ticket.current) setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (mine === ticket.current) setLoading(null);
      }
    },
    [models, pca, runId],
  );

  const setOn = useCallback(
    (next: boolean) => {
      setOnState(next);
      if (next) void load(modelId, gridFor(mode, fine));
    },
    [load, modelId, mode, fine],
  );
  const pick = useCallback(
    (id: string) => {
      if (!models.some((m) => m.modelId === id)) return; // only trained models can be shown
      setPicked(id);
      if (on) void load(id, gridFor(mode, fine));
    },
    [load, models, on, mode, fine],
  );
  const setMode = useCallback(
    (m: BoundaryMode) => {
      setModeState(m);
      if (on) void load(modelId, gridFor(m, fine));
    },
    [load, on, modelId, fine],
  );
  const setFine = useCallback(
    (f: boolean) => {
      setFineState(f);
      if (on) void load(modelId, gridFor(mode, f));
    },
    [load, on, modelId, mode],
  );

  // Only a boundary computed for the current search is shown: retraining hides the old one.
  const active = on && shown && runId !== null && shown.forRun === runId ? shown.payload : null;
  return { models, modelId, on, mode, fine, onlyMistakes, active, loading, error, blocked, setOn, pick, setMode, setFine, setOnlyMistakes };
}

