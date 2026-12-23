// M6a error explorer state: which row and model are explained, and the predictRow requests.
// Requests start from user actions only (never from an effect) and never while training runs.
import { useCallback, useEffect, useRef, useState } from "react";
import { pythonBusy, useStore } from "../state/store";
import { newJobId, runJob } from "../worker/client";
import { isAnyPredictRowPayload, type AnyPredictRowPayload, type CellValue } from "../worker/protocol";

export interface ExplainTarget {
  modelId: string;
  rowId: number;
  /** Index among the drawn points, or null. */
  index: number | null;
  /** true: a training row ("seen during training"). */
  seen: boolean;
}

export type ExplainState =
  | { kind: "closed" }
  | { kind: "loading"; target: ExplainTarget }
  | { kind: "done"; target: ExplainTarget; payload: AnyPredictRowPayload }
  | { kind: "error"; target: ExplainTarget; message: string };

export interface ErrorExplorerState {
  state: ExplainState;
  /** Why explanations can't be requested right now, or null. */
  blocked: string | null;
  open(target: ExplainTarget, values?: Record<string, CellValue>): void;
  close(): void;
}

/** Explanations for one search. Requests start from user actions only, never while training runs. */
export function useErrorExplorer(): ErrorExplorerState {
  const busy = useStore(pythonBusy);
  // The search run: adding a tuned model keeps it (the other models in Python are unchanged).
  const runId = useStore((s) => (s.search.kind === "done" ? s.search.runId : null));
  const [shown, setShown] = useState<{ st: ExplainState; forRun: number | null }>({ st: { kind: "closed" }, forRun: null });
  // Explanations already computed for this search, by "modelId:rowId". A new search empties it.
  const cache = useRef<{ owner: number | null; map: Map<string, AnyPredictRowPayload> }>({ owner: null, map: new Map() });
  const ticket = useRef(0);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  const blocked = busy ? "The error explorer waits until training or tuning finishes (Python is busy)." : runId === null ? "Train models first." : null;

  const open = useCallback(
    async (target: ExplainTarget, values?: Record<string, CellValue>) => {
      if (runId === null || pythonBusy(useStore.getState())) return;
      if (cache.current.owner !== runId) cache.current = { owner: runId, map: new Map() };
      const key = `${target.modelId}:${target.rowId}`;
      const mine = ++ticket.current;
      const hit = cache.current.map.get(key);
      if (hit) {
        setShown({ st: { kind: "done", target, payload: hit }, forRun: runId });
        return;
      }
      setShown({ st: { kind: "loading", target }, forRun: runId });
      const t0 = performance.now();
      try {
        const payload = await runJob({
          type: "predictRow",
          id: newJobId(`explain-${target.modelId}`),
          modelId: target.modelId,
          row: { ...(values ?? {}), __rowId: target.rowId },
        });
        // M10b: a regression explanation (numbers) or a classification one (labels).
        if (!isAnyPredictRowPayload(payload)) throw new Error("Python sent back an unexpected answer for this explanation.");
        if (payload.rowId !== target.rowId || payload.modelId !== target.modelId) throw new Error("the explanation is for a different row or model.");
        console.info(
          `[fathom] explain row ${target.rowId} with ${target.modelId}: Python ${(payload.ms / 1000).toFixed(2)} s, round trip ${((performance.now() - t0) / 1000).toFixed(2)} s`,
        );
        cache.current.map.set(key, payload);
        if (alive.current && mine === ticket.current) setShown({ st: { kind: "done", target, payload }, forRun: runId });
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        if (alive.current && mine === ticket.current) setShown({ st: { kind: "error", target, message }, forRun: runId });
      }
    },
    [runId],
  );
  const close = useCallback(() => {
    ticket.current++;
    setShown({ st: { kind: "closed" }, forRun: null });
  }, []);

  // Only an explanation for the current search run is shown: retraining closes the old one.
  const state: ExplainState = shown.forRun !== null && shown.forRun === runId ? shown.st : { kind: "closed" };
  // Stable identity: the 3D picker re-registers its pointer listeners whenever its callback changes,
  // and a re-registration between pointer-down and pointer-up would drop that click.
  const openStable = useCallback((t: ExplainTarget, v?: Record<string, CellValue>) => void open(t, v), [open]);
  return { state, blocked, open: openStable, close };
}
