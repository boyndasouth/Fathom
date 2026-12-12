// M6a error explorer state: which row and model are explained, and the predictRow requests.
// Requests start from user actions only (never from an effect) and never while training runs.
import { useCallback, useEffect, useRef, useState } from "react";
import { useStore } from "../state/store";
import { newJobId, runJob } from "../worker/client";
import { isPredictRowPayload, type CellValue, type PredictRowPayload, type SearchPayload } from "../worker/protocol";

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
  | { kind: "done"; target: ExplainTarget; payload: PredictRowPayload }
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
  const search = useStore((s) => s.search);
  const searchPayload: SearchPayload | null = search.kind === "done" ? search.payload : null;
  const [shown, setShown] = useState<{ st: ExplainState; forSearch: SearchPayload | null }>({ st: { kind: "closed" }, forSearch: null });
  // Explanations already computed for this search, by "modelId:rowId". A new search empties it.
  const cache = useRef<{ owner: SearchPayload | null; map: Map<string, PredictRowPayload> }>({ owner: null, map: new Map() });
  const ticket = useRef(0);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  const blocked = search.kind === "running" ? "The error explorer waits until training finishes (Python is busy)." : !searchPayload ? "Train models first." : null;

  const open = useCallback(
    async (target: ExplainTarget, values?: Record<string, CellValue>) => {
      if (!searchPayload || useStore.getState().search.kind === "running") return;
      if (cache.current.owner !== searchPayload) cache.current = { owner: searchPayload, map: new Map() };
      const key = `${target.modelId}:${target.rowId}`;
      const mine = ++ticket.current;
      const hit = cache.current.map.get(key);
      if (hit) {
        setShown({ st: { kind: "done", target, payload: hit }, forSearch: searchPayload });
        return;
      }
      setShown({ st: { kind: "loading", target }, forSearch: searchPayload });
      const t0 = performance.now();
      try {
        const payload = await runJob({
          type: "predictRow",
          id: newJobId(`explain-${target.modelId}`),
          modelId: target.modelId,
          row: { ...(values ?? {}), __rowId: target.rowId },
        });
        if (!isPredictRowPayload(payload)) throw new Error("Python sent back an unexpected answer for this explanation.");
        if (payload.rowId !== target.rowId || payload.modelId !== target.modelId) throw new Error("the explanation is for a different row or model.");
        console.info(
          `[fathom] explain row ${target.rowId} with ${target.modelId}: Python ${(payload.ms / 1000).toFixed(2)} s, round trip ${((performance.now() - t0) / 1000).toFixed(2)} s`,
        );
        cache.current.map.set(key, payload);
        if (alive.current && mine === ticket.current) setShown({ st: { kind: "done", target, payload }, forSearch: searchPayload });
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        if (alive.current && mine === ticket.current) setShown({ st: { kind: "error", target, message }, forSearch: searchPayload });
      }
    },
    [searchPayload],
  );
  const close = useCallback(() => {
    ticket.current++;
    setShown({ st: { kind: "closed" }, forSearch: null });
  }, []);

  // Only an explanation for the current search is shown: retraining closes the old one.
  const state: ExplainState = shown.forSearch && shown.forSearch === searchPayload ? shown.st : { kind: "closed" };
  // Stable identity: the 3D picker re-registers its pointer listeners whenever its callback changes,
  // and a re-registration between pointer-down and pointer-up would drop that click.
  const openStable = useCallback((t: ExplainTarget, v?: Record<string, CellValue>) => void open(t, v), [open]);
  return { state, blocked, open: openStable, close };
}
