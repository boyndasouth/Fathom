// Owns the Python worker: start, stall watchdog, "Try again", and request/response jobs.
import { PY_LOAD_IDLE_MS, PY_LOAD_TOTAL_MS } from "../data/limits";
import { useStore } from "../state/store";
import { isEvt, isModelResult, type JobId, type Req } from "./protocol";
import { createWatchdog, type Watchdog } from "./watchdog";

type JobReq = Exclude<Req, { type: "init" }>;

interface PendingJob {
  resolve(payload: unknown): void;
  reject(err: Error): void;
  onProgress?: ProgressHandler;
}

/** `partial` is set during `search`: one finished model (unchecked; validate before use). */
export type ProgressHandler = (stage: string, pct: number, partial?: unknown) => void;

let worker: Worker | null = null;
let watchdog: Watchdog | null = null;
let jobSeq = 0;
const jobs = new Map<JobId, PendingJob>();

/** Dev only: `?pyTimeoutMs=2000` forces a fast stall to test the "Try again" path. */
function loadTimeouts(): { idleMs: number; totalMs: number } {
  if (import.meta.env.DEV) {
    const forced = Number(new URLSearchParams(self.location.search).get("pyTimeoutMs"));
    if (forced > 0) return { idleMs: forced, totalMs: forced };
  }
  return { idleMs: PY_LOAD_IDLE_MS, totalMs: PY_LOAD_TOTAL_MS };
}

function failAllJobs(message: string): void {
  for (const job of jobs.values()) job.reject(new Error(message));
  jobs.clear();
}

/** Terminate the worker (if any). Pending jobs fail. */
export function stopPython(): void {
  watchdog?.stop();
  watchdog = null;
  worker?.terminate();
  worker = null;
  failAllJobs("Python was restarted. Please try again.");
}

/** Start (or restart) the worker and begin loading Python, with the stall watchdog armed. */
export function startPython(): void {
  stopPython();
  const { setWorkerStatus } = useStore.getState();
  setWorkerStatus({ kind: "loading", stage: "Starting" });

  const w = new Worker(new URL("./pyodide.worker.ts", import.meta.url), { type: "module" });
  worker = w;
  const dog = createWatchdog({
    ...loadTimeouts(),
    onStall: (reason) => {
      if (worker !== w) return;
      stopPython();
      useStore.getState().setWorkerStatus({ kind: "stalled", reason });
    },
  });
  watchdog = dog;

  w.onmessage = (e: MessageEvent<unknown>) => {
    if (worker !== w) return; // a message from a worker we already replaced
    const evt = e.data;
    if (!isEvt(evt)) {
      console.warn("Ignoring unknown message from worker", evt);
      return;
    }
    if (evt.type === "ready") {
      dog.stop();
      setWorkerStatus({ kind: "ready", pyodideVersion: evt.pyodideVersion, sklearnVersion: evt.sklearnVersion });
      return;
    }
    if (evt.id === "init") {
      if (evt.type === "progress") {
        dog.kick();
        setWorkerStatus({ kind: "loading", stage: evt.stage });
      } else if (evt.type === "error") {
        dog.stop();
        setWorkerStatus({ kind: "error", message: evt.message });
      }
      return;
    }
    const job = jobs.get(evt.id);
    if (!job) return;
    if (evt.type === "progress") job.onProgress?.(evt.stage, evt.pct, evt.partial);
    else if (evt.type === "result") {
      jobs.delete(evt.id);
      job.resolve(evt.payload);
    } else if (evt.type === "error") {
      jobs.delete(evt.id);
      job.reject(new Error(evt.message));
    }
  };
  w.onerror = (e) => {
    if (worker !== w) return;
    dog.stop();
    setWorkerStatus({ kind: "error", message: e.message || "The Python worker crashed." });
    failAllJobs("The Python worker crashed.");
  };
  const init: Req = { type: "init" };
  w.postMessage(init);
}

export function newJobId(kind: string): JobId {
  return `${kind}-${++jobSeq}`;
}

/** Send a request and resolve with its `result` payload (unchecked: validate it at the call site). */
export function runJob(req: JobReq, onProgress?: ProgressHandler): Promise<unknown> {
  const w = worker;
  if (!w) return Promise.reject(new Error("Python isn't running. Reload the page or press Try again."));
  return new Promise((resolve, reject) => {
    jobs.set(req.id, { resolve, reject, onProgress });
    w.postMessage(req);
  });
}

/**
 * Run a model search. Each finished model arrives as a `progress.partial` and goes straight
 * into the store's live leaderboard; the promise resolves with the final SearchPayload (unchecked).
 * `isCurrent` lets the caller drop events from a search the user has since replaced.
 */
export function runSearchJob(
  req: Extract<JobReq, { type: "search" }>,
  isCurrent: () => boolean,
): Promise<unknown> {
  return runJob(req, (stage, pct, partial) => {
    if (!isCurrent()) return;
    const store = useStore.getState();
    if (partial === undefined) store.searchProgress(stage, pct);
    else if (isModelResult(partial)) store.searchProgress(stage, pct, partial);
    else console.warn("Ignoring a malformed model result from the worker", partial);
  });
}
