// M12: starts the TensorFlow.js worker only when the neural network is ticked, runs one training job, and
// closes the worker again (its memory goes back as soon as the network is trained).
import type { MlpJob, MlpOutcome } from "../data/mlp";
import { jobTransfer, type TfjsEvt, type TfjsReq } from "./tfjsProtocol";

let seq = 0;
let current: { w: Worker; reject: (err: Error) => void } | null = null;

/** Stop a running training (a new search, or new checks, replaced it). Its promise rejects. */
export function stopNetworkTraining(): void {
  const c = current;
  current = null;
  c?.w.terminate();
  c?.reject(new Error("The neural network's training was stopped."));
}

/** Train every fold and the final network. The job's arrays are moved to the worker (unusable here afterwards). */
export function trainNetwork(job: MlpJob, onProgress: (stage: string, pct: number) => void): Promise<{ outcome: MlpOutcome; backend: string }> {
  stopNetworkTraining();
  const w = new Worker(new URL("./tfjs.worker.ts", import.meta.url), { type: "module" });
  const id = `tfjs-${++seq}`;
  return new Promise((resolve, reject) => {
    current = { w, reject };
    const done = () => {
      w.terminate();
      if (current?.w === w) current = null;
    };
    w.onmessage = (e: MessageEvent<TfjsEvt>) => {
      const evt = e.data;
      if (evt.id !== id) return;
      if (evt.type === "progress") onProgress(evt.stage, evt.pct);
      else if (evt.type === "result") {
        done();
        resolve({ outcome: evt.outcome, backend: evt.backend });
      } else {
        done();
        reject(new Error(evt.message));
      }
    };
    w.onerror = (e) => {
      done();
      reject(new Error(e.message || "The TensorFlow.js worker crashed."));
    };
    const req: TfjsReq = { type: "train", id, job };
    w.postMessage(req, jobTransfer(job));
  });
}
