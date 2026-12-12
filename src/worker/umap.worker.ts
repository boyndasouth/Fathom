// UMAP-js in its own worker, so laying out the display-only UMAP view never blocks the page.
// Seeded (mulberry32 with the session seed), so the same data and seed give the same layout.
import { UMAP } from "umap-js";
import { mulberry32, UMAP_NEIGHBORS, umapEpochs, umapInput } from "../data/cloud";

export interface UmapRequest {
  type: "run";
  /** Row-major n × dims feature matrix (already capped to UMAP_MAX_POINTS rows). */
  values: Float32Array;
  n: number;
  dims: number;
  seed: number;
}

export type UmapEvent =
  | { type: "progress"; stage: string; pct: number }
  | { type: "done"; coords: Float32Array; ms: number }
  | { type: "error"; message: string };

function post(evt: UmapEvent, transfer: Transferable[] = []): void {
  self.postMessage(evt, { transfer });
}

self.onmessage = (e: MessageEvent<UmapRequest>) => {
  const { values, n, dims, seed } = e.data;
  const t0 = performance.now();
  try {
    if (n < 3) throw new Error("UMAP needs at least 3 rows.");
    const X = umapInput(values, n, dims, n);
    const nEpochs = umapEpochs(n);
    const umap = new UMAP({
      nComponents: 3,
      nNeighbors: Math.min(UMAP_NEIGHBORS, n - 1),
      nEpochs,
      random: mulberry32(seed),
    });
    post({ type: "progress", stage: "Finding each point's nearest neighbours", pct: 0 });
    // initializeFit + step() rather than fitAsync: fitAsync waits for a setTimeout after every
    // epoch, and Windows timers fire only every ~15 ms (900 points: 7.8 s vs 2.2 s). This worker
    // never needs to yield; it is terminated to cancel. Same seed, same steps, same result.
    const epochs = umap.initializeFit(X);
    let lastPct = -1;
    for (let epoch = 1; epoch <= epochs; epoch++) {
      umap.step();
      // Neighbour search is about a third of the time; epochs are the rest.
      const pct = Math.round(30 + (70 * epoch) / epochs);
      if (pct !== lastPct) {
        lastPct = pct;
        post({ type: "progress", stage: `Arranging points (step ${epoch} of ${epochs})`, pct });
      }
    }
    const embedding = umap.getEmbedding();
    const coords = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      coords[i * 3] = embedding[i][0];
      coords[i * 3 + 1] = embedding[i][1];
      coords[i * 3 + 2] = embedding[i][2];
    }
    post({ type: "done", coords, ms: performance.now() - t0 }, [coords.buffer]);
  } catch (err) {
    post({ type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};
