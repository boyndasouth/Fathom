// M12: a small dense network trained with TensorFlow.js (tfjs-core only, no tfjs-layers), in its own worker
// (src/worker/tfjs.worker.ts). Everything here takes the `tf` namespace as an argument, so the same code runs
// in the worker and in Vitest under Node.
//
// Reproducible: the starting weights come from our own seeded generator (mulberry32, Glorot uniform), each
// epoch's row order from a second seeded generator, and there is no dropout. TF.js's own `fit` shuffle uses
// Math.random, so this is a plain training loop instead. Spike D (docs/spikes.md): on the wasm backend (SIMD,
// one thread) two runs give byte-identical weights, in the browser and under Node alike.
import type * as tfc from "@tensorflow/tfjs-core";

export type Tf = typeof tfc;

/** The network (the same numbers as python/fathom/mlp_shell.py). */
export const MLP = { hidden: [64, 32], l2: 1e-4, learningRate: 1e-3, batchSize: 64, epochs: 40, maxRows: 10_000 } as const;

/** The final network's predictions on this many search rows go back to Python, to check its scikit-learn copy. */
export const PARITY_ROWS = 500;

/** binary: one sigmoid unit (as scikit-learn's binary MLP); multiclass: softmax; regression: linear. */
export type MlpKind = "binary" | "multiclass" | "regression";

/** Kernels are row-major (inputs × outputs): the layout of scikit-learn's `coefs_[i]`, so no transpose. */
export interface MlpWeights {
  kernels: Float32Array[];
  biases: Float32Array[];
  shapes: [number, number][];
}

export function mlpKind(task: "classification" | "regression", classes: number): MlpKind {
  if (task === "regression") return "regression";
  return classes === 2 ? "binary" : "multiclass";
}

export const outputUnits = (kind: MlpKind, classes: number): number => (kind === "multiclass" ? classes : 1);

/** Seeded uniform numbers in [0, 1) (mulberry32). Same seed, same sequence, on every JavaScript engine. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 0 … n−1 in a seeded random order (Fisher–Yates). */
export function shuffledOrder(n: number, rng: () => number): Int32Array {
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const t = order[i];
    order[i] = order[j];
    order[j] = t;
  }
  return order;
}

/** Starting weights: Glorot uniform kernels, zero biases. */
export function initWeights(nIn: number, nOut: number, seed: number): MlpWeights {
  const rng = mulberry32(seed);
  const sizes = [nIn, ...MLP.hidden, nOut];
  const w: MlpWeights = { kernels: [], biases: [], shapes: [] };
  for (let l = 0; l + 1 < sizes.length; l++) {
    const a = sizes[l];
    const b = sizes[l + 1];
    const limit = Math.sqrt(6 / (a + b));
    const k = new Float32Array(a * b);
    for (let i = 0; i < k.length; i++) k[i] = (2 * rng() - 1) * limit;
    w.kernels.push(k);
    w.biases.push(new Float32Array(b));
    w.shapes.push([a, b]);
  }
  return w;
}

/** The shuffle's seed, apart from the weights' seed so the two sequences never overlap. */
const shuffleSeed = (seed: number) => (seed ^ 0x9e3779b9) >>> 0;

export interface TrainInput {
  /** n × nFeatures, row-major. */
  X: Float32Array;
  /** Class index (as a number) or, for regression, the standardised target. */
  y: Float32Array;
  n: number;
  nFeatures: number;
  kind: MlpKind;
  classes: number;
  seed: number;
  epochs?: number;
  onEpoch?: (epoch: number, epochs: number) => void | Promise<void>;
}

function logits(tf: Tf, kernels: readonly tfc.Tensor2D[], biases: readonly tfc.Tensor1D[], x: tfc.Tensor2D): tfc.Tensor2D {
  let h = x;
  for (let l = 0; l < kernels.length; l++) {
    h = tf.add(tf.matMul(h, kernels[l]), biases[l]) as tfc.Tensor2D;
    if (l + 1 < kernels.length) h = tf.relu(h);
  }
  return h;
}

/** Train one network: Adam, mini-batches of MLP.batchSize in a seeded order each epoch, L2 on the kernels. */
export async function trainMlp(tf: Tf, inp: TrainInput): Promise<MlpWeights> {
  const { n, nFeatures, kind, classes, seed } = inp;
  const epochs = inp.epochs ?? MLP.epochs;
  const init = initWeights(nFeatures, outputUnits(kind, classes), seed);
  // tf.variable copies its starting value, so the starting tensors are made (and freed) inside tidy.
  const kernels = init.kernels.map((k, i) => tf.tidy(() => tf.variable(tf.tensor2d(k, init.shapes[i]))));
  const biases = init.biases.map((b) => tf.tidy(() => tf.variable(tf.tensor1d(b))));
  const vars = [...kernels, ...biases];
  const Xt = tf.tensor2d(inp.X, [n, nFeatures]);
  const Yt =
    kind === "multiclass"
      ? tf.tidy(() => tf.cast(tf.oneHot(tf.tensor1d(Int32Array.from(inp.y), "int32"), classes), "float32") as tfc.Tensor2D)
      : tf.tensor2d(inp.y, [n, 1]);
  const opt = tf.train.adam(MLP.learningRate);
  const rng = mulberry32(shuffleSeed(seed));
  try {
    for (let e = 0; e < epochs; e++) {
      const order = shuffledOrder(n, rng);
      for (let s = 0; s < n; s += MLP.batchSize) {
        const idx = order.subarray(s, Math.min(n, s + MLP.batchSize));
        tf.tidy(() => {
          const it = tf.tensor1d(idx, "int32");
          const xb = tf.gather(Xt, it);
          const yb = tf.gather(Yt, it);
          opt.minimize(
            () => {
              const out = logits(tf, kernels, biases, xb);
              const data =
                kind === "binary"
                  ? tf.losses.sigmoidCrossEntropy(yb, out)
                  : kind === "multiclass"
                    ? tf.losses.softmaxCrossEntropy(yb, out)
                    : tf.losses.meanSquaredError(yb, out);
              const l2 = tf.addN(kernels.map((k) => tf.sum(tf.square(k))));
              return tf.add(data, tf.mul(MLP.l2, l2)) as tfc.Scalar;
            },
            false,
            vars,
          );
        });
      }
      await inp.onEpoch?.(e + 1, epochs);
    }
    return {
      // Copies: a backend may hand out a view of its own memory, which must never be transferred to another thread.
      kernels: kernels.map((k) => Float32Array.from(k.dataSync() as Float32Array)),
      biases: biases.map((b) => Float32Array.from(b.dataSync() as Float32Array)),
      shapes: init.shapes,
    };
  } finally {
    opt.dispose();
    tf.dispose([Xt, Yt, ...vars]);
  }
}

/** Probabilities (binary: P(second class), n values; multiclass: n × k) or predicted values. */
export function predictMlp(tf: Tf, w: MlpWeights, X: Float32Array, n: number, kind: MlpKind): Float32Array {
  return tf.tidy(() => {
    const ks = w.kernels.map((k, i) => tf.tensor2d(k, w.shapes[i]));
    const bs = w.biases.map((b) => tf.tensor1d(b));
    const out = logits(tf, ks, bs, tf.tensor2d(X, [n, w.shapes[0][0]]));
    const act = kind === "binary" ? tf.sigmoid(out) : kind === "multiclass" ? tf.softmax(out) : out;
    return Float32Array.from(act.dataSync() as Float32Array);
  });
}

/** (y − mean) / std. Mean and std from `y` (population std; 1 when every value is the same) unless given. */
export function standardise(y: Float32Array, given?: { mean: number; std: number }): { z: Float32Array; mean: number; std: number } {
  let mean = given?.mean;
  let std = given?.std;
  if (mean === undefined || std === undefined) {
    let m = 0;
    for (const v of y) m += v;
    m /= y.length || 1;
    let ss = 0;
    for (const v of y) ss += (v - m) ** 2;
    mean = m;
    std = Math.sqrt(ss / (y.length || 1));
  }
  const s = std > 0 ? std : 1;
  const mu = mean;
  return { z: y.map((v) => (v - mu) / s), mean: mu, std: s };
}

/**
 * Regression trains on a standardised target. Folding the scale into the last layer (kernel × std,
 * bias × std + mean) gives a network that predicts real units, which is what scikit-learn's copy carries.
 */
export function foldTargetScale(w: MlpWeights, mean: number, std: number): MlpWeights {
  const last = w.kernels.length - 1;
  return {
    shapes: w.shapes.map((s) => [s[0], s[1]] as [number, number]),
    kernels: w.kernels.map((k, i) => (i === last ? k.map((v) => v * std) : k.slice())),
    biases: w.biases.map((b, i) => (i === last ? b.map((v) => v * std + mean) : b.slice())),
  };
}

// ---- One whole run: every fold, then the final fit (the tfjs worker's job).

export interface MlpFold {
  Xtr: Float32Array;
  ytr: Float32Array;
  Xva: Float32Array;
  nTr: number;
  nVa: number;
}

export interface MlpJob {
  kind: MlpKind;
  classes: number;
  nFeatures: number;
  folds: MlpFold[];
  final: { X: Float32Array; y: Float32Array; n: number };
  /** Regression: the search rows' target mean and std (from Python), for the final fit. */
  targetMean?: number;
  targetStd?: number;
  seed: number;
  /** Seconds left of the search's time budget when the network starts. */
  budgetSeconds: number;
  epochs?: number;
}

export type MlpOutcome =
  | {
      status: "done";
      weights: MlpWeights;
      /** Per fold: its network's predictions on that fold's validation rows (real units for regression). */
      foldPredictions: Float32Array[];
      /** The final network's predictions on the first PARITY_ROWS search rows. */
      finalPredictions: Float32Array;
      finalRows: number;
      fitSeconds: number;
    }
  | { status: "skipped_budget"; note: string };

export const SKIPPED_BEFORE_START = "Skipped: the time budget was used up before this model could start.";

/** search.py's rule after the first fold: the remaining folds plus a refit on all rows (about folds/(folds−1) of a fold). */
export function budgetCheck(foldSeconds: number, folds: number, left: number): string | null {
  const estimate = foldSeconds * (folds - 1 + folds / (folds - 1));
  if (estimate <= left) return null;
  return (
    `Skipped to stay within the time budget: one fold took ${foldSeconds.toFixed(1)} s, so finishing would need about ` +
    `${estimate.toFixed(0)} s more, and only ${Math.max(left, 0).toFixed(0)} s were left. Raise the budget to include it.`
  );
}

export type MlpProgress = (stage: string, pct: number) => void;

/** Train each fold's network, then the final one, within the budget. `now` returns seconds. */
export async function trainAll(tf: Tf, job: MlpJob, onProgress: MlpProgress = () => {}, now: () => number = () => performance.now() / 1000): Promise<MlpOutcome> {
  const t0 = now();
  if (job.budgetSeconds <= 0) return { status: "skipped_budget", note: SKIPPED_BEFORE_START };
  const nf = job.folds.length;
  const fits = nf + 1;
  const reg = job.kind === "regression";
  const foldPredictions: Float32Array[] = [];
  const train = (fit: number, label: string, X: Float32Array, y: Float32Array, n: number) =>
    trainMlp(tf, {
      X,
      y,
      n,
      nFeatures: job.nFeatures,
      kind: job.kind,
      classes: job.classes,
      seed: job.seed,
      epochs: job.epochs,
      onEpoch: (e, epochs) => onProgress(`Neural network: ${label}, epoch ${e} of ${epochs}`, (100 * (fit + e / epochs)) / fits),
    });
  for (let k = 0; k < nf; k++) {
    const f = job.folds[k];
    const f0 = now();
    const s = reg ? standardise(f.ytr) : null;
    const raw = await train(k, `fold ${k + 1} of ${nf}`, f.Xtr, s ? s.z : f.ytr, f.nTr);
    const w = s ? foldTargetScale(raw, s.mean, s.std) : raw;
    foldPredictions.push(predictMlp(tf, w, f.Xva, f.nVa, job.kind));
    if (k === 0) {
      const note = budgetCheck(now() - f0, nf, job.budgetSeconds - (now() - t0));
      if (note) return { status: "skipped_budget", note };
    }
  }
  const s = reg ? standardise(job.final.y, job.targetStd === undefined || job.targetMean === undefined ? undefined : { mean: job.targetMean, std: job.targetStd }) : null;
  const raw = await train(nf, "final fit on all search rows", job.final.X, s ? s.z : job.final.y, job.final.n);
  const weights = s ? foldTargetScale(raw, s.mean, s.std) : raw;
  const finalRows = Math.min(PARITY_ROWS, job.final.n);
  const finalPredictions = predictMlp(tf, weights, job.final.X.subarray(0, finalRows * job.nFeatures), finalRows, job.kind);
  return { status: "done", weights, foldPredictions, finalPredictions, finalRows, fitSeconds: Math.round((now() - t0) * 1000) / 1000 };
}

/**
 * One float32 buffer from several arrays, in order. `registerExternal` sends Python its kernels, then its biases,
 * then each fold's predictions, then the final predictions this way (mlp_shell._unpack reads that order).
 */
export function concatFloat32(parts: readonly Float32Array[]): Float32Array {
  const out = new Float32Array(parts.reduce((s, p) => s + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}
