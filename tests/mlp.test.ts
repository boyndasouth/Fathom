// M12: the neural network's pure helpers, its training loop (wasm backend under Node, the same backend the
// app uses), the budget-skip path, and its labels and notes.
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import * as tf from "@tensorflow/tfjs-core";
import "@tensorflow/tfjs-core/dist/register_all_gradients";
import { setWasmPaths } from "@tensorflow/tfjs-backend-wasm";
import { beforeAll, describe, expect, it } from "vitest";
import {
  budgetCheck,
  concatFloat32,
  foldTargetScale,
  initWeights,
  MLP,
  mlpKind,
  mulberry32,
  predictMlp,
  shuffledOrder,
  SKIPPED_BEFORE_START,
  standardise,
  trainAll,
  trainMlp,
  type MlpJob,
  type MlpWeights,
} from "../src/data/mlp";
import { engineNote, engineNoteFor, FAMILY_CHOICES, FAMILY_ORDER, familyChoices, MLP_LABEL, networkRow, rankResults } from "../src/data/leaderboard";
import { isMatricesPayload, isModelResult, isRegisterExternalPayload, type ModelResult } from "../src/worker/protocol";

beforeAll(async () => {
  tf.env().set("WASM_HAS_MULTITHREAD_SUPPORT", false);
  tf.env().set("WASM_HAS_SIMD_SUPPORT", true);
  const dir = fileURLToPath(new URL("../node_modules/@tensorflow/tfjs-backend-wasm/dist/", import.meta.url));
  setWasmPaths(dir.replaceAll("\\", "/"));
  expect(await tf.setBackend("wasm")).toBe(true);
  await tf.ready();
}, 60_000);

const sha = (w: MlpWeights) => {
  const h = createHash("sha1");
  for (const a of [...w.kernels, ...w.biases]) h.update(Buffer.from(a.buffer, a.byteOffset, a.byteLength));
  return h.digest("hex").slice(0, 12);
};

/** A tiny, seeded dataset: 120 rows × 4 columns, 3 classes from two of the columns. */
function tiny(classes = 3) {
  const rng = mulberry32(7);
  const n = 120;
  const d = 4;
  const X = new Float32Array(n * d).map(() => 2 * rng() - 1);
  const y = new Float32Array(n).map((_, i) => (classes === 2 ? Number(X[i * d] > 0) : X[i * d] > 0.3 ? 2 : X[i * d + 1] > 0 ? 1 : 0));
  return { X, y, n, d };
}

/** Forward pass by hand, in float64, with kernels read as row-major (inputs × outputs). */
function handForward(w: MlpWeights, x: number[]): number[] {
  let h = x;
  w.kernels.forEach((k, l) => {
    const [a, b] = w.shapes[l];
    const out = Array.from({ length: b }, (_, j) => w.biases[l][j] + h.reduce((s, v, i) => s + v * k[i * b + j], 0));
    h = l + 1 < w.kernels.length ? out.map((v) => Math.max(0, v)) : out;
    expect(x.length === a || l > 0).toBe(true);
  });
  return h;
}

describe("seeded randomness", () => {
  it("mulberry32 repeats for a seed and differs between seeds", () => {
    const a = mulberry32(42);
    const b = mulberry32(42);
    const first = Array.from({ length: 5 }, () => a());
    expect(Array.from({ length: 5 }, () => b())).toEqual(first);
    expect(first.every((v) => v >= 0 && v < 1)).toBe(true);
    expect(mulberry32(43)()).not.toBe(first[0]);
  });

  it("the shuffle is a seeded permutation", () => {
    const o1 = shuffledOrder(50, mulberry32(1));
    const o2 = shuffledOrder(50, mulberry32(1));
    expect(Array.from(o1)).toEqual(Array.from(o2));
    expect([...o1].sort((p, q) => p - q)).toEqual(Array.from({ length: 50 }, (_, i) => i));
    expect(Array.from(o1)).not.toEqual(Array.from({ length: 50 }, (_, i) => i));
    expect(Array.from(shuffledOrder(50, mulberry32(2)))).not.toEqual(Array.from(o1));
  });

  it("starting weights: Glorot-uniform kernels within their limit, zero biases, 64 → 32 → outputs", () => {
    const w = initWeights(10, 3, 42);
    expect(w.shapes).toEqual([[10, 64], [64, 32], [32, 3]]);
    w.kernels.forEach((k, i) => {
      const [a, b] = w.shapes[i];
      expect(k.length).toBe(a * b);
      expect(Math.max(...k.map(Math.abs))).toBeLessThanOrEqual(Math.sqrt(6 / (a + b)));
    });
    expect(w.biases.every((b) => b.every((v) => v === 0))).toBe(true);
    expect(sha(initWeights(10, 3, 42))).toBe(sha(w));
  });
});

describe("weights and predictions", () => {
  it("kernels are row-major (inputs × outputs): TF.js matches a hand-computed forward pass, no transpose", () => {
    const w = initWeights(4, 3, 5);
    w.biases = w.biases.map((b, l) => b.map((_, j) => 0.01 * (j + 1) * (l + 1)));
    const { X } = tiny();
    const row = Array.from(X.subarray(0, 4));
    const logits = handForward(w, row);
    const soft = logits.map((v) => Math.exp(v - Math.max(...logits)));
    const tfOut = predictMlp(tf, w, X.subarray(0, 4), 1, "multiclass");
    soft.forEach((v, j) => expect(tfOut[j]).toBeCloseTo(v / soft.reduce((s, q) => s + q, 0), 6));
  });

  it("binary: one sigmoid unit, the probability of the second class", () => {
    const w = initWeights(4, 1, 9);
    const { X } = tiny();
    const z = handForward(w, Array.from(X.subarray(0, 4)))[0];
    expect(predictMlp(tf, w, X.subarray(0, 4), 1, "binary")[0]).toBeCloseTo(1 / (1 + Math.exp(-z)), 6);
  });

  it("regression: folding the scale into the last layer predicts real units", () => {
    const w = initWeights(4, 1, 3);
    const { X } = tiny();
    const z = predictMlp(tf, w, X.subarray(0, 40), 10, "regression");
    const real = predictMlp(tf, foldTargetScale(w, 250, 12.5), X.subarray(0, 40), 10, "regression");
    z.forEach((v, i) => expect(real[i]).toBeCloseTo(v * 12.5 + 250, 3));
    // Only the last layer changes.
    const f = foldTargetScale(w, 250, 12.5);
    expect(Array.from(f.kernels[0])).toEqual(Array.from(w.kernels[0]));
    expect(Array.from(f.biases[1])).toEqual(Array.from(w.biases[1]));
  });

  it("standardise: mean 0, std 1; a constant target divides by 1", () => {
    const s = standardise(new Float32Array([2, 4, 6, 8]));
    expect(s.mean).toBe(5);
    expect(s.std).toBeCloseTo(Math.sqrt(5), 12);
    expect(standardise(new Float32Array([3, 3])).z).toEqual(new Float32Array([0, 0]));
    expect(standardise(new Float32Array([1, 3]), { mean: 1, std: 2 }).z).toEqual(new Float32Array([0, 1]));
  });

  it("concatFloat32 keeps the order Python unpacks (kernels, biases, folds, final)", () => {
    const out = concatFloat32([new Float32Array([1, 2]), new Float32Array([3]), new Float32Array([]), new Float32Array([4, 5])]);
    expect(Array.from(out)).toEqual([1, 2, 3, 4, 5]);
  });

  it("mlpKind: binary for 2 classes, multiclass above, regression for numbers", () => {
    expect(mlpKind("classification", 2)).toBe("binary");
    expect(mlpKind("classification", 3)).toBe("multiclass");
    expect(mlpKind("regression", 0)).toBe("regression");
  });
});

describe("training repeats exactly (wasm backend, as in the app)", () => {
  it("the same data and seed give byte-identical weights twice; another seed differs", async () => {
    const { X, y, n, d } = tiny();
    const args = { X, y, n, nFeatures: d, kind: "multiclass" as const, classes: 3, seed: 42, epochs: 5 };
    const a = await trainMlp(tf, args);
    const b = await trainMlp(tf, args);
    expect(sha(b)).toBe(sha(a));
    expect(sha(await trainMlp(tf, { ...args, seed: 43 }))).not.toBe(sha(a));
    expect(tf.memory().numTensors).toBe(0);
  }, 60_000);

  it("pinned: the tiny dataset's weights (if this changes, training changed and every network score moves)", async () => {
    const { X, y, n, d } = tiny(2);
    const w = await trainMlp(tf, { X, y, n, nFeatures: d, kind: "binary", classes: 2, seed: 42, epochs: 3 });
    expect(sha(w)).toMatchInlineSnapshot(`"019114ae0e26"`);
  }, 60_000);

  it("it learns: the training loss falls far enough to separate an easy rule", async () => {
    const { X, y, n, d } = tiny(2);
    const w = await trainMlp(tf, { X, y, n, nFeatures: d, kind: "binary", classes: 2, seed: 1, epochs: 40 });
    const p = predictMlp(tf, w, X, n, "binary");
    const acc = y.reduce((s, v, i) => s + Number((p[i] > 0.5 ? 1 : 0) === v), 0) / n;
    expect(acc).toBeGreaterThan(0.9);
  }, 60_000);
});

function job(over: Partial<MlpJob> = {}): MlpJob {
  const { X, y, n, d } = tiny();
  const half = n / 2;
  const fold = (lo: number) => ({
    Xtr: X.slice(lo * d, (lo + half) * d),
    ytr: y.slice(lo, lo + half),
    Xva: X.slice(((lo + half) % n) * d, (((lo + half) % n) + half) * d),
    nTr: half,
    nVa: half,
  });
  return { kind: "multiclass", classes: 3, nFeatures: d, folds: [fold(0), fold(half)], final: { X, y, n }, seed: 42, budgetSeconds: 100, epochs: 2, ...over };
}

describe("one run: folds, final fit, budget", () => {
  it("done: fold predictions per validation row, final predictions on the first rows, weights 4 → 64 → 32 → 3", async () => {
    const stages: string[] = [];
    const o = await trainAll(tf, job(), (s) => stages.push(s));
    expect(o.status).toBe("done");
    if (o.status !== "done") return;
    expect(o.weights.shapes).toEqual([[4, 64], [64, 32], [32, 3]]);
    expect(o.foldPredictions.map((p) => p.length)).toEqual([60 * 3, 60 * 3]);
    expect(o.finalRows).toBe(120);
    expect(o.finalPredictions.length).toBe(120 * 3);
    expect(stages[0]).toBe("Neural network: fold 1 of 2, epoch 1 of 2");
    expect(stages.at(-1)).toBe("Neural network: final fit on all search rows, epoch 2 of 2");
    // The same job twice: the same weights and predictions.
    const again = await trainAll(tf, job());
    expect(again.status === "done" && sha(again.weights)).toBe(sha(o.weights));
  }, 60_000);

  it("regression: the final network predicts in real units", async () => {
    const { X, n } = tiny();
    const y = new Float32Array(n).map((_, i) => 1000 + 50 * X[i * 4]);
    const o = await trainAll(tf, job({ kind: "regression", classes: 0, final: { X, y, n }, targetMean: 1000, targetStd: 28, epochs: 40 }));
    expect(o.status).toBe("done");
    if (o.status !== "done") return;
    const mean = o.finalPredictions.reduce((s, v) => s + v, 0) / o.finalPredictions.length;
    expect(Math.abs(mean - 1000)).toBeLessThan(20);
  }, 60_000);

  it("no time left: skipped before it starts", async () => {
    expect(await trainAll(tf, job({ budgetSeconds: 0 }))).toEqual({ status: "skipped_budget", note: SKIPPED_BEFORE_START });
  });

  it("a slow first fold: skipped with search.py's note", async () => {
    let t = 0;
    const clock = () => (t += 30); // every reading is 30 s later
    const o = await trainAll(tf, job({ budgetSeconds: 50 }), () => {}, clock);
    expect(o.status).toBe("skipped_budget");
    expect(o.status === "skipped_budget" && o.note).toMatch(/^Skipped to stay within the time budget: one fold took 30\.0 s/);
  });

  it("budgetCheck: the remaining folds plus a refit must fit in what is left", () => {
    expect(budgetCheck(10, 5, 100)).toBeNull(); // 10 × (4 + 1.25) = 52.5 s
    expect(budgetCheck(10, 5, 50)).toMatch(/about 53 s more, and only 50 s were left/);
  });
});

describe("labels and notes", () => {
  it("offered, off by default, labelled experimental, with the repeatability note; last in family order", () => {
    const c = FAMILY_CHOICES.find((f) => f.family === "mlp_tfjs");
    expect(c).toMatchObject({ label: "Neural network (TensorFlow.js, experimental)", defaultOn: false, note: "Trains on your CPU so results repeat exactly" });
    expect(familyChoices("regression").find((f) => f.family === "mlp_tfjs")?.label).toBe(MLP_LABEL);
    expect(FAMILY_ORDER.at(-1)).toBe("mlp_tfjs");
    expect(MLP.maxRows).toBe(10_000);
  });

  it("the engine note names TF.js and the copy's match; other models get none", () => {
    expect(engineNote({ engine: "tfjs", shellMaxDiff: 3.8e-7 })).toBe("Trained in TensorFlow.js; shown via an identical scikit-learn copy (matches within 3.8e-7).");
    expect(engineNote({ engine: "tfjs", shellMaxDiff: 0 })).toMatch(/within 0\)/);
    expect(engineNote({})).toBeNull();
    const rows = [{ modelId: "mlp_tfjs", engine: "tfjs", shellMaxDiff: 1e-6 }, { modelId: "tree" }] as ModelResult[];
    expect(engineNoteFor("mlp_tfjs", rows)).toMatch(/1\.0e-6/);
    expect(engineNoteFor("tree", rows)).toBeNull();
  });

  it("skipped and failed rows pass the runtime checks and rank after finished models", () => {
    const skipped = networkRow("classification", "skipped_budget", SKIPPED_BEFORE_START, 42);
    const failed = networkRow("regression", "failed", "This model failed to train: x", 42);
    expect(isModelResult(skipped)).toBe(true);
    expect(isModelResult(failed)).toBe(true);
    expect("task" in skipped).toBe(false);
    expect(failed.task).toBe("regression");
    const done = { modelId: "tree", family: "tree", label: "Decision tree", params: {}, status: "done", cv: { accuracy: 0.5, f1: 0.5, rocAuc: null }, holdout: { accuracy: 0.5, f1: 0.5, rocAuc: null }, overfitGap: 0 } as ModelResult;
    expect(rankResults([skipped as ModelResult, done]).map((r) => r.modelId)).toEqual(["tree", "mlp_tfjs"]);
  });

  it("protocol guards: matrices and the register answer", () => {
    const f = (n: number) => new Float32Array(n);
    const m = { classes: ["a", "b"], nFeatures: 2, folds: [0, 1].map(() => ({ Xtr: f(6), ytr: f(3), Xva: f(4), nTr: 3, nVa: 2 })), final: { X: f(10), y: f(5), n: 5 } };
    expect(isMatricesPayload(m)).toBe(true);
    expect(isMatricesPayload({ ...m, nFeatures: 3 })).toBe(false);
    expect(isMatricesPayload({ ...m, classes: undefined, task: "regression", targetMean: 1, targetStd: 2 })).toBe(true);
    expect(isMatricesPayload({ ...m, classes: undefined, task: "regression" })).toBe(false);
    const row = { ...networkRow("classification", "failed", "x", 1), shellMaxDiff: 2e-7 };
    expect(isRegisterExternalPayload({ result: row, tooGood: { flagged: false, reason: "" } })).toBe(true);
    expect(isRegisterExternalPayload({ result: { ...row, engine: undefined }, tooGood: { flagged: false, reason: "" } })).toBe(false);
    expect(isModelResult({ ...row, shellMaxDiff: -1 })).toBe(false);
  });
});
