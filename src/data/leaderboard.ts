// Pure helpers for the leaderboard: names, ranking, merging streamed results, and a check code.
// Ranking mirrors python/fathom/search.py (rank_results) so live and final orders agree.
import { taskOf, type AnyModelResult, type AnySearchPayload, type ModelResult, type RegModelResult, type SearchFamily, type Task } from "../worker/protocol";
import { fnv1a } from "./checkCode";

/** Run order (cheapest first); also the tie-break order. `mlp_tfjs` (M12) runs last, after Python's families. */
export const FAMILY_ORDER = ["baseline", "logreg", "tree", "gboost", "forest", "knn", "svm", "mlp_tfjs"] as const;

/** `note`: shown next to the choice, like `slowNote`. */
export const FAMILY_CHOICES: { family: SearchFamily; label: string; defaultOn: boolean; hint: string; slowNote?: string; note?: string }[] = [
  { family: "logreg", label: "Logistic regression", defaultOn: true, hint: "Fast; draws straight-line boundaries." },
  { family: "tree", label: "Decision tree", defaultOn: true, hint: "Fast; a flowchart of yes/no questions." },
  { family: "gboost", label: "Gradient boosting", defaultOn: true, hint: "Many small trees, each fixing the last one's mistakes." },
  { family: "forest", label: "Random forest", defaultOn: true, hint: "Many trees that vote; usually the slowest here." },
  { family: "knn", label: "Nearest neighbours", defaultOn: false, hint: "Looks at the most similar rows; slow to predict on big data.", slowNote: "Slow in the browser on large data" },
  {
    family: "svm",
    label: "Support vector machine (RBF)",
    defaultOn: false,
    hint: "Draws smooth, curved boundaries between classes. Learns from at most 5,000 rows here.",
    slowNote: "Slow in the browser on large data",
  },
  {
    family: "mlp_tfjs",
    label: "Neural network (TensorFlow.js, experimental)",
    defaultOn: false,
    hint: "A small network (two layers of 64 and 32 units) trained with TensorFlow.js in its own worker. Learns from at most 10,000 rows.",
    note: "Trains on your CPU so results repeat exactly",
  },
];

/** M10a: the regression names of the same families (search.py REG_LABELS); the rest keep their names. */
export const REG_FAMILY_LABEL: Partial<Record<SearchFamily, { label: string; hint: string }>> = {
  logreg: { label: "Linear regression (ridge)", hint: "Fast; fits a straight-line (flat) relationship to the numbers." },
  svm: { label: "Support vector machine (RBF)", hint: "Fits a smooth curve and ignores small misses. Learns from at most 5,000 rows here." },
};

// ---- M12: the neural network, trained in TensorFlow.js and shown through a scikit-learn copy.

export const MLP_FAMILY = "mlp_tfjs" as const;
export const MLP_LABEL = "Neural network (TensorFlow.js, experimental)";
export const isNetworkModel = (modelId: string | null | undefined): boolean => modelId === MLP_FAMILY;

/** The Tune panel's line for the network (it has no terrain). */
export const NETWORK_NO_TUNE = "Not available for the neural network.";

/** "3.8e-7" for small numbers, "0.0012" otherwise. */
export function fmtDiff(x: number): string {
  if (x === 0) return "0";
  return x < 0.001 ? x.toExponential(1) : String(Number(x.toPrecision(2)));
}

/** M12: which engine produced a model's numbers; null for every model but the network. */
export function engineNote(r: Pick<AnyModelResult, "engine" | "shellMaxDiff"> | null | undefined): string | null {
  if (!r || r.engine !== "tfjs") return null;
  const within = r.shellMaxDiff === undefined ? "" : ` (matches within ${fmtDiff(r.shellMaxDiff)})`;
  return `Trained in TensorFlow.js; shown via an identical scikit-learn copy${within}.`;
}

/** The engine note for a model on the leaderboard, by its id. */
export function engineNoteFor(modelId: string | null | undefined, results: readonly AnyModelResult[] | null | undefined): string | null {
  if (!isNetworkModel(modelId) || !results) return null;
  return engineNote(results.find((r) => r.modelId === modelId));
}

/** The settings shown for the network (the same as python/fathom/mlp_shell.py shown_params). */
export function networkParams(seed: number, backend?: string): Record<string, string | number> {
  return {
    hidden_layers: "64, 32",
    activation: "relu",
    epochs: 40,
    batch_size: 64,
    learning_rate: 0.001,
    l2: 0.0001,
    ...(backend ? { backend } : {}),
    maxRows: 10_000,
    random_state: seed,
  };
}

/** A network row that never trained: skipped for time, or failed. Regression rows carry `task`. */
export function networkRow(task: Task, status: "skipped_budget" | "failed", note: string, seed: number): AnyModelResult {
  const row = { modelId: MLP_FAMILY, family: MLP_FAMILY, label: MLP_LABEL, params: networkParams(seed), status, note, engine: "tfjs" as const };
  return task === "regression" ? ({ task: "regression", ...row } satisfies RegModelResult) : (row satisfies ModelResult);
}

/** M11: support vector machines train on at most this many rows (SVM_MAX_ROWS in search.py). */
export const SVM_MAX_ROWS = 5000;

/** M11: shown with an SVM's probabilities (SVC's come from libsvm's Platt scaling, not from its vote). */
export const PLATT_NOTE =
  "Probabilities are estimated by an extra calibration step (Platt scaling), so they can disagree slightly with the predicted class.";

/** M11: why the error explorer uses the swap for an SVM, not exact per-column contributions. */
export const SVM_SWAP_NOTE =
  "A support vector machine with an RBF kernel has no per-column weights to read: it compares the row with stored training rows (its support vectors) all at once. So there are no exact contributions, and Fathom uses the swap.";

/** M11: the leaderboard's SVM model ids (the default and the tuned one). */
export const isSvmModel = (modelId: string | null | undefined): boolean => modelId === "svm" || modelId === "svm_tuned";

/**
 * M11: "Trained on 5,000 rows (support vector machines get slow on more)" when a model's row cap
 * (`params.maxRows`) is below the rows the search used; null when it trained on all of them.
 */
export function rowCapNote(r: Pick<AnyModelResult, "params">, searchRows: number | null): string | null {
  const cap = r.params.maxRows;
  if (typeof cap !== "number" || searchRows === null || searchRows <= cap) return null;
  return `Trained on ${cap.toLocaleString("en-US")} rows (support vector machines get slow on more)`;
}

/** M11: how often an SVM's predicted class and its highest probability disagree on the test rows. */
export function probaMismatchNote(n: number | undefined, holdoutRows: number | null): string | null {
  if (n === undefined || n <= 0) return null;
  // "1 of 69 test rows" (the plural follows the 69), but "1 test row".
  const rows = holdoutRows === null ? `test row${n === 1 ? "" : "s"}` : `of ${holdoutRows.toLocaleString("en-US")} test rows`;
  return `On ${n.toLocaleString("en-US")} ${rows}, the predicted class isn't the one with the highest probability.`;
}

/** The model choices for a task: the same families, with regression names where they differ. */
export function familyChoices(task: Task): typeof FAMILY_CHOICES {
  if (task !== "regression") return FAMILY_CHOICES;
  return FAMILY_CHOICES.map((c) => ({ ...c, ...REG_FAMILY_LABEL[c.family] }));
}

/**
 * M10a: an amount in the target's own units (RMSE, MAE): 4 significant digits, thousands separated,
 * never in scientific notation. 53.197 → "53.20", 1234567.8 → "1,234,568", 0.0004321 → "0.0004321".
 */
export function fmtAmount(x: number | null | undefined): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "–";
  const abs = Math.abs(x);
  if (abs >= 1000) return x.toLocaleString("en-US", { maximumFractionDigits: 0 });
  if (abs === 0) return "0";
  const decimals = Math.min(10, Math.max(0, 3 - Math.floor(Math.log10(abs))));
  return x.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
}

/** Same number as OVERFIT_GAP in search.py. */
export const OVERFIT_GAP = 0.1;

export const BUDGET = { min: 30, max: 300, default: 90, step: 10 } as const;
export const FOLD_CHOICES = [3, 5] as const;

const order = (r: AnyModelResult) => {
  const i = (FAMILY_ORDER as readonly string[]).indexOf(r.family);
  return i === -1 ? FAMILY_ORDER.length : i;
};

/** Sort key for a finished model: lower is better. CV F1 (macro), best first; regression (M10a): CV RMSE, lowest first. */
const rankKey = (r: AnyModelResult): number => (r.task === "regression" ? r.cv!.rmse : -r.cv!.f1);

/**
 * Finished models by CV F1 (macro), best first; regression results (M10a) by CV RMSE, lowest first.
 * Ties keep family order. Skipped and failed go last.
 */
export function rankResults<R extends AnyModelResult>(results: readonly R[]): R[] {
  const done = results.filter((r) => r.status === "done" && r.cv);
  const rest = results.filter((r) => !(r.status === "done" && r.cv));
  done.sort((a, b) => rankKey(a) - rankKey(b) || order(a) - order(b));
  rest.sort((a, b) => order(a) - order(b));
  return [...done, ...rest];
}

/** Add one streamed result, replacing an earlier one with the same modelId. Returns a new array. */
export function mergePartial<R extends AnyModelResult>(results: readonly R[], next: R): R[] {
  const i = results.findIndex((r) => r.modelId === next.modelId);
  if (i === -1) return [...results, next];
  const copy = results.slice();
  copy[i] = next;
  return copy;
}

/** Overfit gap: train F1 − CV F1, or for regression train R² − CV R² (same threshold). */
export const isOverfit = (r: AnyModelResult) => r.overfitGap !== undefined && r.overfitGap > OVERFIT_GAP;

/** M10a: the task of a search's results (a missing `task` is classification). */
export const searchTask = (p: Pick<AnySearchPayload, "task">): Task => taskOf(p);

/** Code for the ranking and scores. Timings are left out because they always vary. Classification
 *  payloads have no `task`, so their codes are the same as before M10. */
export function searchCheckCode(p: AnySearchPayload): string {
  const results = p.results.map(({ fitSeconds: _t, ...rest }) => rest);
  return fnv1a(JSON.stringify({ results, cvFolds: p.cvFolds, searchRows: p.searchRows, tooGood: p.tooGood }));
}

// ---- M13b: the short leaderboard (score bar and one badge per row).

const clamp01 = (x: number) => (Number.isFinite(x) ? Math.max(0, Math.min(1, x)) : 0);

/**
 * The bar and the number of a finished model's ranked score. Classification: CV F1 on a fixed 0–1 scale.
 * Regression: the share of the guessing error removed (1 − CV RMSE ÷ the baseline's), with the RMSE as the
 * number. A model worse than the baseline, or a regression run without one, gets an empty bar.
 */
export function scoreBar(r: AnyModelResult, baseline: AnyModelResult | undefined): { value: number; label: string } {
  if (r.task === "regression") {
    const base = baseline?.task === "regression" ? baseline.cv?.rmse : undefined;
    return { value: r.cv && base ? clamp01(1 - r.cv.rmse / base) : 0, label: fmtAmount(r.cv?.rmse) };
  }
  return { value: clamp01(r.cv?.f1 ?? 0), label: r.cv ? r.cv.f1.toFixed(3) : "–" };
}

/** What the bar means, for its ⓘ. */
export function scoreBarNote(task: Task, target: string): string {
  return task === "regression"
    ? `RMSE is the typical size of an error in cross-validation, in “${target}” units; lower is better. The bar shows how much of the guessing error the model removes: empty is no better than always guessing the average, full is no error at all.`
    : "F1 (macro) in cross-validation: every class counts equally. The bar runs from 0 to 1, where 1 is perfect.";
}

export type BadgeKind = "too_good" | "failed" | "skipped" | "overfit" | "capped" | "tfjs";
export interface RowBadge {
  kind: BadgeKind;
  text: string;
}

/** Every badge a row has earned, most important first. `searchRows` (null while training) decides the row cap. */
export function rowBadges(r: AnyModelResult, tooGood: boolean, searchRows: number | null = null): RowBadge[] {
  const done = r.status === "done";
  const cap = r.params.maxRows;
  const all: (RowBadge | false)[] = [
    tooGood && { kind: "too_good", text: "Too good to be true?" },
    r.status === "failed" && { kind: "failed", text: "Failed" },
    r.status === "skipped_budget" && { kind: "skipped", text: "Skipped: time budget" },
    done && isOverfit(r) && { kind: "overfit", text: "May be memorising" },
    done && rowCapNote(r, searchRows) !== null && { kind: "capped", text: `Trained on ${Number(cap).toLocaleString("en-US")} rows` },
    done && engineNote(r) !== null && { kind: "tfjs", text: "TensorFlow.js copy" },
  ];
  return all.filter((b): b is RowBadge => b !== false);
}

/** The one badge a row shows; the rest are named in small text and explained in the row's ⓘ. */
export function primaryBadge(r: AnyModelResult, tooGood: boolean, searchRows: number | null = null): RowBadge | null {
  return rowBadges(r, tooGood, searchRows)[0] ?? null;
}

/** The model the "too good to be true" verdict is about: its reason starts with the model's name. */
export function tooGoodModelId(results: readonly AnyModelResult[], tooGood: AnySearchPayload["tooGood"]): string | null {
  if (!tooGood.flagged) return null;
  const models = rankResults(results).filter((r) => r.status === "done" && r.family !== "baseline");
  return (models.find((r) => tooGood.reason.startsWith(`${r.label} `)) ?? models[0])?.modelId ?? null;
}

/** Why a row says "May be memorising", with its two scores. */
export function overfitWhy(r: AnyModelResult): string {
  const f = (x: number | undefined) => (x === undefined ? "–" : x.toFixed(3));
  const [name, train, cv] = r.task === "regression" ? ["R²", r.trainR2, r.cv?.r2] : ["F1", r.trainF1, r.cv?.f1];
  return `Scores much better on data it has seen, so it may be memorising: ${name} ${f(train)} on training rows against ${f(cv)} in cross-validation (a gap over ${OVERFIT_GAP.toFixed(2)}).`;
}
