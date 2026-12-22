// Pure helpers for the leaderboard: names, ranking, merging streamed results, and a check code.
// Ranking mirrors python/fathom/search.py (rank_results) so live and final orders agree.
import { taskOf, type AnyModelResult, type AnySearchPayload, type SearchFamily, type Task } from "../worker/protocol";
import { fnv1a } from "./checkCode";

/** Run order in Python (cheapest first); also the tie-break order. */
export const FAMILY_ORDER = ["baseline", "logreg", "tree", "gboost", "forest", "knn"] as const;

export const FAMILY_CHOICES: { family: SearchFamily; label: string; defaultOn: boolean; hint: string; slowNote?: string }[] = [
  { family: "logreg", label: "Logistic regression", defaultOn: true, hint: "Fast; draws straight-line boundaries." },
  { family: "tree", label: "Decision tree", defaultOn: true, hint: "Fast; a flowchart of yes/no questions." },
  { family: "gboost", label: "Gradient boosting", defaultOn: true, hint: "Many small trees, each fixing the last one's mistakes." },
  { family: "forest", label: "Random forest", defaultOn: true, hint: "Many trees that vote; usually the slowest here." },
  { family: "knn", label: "Nearest neighbours", defaultOn: false, hint: "Looks at the most similar rows; slow to predict on big data.", slowNote: "Slow in the browser on large data" },
];

/** M10a: the regression names of the same families (search.py REG_LABELS); the rest keep their names. */
export const REG_FAMILY_LABEL: Partial<Record<SearchFamily, { label: string; hint: string }>> = {
  logreg: { label: "Linear regression (ridge)", hint: "Fast; fits a straight-line (flat) relationship to the numbers." },
};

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
