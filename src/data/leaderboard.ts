// Pure helpers for the leaderboard: names, ranking, merging streamed results, and a check code.
// Ranking mirrors python/fathom/search.py (rank_results) so live and final orders agree.
import type { ModelResult, SearchFamily, SearchPayload } from "../worker/protocol";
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

/** Same number as OVERFIT_GAP in search.py. */
export const OVERFIT_GAP = 0.1;

export const BUDGET = { min: 30, max: 300, default: 90, step: 10 } as const;
export const FOLD_CHOICES = [3, 5] as const;

const order = (r: ModelResult) => {
  const i = (FAMILY_ORDER as readonly string[]).indexOf(r.family);
  return i === -1 ? FAMILY_ORDER.length : i;
};

/** Finished models by CV F1 (macro), best first; ties keep family order. Skipped and failed go last. */
export function rankResults(results: readonly ModelResult[]): ModelResult[] {
  const done = results.filter((r) => r.status === "done" && r.cv);
  const rest = results.filter((r) => !(r.status === "done" && r.cv));
  done.sort((a, b) => b.cv!.f1 - a.cv!.f1 || order(a) - order(b));
  rest.sort((a, b) => order(a) - order(b));
  return [...done, ...rest];
}

/** Add one streamed result, replacing an earlier one with the same modelId. Returns a new array. */
export function mergePartial(results: readonly ModelResult[], next: ModelResult): ModelResult[] {
  const i = results.findIndex((r) => r.modelId === next.modelId);
  if (i === -1) return [...results, next];
  const copy = results.slice();
  copy[i] = next;
  return copy;
}

export const isOverfit = (r: ModelResult) => r.overfitGap !== undefined && r.overfitGap > OVERFIT_GAP;

/** Code for the ranking and scores. Timings are left out because they always vary. */
export function searchCheckCode(p: SearchPayload): string {
  const results = p.results.map(({ fitSeconds: _t, ...rest }) => rest);
  return fnv1a(JSON.stringify({ results, cvFolds: p.cvFolds, searchRows: p.searchRows, tooGood: p.tooGood }));
}
