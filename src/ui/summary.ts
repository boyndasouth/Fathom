// M13a: the one-line answers shown above the findings and the leaderboard, and the text of the closed
// "Advanced settings" row. Pure, tested in tests/summary.test.ts. A summary must never sound like a success
// when it isn't one: no praise when the baseline wins or the scores look too good to be true.
import { fmtAmount, isOverfit, rankResults } from "../data/leaderboard";
import type { AnyModelResult, AnySearchPayload, Finding } from "../worker/protocol";

export interface Summary {
  tone: "good" | "caution";
  text: string;
}

/** A model's score on the rows kept aside: as shown, and as a number where higher is better. */
function testScore(r: AnyModelResult | undefined): { shown: string; value: number } | null {
  if (!r?.holdout) return null;
  if (r.task === "regression") return { shown: fmtAmount(r.holdout.rmse), value: -r.holdout.rmse };
  return { shown: r.holdout.f1.toFixed(3), value: r.holdout.f1 };
}

/** The result of a finished search in plain words; null when there are no results at all. */
export function resultSummary(p: AnySearchPayload, target: string): Summary | null {
  if (p.results.length === 0) return null;
  const caution = (text: string): Summary => ({ tone: "caution", text });
  const regression = p.task === "regression";
  const guessing = regression ? "always guessing the average" : "always guessing the most common class";
  const finished = rankResults<AnyModelResult>(p.results).filter((r) => r.status === "done" && r.cv);
  const top = finished[0];

  if (!finished.some((r) => r.family !== "baseline")) {
    return caution("No model finished training, so there is nothing to compare yet. The notes in the table say why.");
  }
  if (p.tooGood.flagged) {
    return caution("Don't trust these scores yet: they look too good to be true. Read the warning above first.");
  }
  if (top.family === "baseline") {
    return caution(`No model beat ${guessing}. The other columns may not say enough about “${target}”.`);
  }

  const picked = `${top.label} came first in cross-validation`;
  const memorising = isOverfit(top) ? " It scores much better on rows it has already seen, so it may be memorising." : "";
  const mine = testScore(top);
  if (!mine) return caution(`${picked}, but it has no score on the test rows, so treat this ranking with care.${memorising}`);
  const metric = regression ? `a typical error (RMSE) of ${mine.shown} in “${target}” units` : `an F1 (macro) of ${mine.shown}`;
  const base = testScore(finished.find((r) => r.family === "baseline"));
  if (!base) return caution(`${picked}, with ${metric} on the test rows. There is no baseline score to compare it with.${memorising}`);
  const better = regression ? "Lower is better." : "Higher is better.";
  // Scores that look the same on screen count as "no better".
  if (mine.value <= base.value || mine.shown === base.shown) {
    return caution(`${picked}, but on the test rows it did no better than ${guessing}: ${metric}, against ${base.shown}. ${better}${memorising}`);
  }
  return {
    tone: memorising ? "caution" : "good",
    text: `${picked}. On the test rows it gets ${metric}, against ${base.shown} for ${guessing}. ${better}${memorising}`,
  };
}

/** "1 to fix, 2 to look at, 1 to know"; groups with nothing in them are left out. */
export function findingsSummary(findings: readonly Finding[]): string {
  const count = (s: Finding["severity"]) => findings.filter((f) => f.severity === s).length;
  const parts = [
    [count("high"), "to fix"],
    [count("warning"), "to look at"],
    [count("info"), "to know"],
  ] as const;
  return parts.filter(([n]) => n > 0).map(([n, what]) => `${n} ${what}`).join(", ") || "No problems found";
}

/** What the closed "Advanced settings" row says: "5 folds, 90 s, 1 extra model". */
export function advancedSummary(folds: number, budgetSeconds: number, extraModels: number): string {
  const extra = extraModels === 0 ? "" : `, ${extraModels} extra model${extraModels === 1 ? "" : "s"}`;
  return `${folds} folds, ${budgetSeconds} s${extra}`;
}
