// M10a: which task the app is running, and what the stages that don't support regression yet show.
// Pure, tested in tests/regression.test.ts. Explore and Take it home get regression in M10b.
import type { Task } from "../worker/protocol";
import type { TourStep } from "../ui/tourSteps";

export const REGRESSION_COMING = "Regression support for this part is coming in the next update.";

/** Distinct target values below which a regression choice gets a "maybe these are categories" warning. */
export const FEW_VALUES_FOR_REGRESSION = 10;

export type HoldingStage = "explore" | "export";

/**
 * The task the app is running: the one the checks ran with once they have (that is what Python
 * holds), otherwise the target picker's choice.
 */
export function activeTask(s: { preflight: { kind: string; task?: Task }; taskType: Task | null }): Task | null {
  if (s.preflight.kind === "done" && s.preflight.task) return s.preflight.task;
  return s.taskType;
}

/** What a holding stage says it can't do yet, and what already works. Null: the stage works as usual. */
export function holdingFor(stage: HoldingStage, task: Task | null): { message: string; works: string[] } | null {
  if (task !== "regression") return null;
  const works = [
    "Pre-flight checks for number targets (leakage, duplicates, ID columns, the target's spread).",
    "Training and comparing models, ranked by RMSE, with R² and MAE.",
    "Tuning a model on the 3D terrain (height = R²).",
  ];
  return {
    message: REGRESSION_COMING,
    works:
      stage === "explore"
        ? works
        : [...works, "For now, compare models on the leaderboard; downloading a regression model comes with the next update."],
  };
}

/** Tour steps that need a stage regression doesn't have yet (M10a): they are left out of the tour. */
export const REGRESSION_TOUR_SKIP: readonly string[] = ["cloud", "boundaries", "errors", "export"];

export function tourStepsFor<T extends Pick<TourStep, "id">>(steps: readonly T[], task: Task | null): T[] {
  return task === "regression" ? steps.filter((s) => !REGRESSION_TOUR_SKIP.includes(s.id)) : [...steps];
}

/** "Treat as" warning: a number target with only a few values is often categories in disguise. */
export function fewValuesWarning(task: Task | null, unique: number): boolean {
  return task === "regression" && unique < FEW_VALUES_FOR_REGRESSION;
}
