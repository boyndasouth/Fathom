// M10a/M10b: which task the app is running, and the regression wording of the tour.
// Pure, tested in tests/regression.test.ts. M10b removed the "coming soon" holding states: every stage
// supports regression, so the tour keeps all its steps and only their words change.
import type { Task } from "../worker/protocol";
import { REGRESSION_STEP_TEXT, type TourStep } from "../ui/tourSteps";

/** Distinct target values below which a regression choice gets a "maybe these are categories" warning. */
export const FEW_VALUES_FOR_REGRESSION = 10;

/**
 * The task the app is running: the one the checks ran with once they have (that is what Python
 * holds), otherwise the target picker's choice.
 */
export function activeTask(s: { preflight: { kind: string; task?: Task }; taskType: Task | null }): Task | null {
  if (s.preflight.kind === "done" && s.preflight.task) return s.preflight.task;
  return s.taskType;
}

/** Every tour step, worded for the task (regression swaps in REGRESSION_STEP_TEXT; same ids, same order). */
export function tourStepsFor<T extends Pick<TourStep, "id" | "body">>(steps: readonly T[], task: Task | null): T[] {
  if (task !== "regression") return [...steps];
  return steps.map((s) => (REGRESSION_STEP_TEXT[s.id] ? { ...s, body: REGRESSION_STEP_TEXT[s.id] } : s));
}

/** "Treat as" warning: a number target with only a few values is often categories in disguise. */
export function fewValuesWarning(task: Task | null, unique: number): boolean {
  return task === "regression" && unique < FEW_VALUES_FOR_REGRESSION;
}
