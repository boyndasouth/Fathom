// Warnings about the chosen target. M13b: their own component, so they stay in view when the stage shrinks.
import { isIdLike, MAX_CLASSES } from "../data/profile";
import { fewValuesWarning } from "../data/task";
import { useStore } from "../state/store";

export default function TargetWarnings() {
  const profile = useStore((s) => s.profile);
  const task = useStore((s) => s.taskType);
  const col = useStore((s) => s.profile?.columns.find((c) => c.name === s.targetColumn));
  if (!profile || !col) return null;
  return (
    <>
      {task === "classification" && col.unique < 2 && (
        <p className="task task-warn">A target needs at least 2 different values; pick another column than “{col.name}”.</p>
      )}
      {task === "classification" && col.unique > MAX_CLASSES && (
        <p className="task task-warn">
          “{col.name}” has more than {MAX_CLASSES} categories, which Fathom can't handle; treat it as numbers (regression) instead, or pick another
          column.
        </p>
      )}
      {fewValuesWarning(task, col.unique) && (
        <p className="task task-warn">
          “{col.name}” has only {col.unique.toLocaleString("en-US")} different values. If they are labels or groups (for
          example 1 = low, 2 = medium, 3 = high), treat it as categories (classification) instead. Regression only makes
          sense when the numbers are amounts, where 4 really is twice 2.
        </p>
      )}
      {isIdLike(col, profile.rows) && (
        <p className="task task-warn">
          Every row has a different value in “{col.name}”, so it looks like an ID. A model can't learn anything
          useful by predicting an ID.
        </p>
      )}
    </>
  );
}
