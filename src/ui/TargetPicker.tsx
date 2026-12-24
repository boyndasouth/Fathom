import { isIdLike } from "../data/profile";
import { useStore } from "../state/store";
import type { Task } from "../worker/protocol";
import TargetWarnings from "./TargetWarnings";

export default function TargetPicker() {
  const profile = useStore((s) => s.profile);
  const target = useStore((s) => s.targetColumn);
  const task = useStore((s) => s.taskType);
  const detected = useStore((s) => s.detectedTask);
  const setTarget = useStore((s) => s.setTarget);
  const setTask = useStore((s) => s.setTask);
  if (!profile || profile.columns.length === 0) return null;
  const col = profile.columns.find((c) => c.name === target);
  // Regression needs numbers: offered for number columns only (Python checks every value too).
  const canRegress = col?.type === "number";

  return (
    <section className="target">
      <label>
        What do you want to predict? <span className="hint">(the target column)</span>{" "}
        <select value={target ?? ""} onChange={(e) => setTarget(e.target.value)}>
          {profile.columns.map((c) => (
            <option key={c.name} value={c.name}>
              {c.name}
              {isIdLike(c, profile.rows) ? " (looks like an ID)" : ""}
            </option>
          ))}
        </select>
      </label>
      {col && canRegress && (
        <fieldset className="task-choice">
          <legend>
            Treat “{col.name}” as:{" "}
            <span className="hint">
              (Fathom guessed {detected === "regression" ? "numbers" : "categories"} from its{" "}
              {col.unique.toLocaleString("en-US")} different values)
            </span>
          </legend>
          {(
            [
              ["classification", "categories (classification)", "Sort each row into one of a few groups, like yes/no or a species."],
              ["regression", "numbers (regression)", "Predict an amount on a scale, like a price or a temperature."],
            ] as [Task, string, string][]
          ).map(([value, label, hint]) => (
            <label key={value}>
              <input type="radio" name="task" value={value} checked={task === value} onChange={() => setTask(value)} /> {label}
              <span className="hint"> {hint}</span>
            </label>
          ))}
        </fieldset>
      )}
      {col && task === "classification" && (
        <p className="task task-ok">
          Task: <strong>classification</strong>. Fathom will learn to sort rows into{" "}
          {col.unique.toLocaleString("en-US")} {col.unique === 1 ? "category" : "categories"} of “{col.name}”.
        </p>
      )}
      {col && task === "regression" && (
        <p className="task task-ok">
          Task: <strong>regression</strong>. Fathom will learn to predict the number in “{col.name}”, and report errors
          in the same units as “{col.name}”.
        </p>
      )}
      <TargetWarnings />
    </section>
  );
}
