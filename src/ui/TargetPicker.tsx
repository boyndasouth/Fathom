import { isIdLike, MAX_CLASSES } from "../data/profile";
import { useStore } from "../state/store";

export default function TargetPicker() {
  const profile = useStore((s) => s.profile);
  const target = useStore((s) => s.targetColumn);
  const task = useStore((s) => s.taskType);
  const setTarget = useStore((s) => s.setTarget);
  if (!profile || profile.columns.length === 0) return null;
  const col = profile.columns.find((c) => c.name === target);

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
      {col && task === "classification" && (
        <p className="task task-ok">
          Task: <strong>classification</strong>. Fathom will learn to sort rows into{" "}
          {col.unique.toLocaleString("en-US")} {col.unique === 1 ? "category" : "categories"} of “{col.name}”.
          {col.unique < 2 && " A target needs at least 2 different values; pick another column."}
        </p>
      )}
      {col && task === "regression" && (
        <p className="task task-warn">
          “{col.name}” looks like a number to predict ({col.unique.toLocaleString("en-US")} different values, more
          than {MAX_CLASSES}). That is called regression. Regression isn't supported yet; pick a column with
          categories.
        </p>
      )}
      {col && isIdLike(col, profile.rows) && (
        <p className="task task-warn">
          Every row has a different value in “{col.name}”, so it looks like an ID. A model can't learn anything
          useful by predicting an ID.
        </p>
      )}
    </section>
  );
}
