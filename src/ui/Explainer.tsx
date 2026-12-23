// The "What am I looking at?" toggle (M8a). Closed by default; the text comes from explainers.ts.
// M10b: a number target gets the regression wording (REGRESSION_EXPLAINERS).
import { useState } from "react";
import { activeTask } from "../data/task";
import { useStore } from "../state/store";
import { EXPLAINERS, REGRESSION_EXPLAINERS, type SceneId } from "./explainers";

export default function Explainer({ scene }: { scene: SceneId }) {
  const [open, setOpen] = useState(false);
  const texts = useStore(activeTask) === "regression" ? REGRESSION_EXPLAINERS : EXPLAINERS;
  return (
    <div className="explainer" data-scene={scene}>
      <button type="button" className="link" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        {open ? "Hide the explanation" : "What am I looking at?"}
      </button>
      {open && (
        <div className="explainer-body">
          {texts[scene].map((p) => (
            <p key={p.slice(0, 24)}>{p}</p>
          ))}
        </div>
      )}
    </div>
  );
}
