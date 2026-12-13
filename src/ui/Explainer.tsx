// The "What am I looking at?" toggle (M8a). Closed by default; the text comes from explainers.ts.
import { useState } from "react";
import { EXPLAINERS, type SceneId } from "./explainers";

export default function Explainer({ scene }: { scene: SceneId }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="explainer" data-scene={scene}>
      <button type="button" className="link" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        {open ? "Hide the explanation" : "What am I looking at?"}
      </button>
      {open && (
        <div className="explainer-body">
          {EXPLAINERS[scene].map((p) => (
            <p key={p.slice(0, 24)}>{p}</p>
          ))}
        </div>
      )}
    </div>
  );
}
