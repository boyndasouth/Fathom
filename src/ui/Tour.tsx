// Guided tour (M8a): a small card that walks through the app in 7 steps, highlights each panel, and
// turns the 3D view (scenes/TourCamera.tsx). Skip, Back and Next; restart from "Take the tour".
// A step whose panel isn't on the page yet says what to do first. Respects prefers-reduced-motion.
import { useEffect, useState } from "react";
import { useStore } from "../state/store";
import { useExploreTab } from "./exploreState";
import { prefersReducedMotion, useTour } from "./tourState";
import { blockedText, TOUR_STEPS, type TourProgress } from "./tourSteps";
import { activeTask, tourStepsFor } from "../data/task";

function cloudOpen(): boolean {
  return typeof document !== "undefined" && document.querySelector(".cloud .cloud-stage canvas") !== null;
}

/** "Take the tour" (and "Restart the tour"). */
export function TourButton() {
  const open = useTour((s) => s.open);
  const start = useTour((s) => s.start);
  const [used, setUsed] = useState(false);
  if (open) return null;
  return (
    <button
      type="button"
      className="tour-start"
      onClick={() => {
        setUsed(true);
        start();
      }}
    >
      {used ? "Restart the tour" : "Take the tour"}
    </button>
  );
}

export default function Tour() {
  const { open, index, go, close } = useTour();
  const hasFile = useStore((s) => s.file !== null);
  const checked = useStore((s) => s.preflight.kind === "done");
  const trained = useStore((s) => s.search.kind === "done");
  // M10b: a regression target gets every step, in regression wording.
  const task = useStore(activeTask);
  const steps = tourStepsFor(TOUR_STEPS, task);
  // The 3D view lives in its own component; look for it while the tour is open.
  const [cloud, setCloud] = useState(false);
  useEffect(() => {
    if (!open) return;
    const t = setInterval(() => setCloud(cloudOpen()), 400);
    return () => clearInterval(t);
  }, [open]);

  const step = steps[Math.min(index, steps.length - 1)];
  const progress: TourProgress = { data: hasFile, checks: checked, models: trained, cloud: cloud && trained };
  const blocked = blockedText(step, progress);
  const target = blocked ? null : step.panel;

  // M13b: open the Explore tab the step is about.
  const tab = blocked ? undefined : step.tab;
  useEffect(() => {
    if (open && tab) useExploreTab.getState().setTab(tab);
  }, [open, tab]);

  // Highlight and scroll to the step's panel (once it is there).
  useEffect(() => {
    if (!open || !target) return;
    let el: Element | null = null;
    const find = () => {
      el = document.querySelector(target);
      if (!el) return false;
      el.classList.add("tour-highlight");
      el.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "center" });
      return true;
    };
    const t = find() ? null : setInterval(() => find() && t && clearInterval(t), 400);
    return () => {
      if (t) clearInterval(t);
      (el as Element | null)?.classList.remove("tour-highlight");
    };
  }, [open, target]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, close]);

  if (!open) return null;
  const last = index >= steps.length - 1;
  return (
    <aside className="tour-card" role="dialog" aria-modal="false" aria-labelledby="tour-title">
      <p className="tour-count">
        Step {Math.min(index, steps.length - 1) + 1} of {steps.length}
      </p>
      <h3 id="tour-title">{step.title}</h3>
      <p>{step.body}</p>
      {blocked && <p className="notice tour-blocked">{blocked}</p>}
      {!blocked && step.camera && !cloud && <p className="hint">Open the 3D view (Explore your data) to see the camera move.</p>}
      <div className="tour-buttons">
        <button type="button" onClick={close}>
          Skip the tour
        </button>
        <button type="button" onClick={() => go(index - 1)} disabled={index === 0}>
          Back
        </button>
        <button type="button" onClick={() => (last ? close() : go(index + 1))}>
          {last ? "Finish" : "Next"}
        </button>
      </div>
    </aside>
  );
}
