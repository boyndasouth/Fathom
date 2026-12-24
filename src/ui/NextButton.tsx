// M13b: "Next: … ↓" at the end of a stage, once the next stage is open. Moves the page and the keyboard there.
import { nextStage, zoneDomId, type ZoneId } from "./depth";
import { useStages } from "./stageState";
import { prefersReducedMotion } from "./tourState";
import { useDepthProgress } from "./useDepthProgress";

function goTo(id: ZoneId) {
  // After the page has redrawn: leaving the first stage makes it shorter.
  requestAnimationFrame(() =>
    requestAnimationFrame(() => {
      const zone = document.getElementById(zoneDomId(id));
      zone?.querySelector<HTMLElement>(".zone-title")?.focus({ preventScroll: true });
      zone?.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "start" });
    }),
  );
}

export default function NextButton({ from }: { from: ZoneId }) {
  const next = nextStage(from, useDepthProgress());
  if (!next) return null;
  return (
    <button
      type="button"
      className="next-stage"
      onClick={() => {
        if (from === "surface") useStages.getState().confirm();
        goTo(next.id);
      }}
    >
      {next.label} <span aria-hidden="true">↓</span>
    </button>
  );
}
