// M9a: the depth gauge. A rail down the left edge (a strip along the top on narrow screens) with one
// mark per stage. Reached stages jump to their part of the page; the stage in view is marked; the
// line fills down to the deepest stage reached.
import { useEffect, useState } from "react";
import { DEPTH_ZONES, deepestZone, lockedText, zoneDomId, zoneIndexAt, type ZoneId } from "./depth";
import { useDepthProgress } from "./useDepthProgress";
import { prefersReducedMotion } from "./tourState";

/** Which zone the reader is in: checked on scroll and resize, at most once a frame. */
function useZoneInView(): ZoneId {
  const [inView, setInView] = useState<ZoneId>("surface");
  useEffect(() => {
    let frame = 0;
    const measure = () => {
      frame = 0;
      const tops = DEPTH_ZONES.map(
        (z) => document.getElementById(zoneDomId(z.id))?.getBoundingClientRect().top ?? Infinity,
      );
      setInView(DEPTH_ZONES[zoneIndexAt(tops, window.innerHeight)].id);
    };
    const onChange = () => {
      if (!frame) frame = requestAnimationFrame(measure);
    };
    measure();
    window.addEventListener("scroll", onChange, { passive: true });
    window.addEventListener("resize", onChange);
    return () => {
      window.removeEventListener("scroll", onChange);
      window.removeEventListener("resize", onChange);
      if (frame) cancelAnimationFrame(frame);
    };
  }, []);
  return inView;
}

export default function DepthGauge() {
  const progress = useDepthProgress();
  const inView = useZoneInView();
  const deepest = deepestZone(progress);
  const deepestIdx = DEPTH_ZONES.findIndex((z) => z.id === deepest);
  const current = DEPTH_ZONES.find((z) => z.id === inView)!;
  const maxFathoms = DEPTH_ZONES[DEPTH_ZONES.length - 1].fathoms;
  const fill = DEPTH_ZONES[deepestIdx].fathoms / maxFathoms;

  const jump = (id: ZoneId) => {
    document
      .getElementById(zoneDomId(id))
      ?.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "start" });
  };

  return (
    <nav className="gauge" aria-label="Stages">
      <p className="gauge-readout" aria-live="polite">
        <span className="gauge-num">{current.fathoms}</span>
        <span className="gauge-unit">fathoms</span>
      </p>
      <div className="gauge-rail" style={{ ["--fill" as string]: fill }}>
        <ol>
          {DEPTH_ZONES.map((z, i) => {
            const locked = lockedText(z.id, progress);
            const here = z.id === inView;
            const cls = `gauge-mark${locked ? " gauge-locked" : ""}${here ? " gauge-here" : ""}${i <= deepestIdx ? " gauge-reached" : ""}`;
            return (
              <li key={z.id} className={cls} style={{ ["--at" as string]: z.fathoms / maxFathoms }}>
                {locked ? (
                  <span className="gauge-btn" title={locked}>
                    <span className="gauge-dot" aria-hidden="true" />
                    <span className="gauge-label">
                      {z.title}
                      <span className="visually-hidden"> (not reached yet: {locked})</span>
                    </span>
                    <span className="gauge-f">{z.fathoms}</span>
                  </span>
                ) : (
                  <button
                    type="button"
                    className="gauge-btn"
                    aria-current={here ? "location" : undefined}
                    onClick={() => jump(z.id)}
                  >
                    <span className="gauge-dot" aria-hidden="true" />
                    <span className="gauge-label">{z.title}</span>
                    <span className="gauge-f">{z.fathoms}</span>
                  </button>
                )}
              </li>
            );
          })}
        </ol>
      </div>
    </nav>
  );
}
