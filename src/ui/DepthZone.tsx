// M9a: one stage of the dive. Shows its depth, title and a plain line; until the stage is reached it
// says what to do first and hides its panels.
import type { ReactNode } from "react";
import { DEPTH_ZONES, lockedText, metres, zoneDomId, type ZoneId } from "./depth";
import NextButton from "./NextButton";
import { useDepthProgress } from "./useDepthProgress";

export default function DepthZone({ id, children }: { id: ZoneId; children: ReactNode }) {
  const progress = useDepthProgress();
  const zone = DEPTH_ZONES.find((z) => z.id === id)!;
  const locked = lockedText(id, progress);
  const headId = `${zoneDomId(id)}-h`;
  return (
    <section
      id={zoneDomId(id)}
      className={`zone zone-${id}${locked ? " zone-locked" : ""}`}
      data-zone={id}
      aria-labelledby={headId}
    >
      <header className="zone-head">
        <span className="zone-depth">
          {zone.fathoms === 0 ? "0 fathoms · surface" : `${zone.fathoms} fathoms · ${metres(zone.fathoms)} m`}
        </span>
        <h2 id={headId} className="zone-title" tabIndex={-1}>
          {zone.title}
        </h2>
        <p className="zone-line">{zone.line}</p>
      </header>
      {locked ? <p className="zone-lock">{locked}</p> : <div className="zone-body">{children}</div>}
      <NextButton from={id} />
    </section>
  );
}
