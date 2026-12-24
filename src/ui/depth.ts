// M9a "the dive": the page is one descent. Each stage of the flow sits at a depth (in fathoms; one
// fathom is 1.8288 m). Pure, tested in tests/depth.test.ts. DepthZone.tsx and DepthGauge.tsx draw it.

export type ZoneId = "surface" | "checks" | "models" | "explore" | "export";

/** How far the user has got. Mirrors when each panel shows itself (see the panels in src/ui/). */
export interface DepthProgress {
  /** A file is loaded. */
  data: boolean;
  /** A target column is picked. */
  target: boolean;
  /** Pre-flight checks have finished. */
  checks: boolean;
  /** Models have finished training. */
  models: boolean;
}

export interface DepthZoneInfo {
  id: ZoneId;
  fathoms: number;
  title: string;
  /** One plain-language line under the title. */
  line: string;
}

export const DEPTH_ZONES: readonly DepthZoneInfo[] = [
  { id: "surface", fathoms: 0, title: "Surface", line: "Load a table and pick the column to predict." },
  { id: "checks", fathoms: 10, title: "Check the data", line: "Look for common mistakes before anything is trained." },
  { id: "models", fathoms: 30, title: "Train and compare", line: "Several kinds of model, ranked against a baseline." },
  {
    id: "explore",
    fathoms: 60,
    title: "Explore",
    line: "Your rows in 3D, where the model draws its lines, and its mistakes.",
  },
  { id: "export", fathoms: 100, title: "Take it home", line: "Download a model and test a row of your own." },
];

/** The id of a zone's <section>, for jumping to it. */
export function zoneDomId(id: ZoneId): string {
  return `zone-${id}`;
}

/** Fathoms to metres, rounded, for readers who don't know the unit. */
export function metres(fathoms: number): number {
  return Math.round(fathoms * 1.8288);
}

/** Null when the zone is open; otherwise what to do first (the earliest missing step). */
export function lockedText(id: ZoneId, p: DepthProgress): string | null {
  if (id === "surface") return null;
  if (!p.data) return "Load a file or press a sample dataset first (at the surface).";
  if (!p.target) return "Pick the column you want to predict first.";
  if (id === "checks") return null;
  if (!p.checks) return "Run the pre-flight checks first: press Check my data.";
  if (id === "models" || id === "explore") return null;
  if (!p.models) return "Train the models first: press Train models.";
  return null;
}

/** The stage after this one, once it is open and this one has done its part; its "Next: …" label. */
export function nextStage(id: ZoneId, p: DepthProgress): { id: ZoneId; label: string } | null {
  const done: Record<ZoneId, boolean> = { surface: p.data && p.target, checks: p.checks, models: p.models, explore: p.models, export: false };
  const next = DEPTH_ZONES[DEPTH_ZONES.findIndex((z) => z.id === id) + 1];
  if (!next || !done[id] || lockedText(next.id, p) !== null) return null;
  return { id: next.id, label: `Next: ${next.title.toLowerCase()}` };
}

/** The zones that are open, in order of depth. */
export function reachedZones(p: DepthProgress): ZoneId[] {
  return DEPTH_ZONES.filter((z) => lockedText(z.id, p) === null).map((z) => z.id);
}

/** The deepest open zone: the "you are this deep" mark on the gauge. */
export function deepestZone(p: DepthProgress): ZoneId {
  const open = reachedZones(p);
  return open[open.length - 1];
}

/**
 * Which zone the reader is in, from each zone's top edge (px from the top of the window, in depth
 * order): the last one whose top has passed 20% of the window height (high enough that a short,
 * locked zone that was just jumped to, about 290 px tall, still counts). The page leaves room at the
 * bottom (index.css, .seabed) so even the last zone can scroll up to that line.
 */
export function zoneIndexAt(tops: readonly number[], viewportHeight: number): number {
  const line = viewportHeight * 0.2;
  let idx = 0;
  tops.forEach((top, i) => {
    if (top <= line) idx = i;
  });
  return idx;
}
