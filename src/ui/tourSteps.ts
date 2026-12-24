// Guided tour (M8a): the steps, which ones can't be shown yet (and what to do first), and the camera
// easing. Pure, tested in tests/polish.test.ts. Tour.tsx shows the steps; scenes/TourCamera.tsx
// moves the 3D camera.
import type { ExploreTab } from "./exploreState";
import { EXPLAINERS, REGRESSION_EXPLAINERS } from "./explainers";

export type TourStep = {
  id: string;
  /** CSS selector of the panel to highlight. */
  panel: string;
  title: string;
  body: string;
  camera?: { position: [number, number, number]; target: [number, number, number] };
  needs?: "data" | "checks" | "models" | "cloud";
  /** M13b: the Explore tab this step is about. */
  tab?: ExploreTab;
};

export const TOUR_STEPS: readonly TourStep[] = [
  {
    id: "load",
    // The one-line version once the stage has shrunk (M13b).
    panel: ".dropzone, .surface-line",
    title: "1. Load a table",
    body: "Drop a CSV (or a ZIP with one CSV), or press a sample dataset. Fathom reads it in this browser: nothing is uploaded. Then pick the column you want to predict.",
  },
  {
    id: "checks",
    panel: ".preflight",
    title: "2. Check the data first",
    body: "Pre-flight checks look for common beginner mistakes: a column that gives the answer away (leakage), duplicate rows, ID columns, and classes that are rare. Fix or accept each finding before training.",
    needs: "data",
  },
  {
    id: "leaderboard",
    panel: ".leaderboard-panel",
    title: "3. Train and compare",
    body: "Fathom trains several kinds of model with cross-validation and ranks them. Compare against the baseline (always guessing the most common class): a model that can't beat it hasn't learned anything.",
    needs: "checks",
  },
  {
    id: "cloud",
    panel: ".explore-panel",
    title: "4. See your data in 3D",
    body: EXPLAINERS.cloud.slice(0, 2).join(" "),
    camera: { position: [1.7, 1.05, 1.75], target: [0, 0, 0] },
    needs: "checks",
    tab: "data",
  },
  {
    id: "boundaries",
    panel: ".boundary-controls",
    title: "5. Where the model draws its lines",
    body: EXPLAINERS.boundaries.join(" "),
    camera: { position: [0.25, 2.1, 0.55], target: [0, 0, 0] },
    needs: "cloud",
    tab: "model",
  },
  {
    id: "errors",
    panel: ".error-explorer",
    title: "6. Look at the mistakes",
    body: EXPLAINERS.errors.slice(0, 2).join(" "),
    camera: { position: [-1.35, 0.55, 1.2], target: [0, 0, 0] },
    needs: "cloud",
    tab: "mistakes",
  },
  {
    id: "export",
    panel: ".export-panel",
    title: "7. Take the model with you",
    body: "Download any model as a ZIP: a Python scorer always, and an ONNX file when it matches Python on the held-out rows. Then test a row of your own: it appears as a star in the 3D view.",
    needs: "models",
  },
];

/** M10b: tour text for a number target, by step id (steps not listed keep their classification text). */
export const REGRESSION_STEP_TEXT: Readonly<Record<string, string>> = {
  checks:
    "Pre-flight checks look for common beginner mistakes: a column that gives the answer away (leakage), duplicate rows, ID columns, and a target with a long tail or far outliers. Fix or accept each finding before training.",
  leaderboard:
    "Fathom trains several kinds of model with cross-validation and ranks them by RMSE, the typical size of an error in your target's units (lower is better). Compare against the baseline (always guessing the average): a model that can't beat it hasn't learned anything.",
  cloud: REGRESSION_EXPLAINERS.cloud.slice(0, 2).join(" "),
  boundaries: REGRESSION_EXPLAINERS.boundaries.join(" "),
  errors: REGRESSION_EXPLAINERS.errors.slice(0, 2).join(" "),
  export:
    "Download any model as a ZIP: a Python scorer always, and an ONNX file when its predictions match Python's within a ten-thousandth of the target's spread on the held-out rows. Then test a row of your own: you get a number, and the row appears as a star in the 3D view.",
};

/** How far the user has got. `cloud` means the 3D view is open (and models are trained). */
export interface TourProgress {
  data: boolean;
  checks: boolean;
  models: boolean;
  cloud: boolean;
}

const LADDER = ["data", "checks", "models", "cloud"] as const;

const FIRST_DO: Record<(typeof LADDER)[number], string> = {
  data: "Load a file or press a sample dataset first (at the top of the page).",
  checks: "Run the pre-flight checks first: press Check my data.",
  models: "Train the models first: press Train models.",
  cloud: "Open the 3D view first: press Explore your data.",
};

/**
 * Null when the step can be shown; otherwise what to do first. Steps build on each other, so the
 * earliest missing thing is named (no file yet → "load a file", even for the export step).
 */
export function blockedText(step: TourStep, p: TourProgress): string | null {
  if (!step.needs) return null;
  for (const need of LADDER.slice(0, LADDER.indexOf(step.needs) + 1)) {
    if (!p[need]) return FIRST_DO[need];
  }
  return null;
}

/** Smooth start and stop (0..1 → 0..1). */
export function easeInOutCubic(t: number): number {
  const x = Math.max(0, Math.min(1, t));
  return x < 0.5 ? 4 * x * x * x : 1 - (-2 * x + 2) ** 3 / 2;
}

export type Vec3 = [number, number, number];

/** Camera position (or target) part-way along an eased move. */
export function lerpVec(from: Vec3, to: Vec3, t: number): Vec3 {
  const e = easeInOutCubic(t);
  return [from[0] + (to[0] - from[0]) * e, from[1] + (to[1] - from[1]) * e, from[2] + (to[2] - from[2]) * e];
}

/** How long a camera move takes: none when the user asked for reduced motion. */
export function moveMs(reducedMotion: boolean): number {
  return reducedMotion ? 0 : 1200;
}
