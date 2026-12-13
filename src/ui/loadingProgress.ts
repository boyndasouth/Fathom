// Loading screen (M8a): turns the Python worker's progress (0-100, see pyodide.worker.ts `init`) into a
// list of steps. Pure, tested in tests/polish.test.ts.

export interface LoadStep {
  id: string;
  label: string;
  /** The worker's pct where this step starts (each step ends where the next starts; the last at 100). */
  from: number;
}

/** Matches pyodide.worker.ts: Pyodide 2-20, then the four packages over 20-85, then set-up 85-100. */
export const LOAD_STEPS: readonly LoadStep[] = [
  { id: "python", label: "Python (Pyodide)", from: 0 },
  { id: "numpy", label: "numpy", from: 20 },
  { id: "pandas", label: "pandas", from: 36.25 },
  { id: "scipy", label: "scipy", from: 52.5 },
  { id: "scikit-learn", label: "scikit-learn", from: 68.75 },
  { id: "setup", label: "Starting scikit-learn and Fathom's code", from: 85 },
];

export type StepState = "done" | "current" | "waiting";

/** Each step's state for a progress value. Values outside 0-100 are clamped. */
export function stepStates(pct: number, steps: readonly LoadStep[] = LOAD_STEPS): StepState[] {
  const p = Math.max(0, Math.min(100, Number.isFinite(pct) ? pct : 0));
  return steps.map((s, i) => {
    const end = i + 1 < steps.length ? steps[i + 1].from : 100;
    if (p >= end) return "done";
    return p >= s.from ? "current" : "waiting";
  });
}

/** The line under the steps: what this load downloads, honestly. */
export function downloadNote(cached: boolean): string {
  return cached
    ? "Loading from this device (Fathom is stored for offline use), so nothing is downloaded."
    : "First visit downloads about 90 MB (Python, scikit-learn and the table engine). Later visits load from this device.";
}
