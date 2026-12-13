// Guided tour state (M8a): whether it is open, which step, and the camera move the 3D view should make.
import { create } from "zustand";
import { TOUR_STEPS, type TourStep } from "./tourSteps";

export interface CameraMove {
  /** Changes on every request, so the same view can be asked for twice. */
  seq: number;
  position: [number, number, number];
  target: [number, number, number];
}

interface TourState {
  open: boolean;
  index: number;
  camera: CameraMove | null;
  start(): void;
  go(index: number): void;
  close(): void;
}

let seq = 0;

function cameraFor(step: TourStep | undefined): CameraMove | null {
  return step?.camera ? { seq: ++seq, ...step.camera } : null;
}

export const useTour = create<TourState>((set) => ({
  open: false,
  index: 0,
  camera: null,
  start: () => set({ open: true, index: 0, camera: cameraFor(TOUR_STEPS[0]) }),
  go: (index) => {
    const i = Math.max(0, Math.min(TOUR_STEPS.length - 1, index));
    set((s) => ({ index: i, camera: cameraFor(TOUR_STEPS[i]) ?? s.camera }));
  },
  close: () => set({ open: false }),
}));

export function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;
}
