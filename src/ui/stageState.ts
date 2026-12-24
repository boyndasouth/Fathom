// M13b: whether the first stage has shrunk to its one line. It shrinks when the user moves on ("Next", or
// "Check my data"), not when a file loads: Fathom only guesses the target, so the user gets to see it first.
import { create } from "zustand";
import { useStore } from "../state/store";

interface StageState {
  /** The file and target "Next" was pressed for; another file or target needs a new look. */
  confirmed: { profile: unknown; target: string | null; task: string | null } | null;
  /** "Change" was pressed: the stage is open again. */
  editing: boolean;
  confirm(): void;
  setEditing(on: boolean): void;
}

export const useStages = create<StageState>((set) => ({
  confirmed: null,
  editing: false,
  confirm: () => {
    const { profile, targetColumn: target, taskType: task } = useStore.getState();
    set({ confirmed: { profile, target, task }, editing: false });
  },
  setEditing: (editing) => set({ editing }),
}));

// Starting the checks is moving on, too.
useStore.subscribe((s, prev) => {
  if (s.preflight.kind === "running" && prev.preflight.kind !== "running") useStages.setState({ editing: false });
});

export function useSurfaceCollapsed(): boolean {
  const { confirmed, editing } = useStages();
  const profile = useStore((s) => s.profile);
  const target = useStore((s) => s.targetColumn);
  const task = useStore((s) => s.taskType);
  const checksStarted = useStore((s) => s.preflight.kind !== "idle");
  if (!profile || !target || !task || editing) return false;
  return checksStarted || (confirmed?.profile === profile && confirmed.target === target && confirmed.task === task);
}
