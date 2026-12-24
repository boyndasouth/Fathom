// M13b: the three tabs around the 3D view. One canvas stays mounted; a tab only changes the layers and the
// panel beside it. The rules are pure (tested in tests/declutter.test.ts); the store lets the tour pick a tab.
import { create } from "zustand";
import type { Task } from "../worker/protocol";

export type ExploreTab = "data" | "model" | "mistakes";
export const EXPLORE_TABS: readonly ExploreTab[] = ["data", "model", "mistakes"];

export function tabLabel(tab: ExploreTab, task: Task): string {
  if (tab === "data") return "Your data";
  if (tab === "mistakes") return "Mistakes";
  return task === "regression" ? "Model's predictions" : "Model's boundaries";
}

/** What the dots are and how to move around. Shown before the 3D view opens, then on "Your data". */
export const cloudHint = (regression: boolean) =>
  `Every dot is one of your rows, coloured by its ${regression ? "target value (dark blue is low, yellow is high)" : "target class"}. Drag to turn the view, scroll to zoom, hover a dot to see what it is, and click it to see the whole row.`;

/** Why a tab can't be opened, or null. */
export function tabBlocked(tab: ExploreTab, s: { trained: boolean; training: boolean }): string | null {
  if (tab === "data" || s.trained) return null;
  return s.training ? "Wait for training to finish" : "Train models first";
}

/** The tab on screen: the chosen one, or "Your data" while the chosen one can't be opened. */
export function shownTab(chosen: ExploreTab, s: { trained: boolean; training: boolean }): ExploreTab {
  return tabBlocked(chosen, s) === null ? chosen : "data";
}

/** Arrow keys, Home and End move between the tabs that can be opened; null for any other key. */
export function tabForKey(key: string, from: ExploreTab, s: { trained: boolean; training: boolean }): ExploreTab | null {
  const open = EXPLORE_TABS.filter((t) => tabBlocked(t, s) === null);
  const i = open.indexOf(from);
  if (key === "ArrowRight") return open[(i + 1) % open.length];
  if (key === "ArrowLeft") return open[(i - 1 + open.length) % open.length];
  if (key === "Home") return open[0];
  if (key === "End") return open[open.length - 1];
  return null;
}

export const useExploreTab = create<{ tab: ExploreTab; setTab(tab: ExploreTab): void }>((set) => ({
  tab: "data",
  setTab: (tab) => set({ tab }),
}));
