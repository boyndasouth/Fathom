// M13b: the tab strip above the 3D view (and floating on it in full screen).
import { useRef } from "react";
import type { Task } from "../worker/protocol";
import { EXPLORE_TABS, tabBlocked, tabForKey, tabLabel, type ExploreTab } from "./exploreState";

export default function ExploreTabs({ tab, onTab, task, trained, training }: {
  tab: ExploreTab;
  onTab(tab: ExploreTab): void;
  task: Task;
  trained: boolean;
  training: boolean;
}) {
  const refs = useRef<Partial<Record<ExploreTab, HTMLButtonElement | null>>>({});
  const state = { trained, training };
  return (
    <div className="explore-tabs" role="tablist" aria-label="What to explore">
      {EXPLORE_TABS.map((t) => {
        const blocked = tabBlocked(t, state);
        return (
          <button
            key={t}
            ref={(el) => void (refs.current[t] = el)}
            type="button"
            role="tab"
            aria-selected={t === tab}
            tabIndex={t === tab ? 0 : -1}
            disabled={blocked !== null}
            onClick={() => onTab(t)}
            onKeyDown={(e) => {
              const next = tabForKey(e.key, t, state);
              if (!next) return;
              e.preventDefault();
              onTab(next);
              refs.current[next]?.focus();
            }}
          >
            {tabLabel(t, task)}
            {blocked && <span className="tab-why">{blocked}</span>}
          </button>
        );
      })}
    </div>
  );
}
