// "Train models": ask the Python worker to run the model search on the data the checks loaded.
import { pythonBusy, useStore } from "../state/store";
import { newJobId, runSearchJob } from "../worker/client";
import { isSearchPayload, type SearchFamily } from "../worker/protocol";
import { devSearchBudget } from "./devFlags";
import { searchCheckCode } from "./leaderboard";

export async function runSearch(models: SearchFamily[], cvFolds: number, budgetSeconds: number): Promise<void> {
  const { preflight, setSearch } = useStore.getState();
  if (preflight.kind !== "done") return;
  // If the user re-runs the checks or changes the file/target meanwhile, the store resets
  // `search`, and this run's late events are dropped.
  const startedAt = performance.now();
  const isCurrent = () => {
    const s = useStore.getState().search;
    return s.kind === "running" && s.startedAt === startedAt;
  };
  const forced = devSearchBudget();
  if (forced !== null) {
    console.info(`[fathom] dev override: search budget ${forced} s instead of ${budgetSeconds} s (?searchBudget)`);
    budgetSeconds = forced;
  }
  if (pythonBusy(useStore.getState())) return;
  setSearch({ kind: "running", stage: "Starting", pct: 0, partials: [], startedAt, cvFolds });
  try {
    const payload = await runSearchJob(
      { type: "search", id: newJobId("search"), models, cvFolds, budgetSeconds },
      isCurrent,
    );
    if (!isSearchPayload(payload)) throw new Error("Python sent back an unexpected answer from the model search.");
    if (isCurrent()) setSearch({ kind: "done", payload, checkCode: searchCheckCode(payload), runId: startedAt });
  } catch (err) {
    const s = useStore.getState().search;
    if (isCurrent() && s.kind === "running") {
      setSearch({ kind: "error", message: err instanceof Error ? err.message : String(err), partials: s.partials });
    }
  }
}
