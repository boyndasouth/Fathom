// "Tune": ask the Python worker for a hyperparameter terrain of one family (M6b).
import { pythonBusy, useStore } from "../state/store";
import { newJobId, runTerrainJob } from "../worker/client";
import { isTerrainPayload, TERRAIN_GRID, type TuneFamily } from "../worker/protocol";
import { devSearchBudget } from "./devFlags";
import { terrainCheckCode } from "./terrain";

export const TUNE_FOLDS = 3;
export const TUNE_BUDGET = { min: 30, max: 300, default: 90, step: 10 } as const;

export async function runTune(family: TuneFamily, budgetSeconds: number): Promise<void> {
  const state = useStore.getState();
  if (state.search.kind !== "done" || pythonBusy(state)) return;
  const runId = state.search.runId;
  const startedAt = performance.now();
  const isCurrent = () => {
    const t = useStore.getState().tune;
    return t.kind === "running" && t.startedAt === startedAt;
  };
  const forced = devSearchBudget();
  if (forced !== null) budgetSeconds = forced;
  state.setTune({ kind: "running", family, startedAt, stage: "Starting", pct: 0, start: null, trials: [], runId });
  try {
    const payload = await runTerrainJob(
      { type: "search", id: newJobId(`tune-${family}`), models: [family], cvFolds: TUNE_FOLDS, budgetSeconds, terrain: { gridSize: TERRAIN_GRID.default } },
      isCurrent,
    );
    if (!isTerrainPayload(payload)) throw new Error("Python sent back an unexpected answer from tuning.");
    console.info(
      `[fathom] terrain ${family}: ${payload.trials.length} trials, ${payload.skipped} skipped, ${payload.seconds} s, code ${terrainCheckCode(payload)}` +
        (payload.tuned?.task === "regression" && payload.tuned.holdout
          ? `, tuned holdout R² ${payload.tuned.holdout.r2}, RMSE ${payload.tuned.holdout.rmse}`
          : payload.tuned?.task !== "regression" && payload.tuned?.holdout
            ? `, tuned holdout F1 ${payload.tuned.holdout.f1}`
            : ""),
    );
    if (isCurrent()) useStore.getState().setTune({ kind: "done", payload, runId, added: false });
  } catch (err) {
    const t = useStore.getState().tune;
    if (isCurrent() && t.kind === "running") {
      useStore.getState().setTune({ kind: "error", family, message: err instanceof Error ? err.message : String(err), start: t.start, trials: t.trials });
    }
  }
}
