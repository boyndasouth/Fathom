// "Train models": ask the Python worker to run the model search on the data the checks loaded.
// M12: when the neural network is ticked, Python searches the other families first (with the network left out
// of its request, so runs without it are exactly as before). Then, with what is left of the time budget:
// Python's `matrices` → the TF.js worker trains each fold and the final network → Python's `registerExternal`
// loads the weights into a scikit-learn copy and scores it → the row joins the leaderboard.
import { pythonBusy, useStore } from "../state/store";
import { newJobId, runJob, runSearchJob } from "../worker/client";
import { isMatricesPayload, isRegisterExternalPayload, isSearchPayload, type AnyModelResult, type AnySearchPayload, type SearchFamily } from "../worker/protocol";
import { stopNetworkTraining, trainNetwork } from "../worker/tfjsClient";
import { devSearchBudget } from "./devFlags";
import { MLP_FAMILY, mergePartial, networkParams, networkRow, rankResults, searchCheckCode } from "./leaderboard";
import { MLP, mlpKind, SKIPPED_BEFORE_START, type MlpJob } from "./mlp";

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
  const withNetwork = models.includes(MLP_FAMILY);
  const pythonModels = models.filter((f) => f !== MLP_FAMILY);
  setSearch({ kind: "running", stage: "Starting", pct: 0, partials: [], startedAt, cvFolds });
  try {
    const answer = await runSearchJob(
      { type: "search", id: newJobId("search"), models: pythonModels, cvFolds, budgetSeconds },
      isCurrent,
    );
    if (!isSearchPayload(answer)) throw new Error("Python sent back an unexpected answer from the model search.");
    let payload: AnySearchPayload = answer;
    if (withNetwork && isCurrent()) {
      const left = budgetSeconds - (performance.now() - startedAt) / 1000;
      payload = await addNetwork(payload, left, isCurrent);
      payload = { ...payload, seconds: Math.round((performance.now() - startedAt) / 10) / 100 };
    }
    if (isCurrent()) setSearch({ kind: "done", payload, checkCode: searchCheckCode(payload), runId: startedAt });
  } catch (err) {
    const s = useStore.getState().search;
    if (isCurrent() && s.kind === "running") {
      setSearch({ kind: "error", message: err instanceof Error ? err.message : String(err), partials: s.partials });
    }
  }
}

/** Train the network in TF.js and add its row (done, skipped for time, or failed) to the finished Python search. */
async function addNetwork(payload: AnySearchPayload, budgetLeft: number, isCurrent: () => boolean): Promise<AnySearchPayload> {
  const task = payload.task ?? "classification";
  const seed = useStore.getState().seed;
  const progress = (stage: string, pct: number, row?: AnyModelResult) => {
    if (isCurrent()) useStore.getState().searchProgress(stage, pct, row);
    else stopNetworkTraining();
  };
  let row: AnyModelResult;
  let tooGood = payload.tooGood;
  if (budgetLeft <= 0) {
    row = networkRow(task, "skipped_budget", SKIPPED_BEFORE_START, seed);
  } else {
    try {
      progress("Neural network: preparing its data", 0);
      const m = await runJob({ type: "matrices", id: newJobId("matrices"), cvFolds: payload.cvFolds, maxRows: MLP.maxRows });
      if (!isMatricesPayload(m)) throw new Error("Python sent back unexpected data for the neural network.");
      const classes = m.classes?.length ?? 0;
      const job: MlpJob = {
        kind: mlpKind(task, classes),
        classes,
        nFeatures: m.nFeatures,
        folds: m.folds,
        final: m.final,
        targetMean: m.targetMean,
        targetStd: m.targetStd,
        seed,
        budgetSeconds: budgetLeft,
      };
      const { outcome, backend } = await trainNetwork(job, (stage, pct) => progress(stage, pct));
      if (!isCurrent()) return payload;
      if (outcome.status === "skipped_budget") {
        row = networkRow(task, "skipped_budget", outcome.note, seed);
      } else {
        progress("Neural network: checking its scikit-learn copy", 100);
        const reg = await runJob({
          type: "registerExternal",
          id: newJobId("register"),
          modelId: "mlp_tfjs",
          family: "mlp_tfjs",
          weights: outcome.weights,
          foldPredictions: outcome.foldPredictions,
          finalPredictions: outcome.finalPredictions,
          finalRows: outcome.finalRows,
          fitSeconds: outcome.fitSeconds,
          params: networkParams(seed, backend),
        });
        if (!isRegisterExternalPayload(reg)) throw new Error("Python sent back an unexpected answer for the neural network.");
        row = reg.result;
        tooGood = reg.tooGood;
      }
    } catch (err) {
      if (!isCurrent()) return payload;
      const msg = err instanceof Error ? err.message : String(err);
      row = networkRow(task, "failed", `This model failed to train: ${msg}`.slice(0, 300), seed);
    }
  }
  progress(row.status === "done" ? "Neural network: done" : "Neural network: not added", 100, row);
  const results = rankResults(mergePartial<AnyModelResult>(payload.results, row));
  return { ...payload, results, tooGood } as AnySearchPayload;
}
