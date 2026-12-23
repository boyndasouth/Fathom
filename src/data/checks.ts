// "Check my data": send the CSV to the Python worker, then run the pre-flight checks.
import { useStore } from "../state/store";
import { newJobId, runJob } from "../worker/client";
import { isLoadCsvResult, isPreflightPayload } from "../worker/protocol";
import { preflightCheckCode } from "./checkCode";
import { csvTextForPython } from "./ingest";

export async function runChecks(): Promise<void> {
  const store = useStore.getState();
  const { profile, targetColumn, seed, sampled, taskType } = store;
  if (!profile || !targetColumn || !taskType) return;
  const task = taskType;
  // If the user changes the file, sample or target while this runs, drop the stale result.
  const stillCurrent = () => {
    const s = useStore.getState();
    return s.profile === profile && s.targetColumn === targetColumn && s.taskType === task && s.preflight.kind === "running";
  };
  const onProgress = (stage: string, pct: number) => {
    if (stillCurrent()) useStore.getState().setPreflight({ kind: "running", stage, pct });
  };

  try {
    store.setPreflight({ kind: "running", stage: sampled ? "Preparing the sample" : "Preparing the file", pct: 0 });
    const csvText = await csvTextForPython();
    if (!stillCurrent()) return;
    onProgress("Reading the data in Python", 3);
    const loaded = await runJob({ type: "loadCsv", id: newJobId("loadCsv"), csvText, targetColumn, seed, task });
    if (!isLoadCsvResult(loaded)) throw new Error("Python sent back an unexpected answer while reading the data.");
    if (!stillCurrent()) return;
    const payload = await runJob({ type: "preflight", id: newJobId("preflight") }, onProgress);
    if (!isPreflightPayload(payload)) throw new Error("Python sent back an unexpected answer from the checks.");
    if (!stillCurrent()) return;
    useStore.getState().setPreflight({
      kind: "done",
      payload,
      checkCode: preflightCheckCode(payload),
      droppedMissingTarget: loaded.droppedMissingTarget,
      sampled,
      task: loaded.task ?? "classification",
    });
  } catch (err) {
    if (stillCurrent()) {
      useStore.getState().setPreflight({ kind: "error", message: err instanceof Error ? err.message : String(err) });
    }
  }
}
