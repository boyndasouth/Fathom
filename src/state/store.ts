import { create } from "zustand";
import { detectTask, guessTarget, type DatasetProfile, type TaskType } from "../data/profile";
import { mergePartial, rankResults, searchCheckCode } from "../data/leaderboard";
import { taskOf } from "../worker/protocol";
import type { AnyModelResult, AnySearchPayload, AnyTerrainPayload, AnyTrialResult, CellValue, PreflightPayload, TerrainStart, TuneFamily } from "../worker/protocol";
import type { StallReason } from "../worker/watchdog";

export type WorkerStatus =
  | { kind: "loading"; stage: string; /** 0-100 from the worker's progress events. */ pct?: number }
  | { kind: "ready"; pyodideVersion: string; sklearnVersion: string }
  | { kind: "error"; message: string }
  /** Loading took too long (watchdog); the worker was terminated and can be restarted. */
  | { kind: "stalled"; reason: StallReason };

export type PreflightState =
  | { kind: "idle" }
  | { kind: "running"; stage: string; pct: number }
  | {
      kind: "done";
      payload: PreflightPayload;
      /** Same data + seed must give the same code (findings and column plan only, not timing). */
      checkCode: string;
      droppedMissingTarget: number;
      sampled: boolean;
      /** M10a: the task Python ran the checks for (training and tuning use the same). */
      task: TaskType;
    }
  | { kind: "error"; message: string };

export type SearchState =
  | { kind: "idle" }
  | {
      kind: "running";
      stage: string;
      pct: number;
      /** Finished models so far, in arrival order (the table ranks them). */
      partials: AnyModelResult[];
      /** performance.now() when the search started, for the elapsed timer. */
      startedAt: number;
      cvFolds: number;
    }
  /** `runId`: the run's start time. Adding a tuned model changes `payload` but keeps `runId`
   *  (the other fitted models in Python are unchanged, so boundary and explanation caches stay valid). */
  | { kind: "done"; payload: AnySearchPayload; checkCode: string; runId: number }
  | { kind: "error"; message: string; partials: AnyModelResult[] };

/** M6b: tuning one family on the hyperparameter terrain. `runId`: the search it was started after. */
export type TuneState =
  | { kind: "idle" }
  | {
      kind: "running";
      family: TuneFamily;
      startedAt: number;
      stage: string;
      pct: number;
      start: TerrainStart | null;
      trials: AnyTrialResult[];
      runId: number;
    }
  | { kind: "done"; payload: AnyTerrainPayload; runId: number; added: boolean }
  | { kind: "error"; family: TuneFamily; message: string; start: TerrainStart | null; trials: AnyTrialResult[] };

/** M7a: a hand-entered row from the test-a-row form, drawn as a star in the 3D cloud (PCA view). */
export interface TestRowMark {
  /** Position in the cloud's PCA (from Python's predictRow, the same PCA as the 3D view). */
  rowPca: [number, number, number];
  /** The prediction as shown (a class, or for regression the formatted number). */
  predicted: string;
  /** M10b, regression: the predicted value (the star takes its colour from the colour scale). */
  value?: number;
  modelLabel: string;
  /** Which engine made the prediction shown to the user. */
  engine: "onnx" | "python";
}

export type DbStatus = { kind: "loading" } | { kind: "ready" } | { kind: "error"; message: string };

export interface LoadedFile {
  /** Shown to the user, e.g. "titanic.csv" or "data.zip → titanic.csv". */
  name: string;
  /** Size of the CSV text in bytes (after unzipping). */
  bytes: number;
  /** Rows in the full file, even when a sample is active. */
  rows: number;
  /** Time from drop to first profile on screen. */
  loadMs: number;
}

interface FathomState {
  workerStatus: WorkerStatus;
  dbStatus: DbStatus;
  file: LoadedFile | null;
  profile: DatasetProfile | null;
  targetColumn: string | null;
  /** The task used: the user's override (M10a) when set, otherwise the detected one. */
  taskType: TaskType | null;
  /** What the target picker's rule detects for the target column (M10a). */
  detectedTask: TaskType | null;
  /** M10a "Treat as": the user's choice, or null to follow the detection. Reset when the target changes. */
  taskOverride: TaskType | null;
  seed: number;
  sampled: boolean;
  /** Fingerprint of the sampled rows: same file + same seed must give the same value. */
  sampleId: string | null;
  /** Plain text of what is running right now ("Reading file…"), or null. */
  busy: string | null;
  error: string | null;
  preflight: PreflightState;
  search: SearchState;
  tune: TuneState;
  /** M7a: original values of the row pinned in the 3D cloud (prefills the test-a-row form), or null. */
  selectedRow: Record<string, CellValue> | null;
  /** M7a: the test-a-row result shown as a star in the cloud, or null. */
  testRow: TestRowMark | null;

  setWorkerStatus(s: WorkerStatus): void;
  setDbStatus(s: DbStatus): void;
  setBusy(msg: string | null): void;
  setError(msg: string | null): void;
  /** New file: replaces profile, guesses a target. */
  setLoaded(file: LoadedFile, profile: DatasetProfile): void;
  /** Same file, new profile (sample on/off): keeps the chosen target if it still exists. */
  setProfile(profile: DatasetProfile, sampleId: string | null): void;
  setTarget(name: string): void;
  /** M10a: treat the target as categories or numbers. Clears checks and models (Python must reload). */
  setTask(task: TaskType): void;
  /** Also clears any leaderboard: new checks mean new data in Python. */
  setPreflight(p: PreflightState): void;
  setSearch(s: SearchState): void;
  /** Search progress; a `partial` result is merged into the running leaderboard. */
  searchProgress(stage: string, pct: number, partial?: AnyModelResult): void;
  setTune(t: TuneState): void;
  /** A terrain partial: the start message or one finished trial. */
  tuneProgress(stage: string, pct: number, part?: { start?: TerrainStart; trial?: AnyTrialResult }): void;
  /** Put the finished tune's model on the leaderboard (same search run only). Returns false if it can't. */
  addTunedToLeaderboard(): boolean;
  setSelectedRow(row: Record<string, CellValue> | null): void;
  setTestRow(mark: TestRowMark | null): void;
  /** A new file failed to load: forget the previous one so the screen never mixes the two. */
  clearFile(error: string): void;
}

function taskFor(profile: DatasetProfile, target: string | null): TaskType | null {
  const col = profile.columns.find((c) => c.name === target);
  return col ? detectTask(col) : null;
}

export const useStore = create<FathomState>()((set, get) => ({
  workerStatus: { kind: "loading", stage: "Starting" },
  dbStatus: { kind: "loading" },
  file: null,
  profile: null,
  targetColumn: null,
  taskType: null,
  detectedTask: null,
  taskOverride: null,
  seed: 42,
  sampled: false,
  sampleId: null,
  busy: null,
  error: null,
  preflight: { kind: "idle" },
  search: { kind: "idle" },
  tune: { kind: "idle" },
  selectedRow: null,
  testRow: null,

  setWorkerStatus: (workerStatus) => set({ workerStatus }),
  setSelectedRow: (selectedRow) => set({ selectedRow }),
  setTestRow: (testRow) => set({ testRow }),
  setDbStatus: (dbStatus) => set({ dbStatus }),
  setBusy: (busy) => set({ busy }),
  setError: (error) => set({ error, busy: null }),
  setLoaded: (file, profile) => {
    const targetColumn = guessTarget(profile) || null;
    set({
      file,
      profile,
      sampled: profile.sampled,
      sampleId: null,
      targetColumn,
      taskType: taskFor(profile, targetColumn),
      detectedTask: taskFor(profile, targetColumn),
      taskOverride: null,
      busy: null,
      error: null,
      preflight: { kind: "idle" },
      search: { kind: "idle" },
      tune: { kind: "idle" },
      selectedRow: null,
      testRow: null,
    });
  },
  setProfile: (profile, sampleId) => {
    const prev = get().targetColumn;
    const targetColumn = profile.columns.some((c) => c.name === prev) ? prev : guessTarget(profile) || null;
    // Same target column: keep the user's "Treat as" choice (only the sample changed).
    const taskOverride = targetColumn === prev ? get().taskOverride : null;
    const detectedTask = taskFor(profile, targetColumn);
    set({
      profile,
      sampled: profile.sampled,
      sampleId,
      targetColumn,
      detectedTask,
      taskOverride,
      taskType: targetColumn ? (taskOverride ?? detectedTask) : null,
      busy: null,
      error: null,
      preflight: { kind: "idle" },
      search: { kind: "idle" },
      tune: { kind: "idle" },
      selectedRow: null,
      testRow: null,
    });
  },
  clearFile: (error) =>
    set({ file: null, profile: null, targetColumn: null, taskType: null, detectedTask: null, taskOverride: null, sampled: false, sampleId: null, busy: null, error, preflight: { kind: "idle" }, search: { kind: "idle" }, tune: { kind: "idle" }, selectedRow: null, testRow: null }),
  setTarget: (name) => {
    const { profile } = get();
    if (!profile) return;
    const detectedTask = taskFor(profile, name);
    set({ targetColumn: name, taskType: detectedTask, detectedTask, taskOverride: null, preflight: { kind: "idle" }, search: { kind: "idle" }, tune: { kind: "idle" }, selectedRow: null, testRow: null });
  },
  setTask: (task) => {
    const { targetColumn, detectedTask, taskType } = get();
    if (!targetColumn || task === taskType) return;
    set({ taskType: task, taskOverride: task === detectedTask ? null : task, preflight: { kind: "idle" }, search: { kind: "idle" }, tune: { kind: "idle" }, selectedRow: null, testRow: null });
  },
  setPreflight: (preflight) => set({ preflight, search: { kind: "idle" }, tune: { kind: "idle" }, selectedRow: null, testRow: null }),
  // A new search replaces every model in Python, the tuned one included.
  setSearch: (search) => set(search.kind === "running" ? { search, tune: { kind: "idle" }, testRow: null } : { search }),
  setTune: (tune) => set({ tune }),
  tuneProgress: (stage, pct, part) => {
    const cur = get().tune;
    if (cur.kind !== "running") return;
    set({
      tune: {
        ...cur,
        stage,
        pct,
        start: part?.start ?? cur.start,
        trials: part?.trial ? [...cur.trials, part.trial] : cur.trials,
      },
    });
  },
  addTunedToLeaderboard: () => {
    const { tune, search } = get();
    if (tune.kind !== "done" || tune.added || !tune.payload.tuned || search.kind !== "done" || search.runId !== tune.runId) return false;
    const tuned = tune.payload.tuned;
    if (taskOf(tuned) !== taskOf(search.payload)) return false;
    const results = rankResults(mergePartial<AnyModelResult>(search.payload.results, tuned));
    const payload = { ...search.payload, results } as AnySearchPayload;
    set({ search: { ...search, payload, checkCode: searchCheckCode(payload) }, tune: { ...tune, added: true } });
    return true;
  },
  searchProgress: (stage, pct, partial) => {
    const cur = get().search;
    if (cur.kind !== "running") return;
    set({ search: { ...cur, stage, pct, partials: partial ? mergePartial(cur.partials, partial) : cur.partials } });
  },
}));

/** Python is busy with a model search or a tune: other requests must wait. */
export const pythonBusy = (s: { search: SearchState; tune: TuneState }): boolean => s.search.kind === "running" || s.tune.kind === "running";
