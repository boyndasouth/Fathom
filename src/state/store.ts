import { create } from "zustand";
import { detectTask, guessTarget, type DatasetProfile, type TaskType } from "../data/profile";
import type { PreflightPayload } from "../worker/protocol";
import type { StallReason } from "../worker/watchdog";

export type WorkerStatus =
  | { kind: "loading"; stage: string }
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
    }
  | { kind: "error"; message: string };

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
  taskType: TaskType | null;
  seed: number;
  sampled: boolean;
  /** Fingerprint of the sampled rows: same file + same seed must give the same value. */
  sampleId: string | null;
  /** Plain text of what is running right now ("Reading file…"), or null. */
  busy: string | null;
  error: string | null;
  preflight: PreflightState;

  setWorkerStatus(s: WorkerStatus): void;
  setDbStatus(s: DbStatus): void;
  setBusy(msg: string | null): void;
  setError(msg: string | null): void;
  /** New file: replaces profile, guesses a target. */
  setLoaded(file: LoadedFile, profile: DatasetProfile): void;
  /** Same file, new profile (sample on/off): keeps the chosen target if it still exists. */
  setProfile(profile: DatasetProfile, sampleId: string | null): void;
  setTarget(name: string): void;
  setPreflight(p: PreflightState): void;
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
  seed: 42,
  sampled: false,
  sampleId: null,
  busy: null,
  error: null,
  preflight: { kind: "idle" },

  setWorkerStatus: (workerStatus) => set({ workerStatus }),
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
      busy: null,
      error: null,
      preflight: { kind: "idle" },
    });
  },
  setProfile: (profile, sampleId) => {
    const prev = get().targetColumn;
    const targetColumn = profile.columns.some((c) => c.name === prev) ? prev : guessTarget(profile) || null;
    set({
      profile,
      sampled: profile.sampled,
      sampleId,
      targetColumn,
      taskType: taskFor(profile, targetColumn),
      busy: null,
      error: null,
      preflight: { kind: "idle" },
    });
  },
  clearFile: (error) =>
    set({ file: null, profile: null, targetColumn: null, taskType: null, sampled: false, sampleId: null, busy: null, error, preflight: { kind: "idle" } }),
  setTarget: (name) => {
    const { profile } = get();
    if (!profile) return;
    set({ targetColumn: name, taskType: taskFor(profile, name), preflight: { kind: "idle" } });
  },
  setPreflight: (preflight) => set({ preflight }),
}));
