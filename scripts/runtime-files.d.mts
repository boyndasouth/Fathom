// Types for runtime-files.mjs (so the TypeScript tests can import it).
export interface LockPackage {
  name: string;
  file_name: string;
  sha256?: string;
  depends?: string[];
  [k: string]: unknown;
}
export interface Lock {
  packages: Record<string, LockPackage>;
  [k: string]: unknown;
}
export interface PlanEntry {
  file_name: string;
  sha256?: string;
  group: "python" | "exporter";
  url?: string;
}
export interface Limits {
  maxFileBytes: number;
  maxFiles: number;
}
export const LIMITS: Limits;
export const FILE_COUNT_SHARE: number;
export const PART_BYTES: number;
export const PYTHON_PACKAGES: string[];
export const EXPORTER_LOCK_PACKAGES: string[];
export const EXTRA_WHEELS: { name: string; version: string; file_name: string; url: string; sha256: string; depends: string[] }[];
export const CORE_FILES: Record<string, { file_name: string; sha256: string }[]>;
export function normName(name: string): string;
export function resolveLockPackages(lock: Lock, names: string[]): LockPackage[];
export function downloadPlan(lock: Lock, version: string): PlanEntry[];
export function limitProblems(files: { path: string; bytes: number }[], limits?: Limits, share?: number): string[];
export function splitRanges(size: number, partBytes?: number): [number, number][];
