// M13b: what a finished stage says once it has shrunk to a line. Pure, tested in tests/declutter.test.ts.
import type { Finding, Task } from "../worker/protocol";

const n = (x: number) => x.toLocaleString("en-US");

/** "titanic.csv · 900 rows · predicting Survived (classification)"; `rows` is the full file's. */
export function surfaceLine(s: { fileName: string; rows: number; target: string; task: Task; sample?: { rows: number; seed: number } }): string {
  return [
    s.fileName,
    `${n(s.rows)} rows`,
    ...(s.sample ? [`sample of ${n(s.sample.rows)} rows (seed ${s.sample.seed})`] : []),
    `predicting ${s.target} (${s.task})`,
  ].join(" · ");
}

/** The findings that always stay in view: one line each, High first, then Warning. */
export function findingLines(findings: readonly Finding[]): { severity: "high" | "warning"; label: string; title: string }[] {
  const of = (severity: "high" | "warning", label: string) =>
    findings.filter((f) => f.severity === severity).map((f) => ({ severity, label, title: f.title }));
  return [...of("high", "High"), ...of("warning", "Warning")];
}

/** Shown when "Change" reopens the first stage; null when there is nothing to lose. */
export function changeWarning(has: { checks: boolean; models: boolean }): string | null {
  if (!has.checks && !has.models) return null;
  return `Changing the file, the target or the sample clears your ${has.models ? "checks and trained models" : "checks"}.`;
}
