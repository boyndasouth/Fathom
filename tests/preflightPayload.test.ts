import { describe, expect, it } from "vitest";
import { fnv1a, preflightCheckCode } from "../src/data/checkCode";
import {
  isLoadCsvResult,
  isPreflightPayload,
  shortPythonError,
  type PreflightPayload,
} from "../src/worker/protocol";

const good = (): PreflightPayload => ({
  findings: [
    {
      check: "leakage",
      severity: "high",
      columns: ["leaky"],
      title: "\"leaky\" alone predicts the target almost perfectly",
      explanation: "…",
      fix: "…",
      evidence: { balanced_accuracy: 0.994, rows_used: 2000 },
    },
    {
      check: "imbalance",
      severity: "warning",
      columns: ["target"],
      title: "t",
      explanation: "e",
      fix: "f",
      evidence: { smallest_class: "yes", smallest_share: 0.07 },
    },
  ],
  columns: [
    { column: "age", kind: "numeric", action: "impute_scale", reason: "r" },
    { column: "id", kind: "numeric", action: "drop", reason: "r" },
  ],
  rows: 2000,
  ms: 512.3,
});

describe("isPreflightPayload", () => {
  it("accepts a valid payload, including an empty one", () => {
    expect(isPreflightPayload(good())).toBe(true);
    expect(isPreflightPayload({ findings: [], columns: [], rows: 0, ms: 0 })).toBe(true);
  });

  it("rejects non-objects and missing parts", () => {
    for (const x of [null, undefined, 1, "x", [], {}]) expect(isPreflightPayload(x)).toBe(false);
    const { findings: _f, ...noFindings } = good();
    expect(isPreflightPayload(noFindings)).toBe(false);
    expect(isPreflightPayload({ ...good(), ms: Number.NaN })).toBe(false);
    expect(isPreflightPayload({ ...good(), rows: -1 })).toBe(false);
    expect(isPreflightPayload({ ...good(), rows: 1.5 })).toBe(false);
  });

  it("rejects unknown names and wrong field types in findings", () => {
    const bad = (patch: Record<string, unknown>) => {
      const p = good();
      return { ...p, findings: [{ ...p.findings[0], ...patch }] };
    };
    expect(isPreflightPayload(bad({ check: "nope" }))).toBe(false);
    expect(isPreflightPayload(bad({ severity: "critical" }))).toBe(false);
    expect(isPreflightPayload(bad({ columns: "leaky" }))).toBe(false);
    expect(isPreflightPayload(bad({ columns: [1] }))).toBe(false);
    expect(isPreflightPayload(bad({ fix: undefined }))).toBe(false);
    expect(isPreflightPayload(bad({ evidence: { a: null } }))).toBe(false);
    expect(isPreflightPayload(bad({ evidence: { a: Number.POSITIVE_INFINITY } }))).toBe(false);
  });

  it("rejects unknown kinds and actions in the column plan", () => {
    const p = good();
    expect(isPreflightPayload({ ...p, columns: [{ ...p.columns[0], kind: "image" }] })).toBe(false);
    expect(isPreflightPayload({ ...p, columns: [{ ...p.columns[0], action: "keep" }] })).toBe(false);
    expect(isPreflightPayload({ ...p, columns: [{ column: "a", kind: "numeric", action: "drop" }] })).toBe(false);
  });
});

describe("isLoadCsvResult", () => {
  it("checks counts", () => {
    expect(isLoadCsvResult({ rows: 900, columns: 12, droppedMissingTarget: 0 })).toBe(true);
    expect(isLoadCsvResult({ rows: 900, columns: 12 })).toBe(false);
    expect(isLoadCsvResult({ rows: "900", columns: 12, droppedMissingTarget: 0 })).toBe(false);
  });
});

describe("shortPythonError", () => {
  const tb = (last: string) =>
    `Traceback (most recent call last):\n  File "/lib/python3.14/site-packages/x.py", line 3, in f\n    raise\n${last}\n`;

  it("shows our own FathomError messages as they are", () => {
    expect(shortPythonError(tb('fathom.worker_api.FathomError: The target column "x" was not found in the CSV.'))).toBe(
      'The target column "x" was not found in the CSV.',
    );
  });

  it("keeps only the last line of other Python errors", () => {
    expect(shortPythonError(tb("ValueError: could not convert string to float: 'abc'"))).toBe(
      "Python error: ValueError: could not convert string to float: 'abc'",
    );
  });

  it("caps the length and handles empty input", () => {
    expect(shortPythonError(tb(`MemoryError: ${"x".repeat(1000)}`)).length).toBe(300);
    expect(shortPythonError("")).toBe("Unknown Python error.");
    expect(shortPythonError("Python isn't ready yet.")).toBe("Python isn't ready yet.");
  });
});

describe("check code", () => {
  it("is stable and ignores timing", () => {
    expect(fnv1a("")).toBe("811c9dc5");
    expect(fnv1a("a")).toBe("e40c292c");
    expect(preflightCheckCode(good())).toBe(preflightCheckCode({ ...good(), ms: 9999 }));
    expect(preflightCheckCode(good())).not.toBe(preflightCheckCode({ ...good(), rows: 1999 }));
  });
});
