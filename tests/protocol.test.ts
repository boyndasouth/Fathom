import { describe, expect, it } from "vitest";
import { isEvt } from "../src/worker/protocol";

describe("isEvt", () => {
  it("accepts every valid event shape", () => {
    expect(isEvt({ type: "ready", pyodideVersion: "314.0.8", sklearnVersion: "1.8.0" })).toBe(true);
    expect(isEvt({ type: "progress", id: "init", stage: "Loading", pct: 40 })).toBe(true);
    expect(isEvt({ type: "result", id: "j1", payload: { a: 1 } })).toBe(true);
    expect(isEvt({ type: "result", id: "j1", payload: null })).toBe(true);
    expect(isEvt({ type: "error", id: "init", message: "boom" })).toBe(true);
  });

  it("rejects non-objects", () => {
    for (const x of [null, undefined, 1, "ready", [], true]) {
      expect(isEvt(x)).toBe(false);
    }
  });

  it("rejects unknown types and request messages", () => {
    expect(isEvt({ type: "init" })).toBe(false);
    expect(isEvt({ type: "nope", id: "x" })).toBe(false);
    expect(isEvt({})).toBe(false);
  });

  it("rejects events with missing or wrongly typed fields", () => {
    expect(isEvt({ type: "ready" })).toBe(false);
    expect(isEvt({ type: "ready", pyodideVersion: 314, sklearnVersion: "1.8.0" })).toBe(false);
    expect(isEvt({ type: "ready", pyodideVersion: "314.0.8" })).toBe(false);
    expect(isEvt({ type: "progress", id: "x", stage: "s" })).toBe(false);
    expect(isEvt({ type: "progress", id: "x", stage: "s", pct: Number.NaN })).toBe(false);
    expect(isEvt({ type: "result", id: "x" })).toBe(false);
    expect(isEvt({ type: "result", payload: 1 })).toBe(false);
    expect(isEvt({ type: "error", id: "x" })).toBe(false);
    expect(isEvt({ type: "error", id: 1, message: "m" })).toBe(false);
  });
});
