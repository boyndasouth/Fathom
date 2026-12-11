import { describe, expect, it } from "vitest";
import { checkSize, LIMITS } from "../src/data/limits";

describe("checkSize", () => {
  it("keeps the agreed thresholds", () => {
    expect(LIMITS).toEqual({ warnBytes: 100_000_000, warnRows: 300_000, sampleRows: 50_000 });
  });
  it("is quiet at or below both limits", () => {
    expect(checkSize(LIMITS.warnBytes, LIMITS.warnRows)).toEqual({ tooBig: false, reasons: [] });
    expect(checkSize(54_000, 900).tooBig).toBe(false);
  });
  it("warns on too many rows", () => {
    const c = checkSize(41_000_000, 400_000);
    expect(c.tooBig).toBe(true);
    expect(c.reasons).toEqual(["It has 400,000 rows (more than 300,000)."]);
  });
  it("warns on too many bytes", () => {
    const c = checkSize(LIMITS.warnBytes + 1, 10);
    expect(c.tooBig).toBe(true);
    expect(c.reasons[0]).toMatch(/^The file is 100 MB \(more than about 100 MB\)\.$/);
  });
  it("gives both reasons when both apply", () => {
    expect(checkSize(250_000_000, 2_000_000).reasons).toHaveLength(2);
  });
});
