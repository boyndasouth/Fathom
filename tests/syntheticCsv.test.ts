import { describe, expect, it } from "vitest";
import { makeSyntheticCsv, mulberry32 } from "../src/spikes/syntheticCsv";

describe("mulberry32", () => {
  it("is deterministic for a seed", () => {
    const a = mulberry32(42);
    const b = mulberry32(42);
    for (let i = 0; i < 100; i++) expect(a()).toBe(b());
  });
});

describe("makeSyntheticCsv", () => {
  it("is deterministic and has the expected shape", () => {
    const a = makeSyntheticCsv(500, 42);
    expect(a).toBe(makeSyntheticCsv(500, 42));
    expect(a).not.toBe(makeSyntheticCsv(500, 7));

    const lines = a.trimEnd().split("\n");
    expect(lines).toHaveLength(501);
    const header = lines[0].split(",");
    expect(header).toHaveLength(14);
    expect(header.at(-1)).toBe("target");
    for (const line of lines.slice(1)) {
      const cells = line.split(",");
      expect(cells).toHaveLength(14);
      expect(["0", "1"]).toContain(cells[13]);
    }
  });

  it("produces both classes", () => {
    const targets = makeSyntheticCsv(1000).trimEnd().split("\n").slice(1).map((l) => l.split(",")[13]);
    const ones = targets.filter((t) => t === "1").length;
    expect(ones).toBeGreaterThan(200);
    expect(ones).toBeLessThan(800);
  });
});
