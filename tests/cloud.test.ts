import { describe, expect, it, vi } from "vitest";
import {
  cloudCheckCode,
  groupClasses,
  MAX_GROUPS,
  mulberry32,
  normalizeToUnitCube,
  OKABE_ITO,
  OTHER,
  pcAxisLabel,
  pickNearest,
  samplingNote,
  throttle,
  umapCapNote,
  umapEpochs,
  umapInput,
} from "../src/data/cloud";

describe("mulberry32", () => {
  it("gives the same sequence for the same seed", () => {
    const a = mulberry32(42);
    const b = mulberry32(42);
    const seqA = Array.from({ length: 1000 }, a);
    const seqB = Array.from({ length: 1000 }, b);
    expect(seqA).toEqual(seqB);
  });
  it("gives a different sequence for a different seed", () => {
    expect(Array.from({ length: 5 }, mulberry32(1))).not.toEqual(Array.from({ length: 5 }, mulberry32(2)));
  });
  it("stays in [0, 1) and looks uniform", () => {
    const r = mulberry32(7);
    let sum = 0;
    for (let i = 0; i < 10_000; i++) {
      const v = r();
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThan(1);
      sum += v;
    }
    expect(sum / 10_000).toBeCloseTo(0.5, 1);
  });
});

describe("normalizeToUnitCube", () => {
  const pts = (rows: number[][]) => Float32Array.from(rows.flat());

  it("centres the cloud and fits the widest axis to length 1", () => {
    const v = pts([[0, 0, 0], [10, 2, 1], [5, 1, 0.5]]);
    const { positions, scale, center } = normalizeToUnitCube(v, 3, 0);
    expect(center).toEqual([5, 1, 0.5]);
    expect(scale).toBeCloseTo(0.1);
    const xs = [positions[0], positions[3], positions[6]];
    expect(Math.min(...xs)).toBeCloseTo(-0.5);
    expect(Math.max(...xs)).toBeCloseTo(0.5);
  });

  it("uses one scale for every axis, so shapes are kept", () => {
    const v = pts([[0, 0, 0], [4, 1, 0], [0, 0, 2]]);
    const { positions } = normalizeToUnitCube(v, 3, 0);
    // y range 1 and z range 2 stay at 1/4 and 1/2 of the x range 4.
    expect(positions[4] - positions[1]).toBeCloseTo(0.25);
    expect(positions[8] - positions[2]).toBeCloseTo(0.5);
  });

  it("is the same for every dataset scale (same camera works)", () => {
    const a = pts([[1, 2, 3], [4, 6, 8], [0, -1, 2], [3, 3, 3]]);
    const b = a.map((x) => x * 1000 + 50);
    const na = normalizeToUnitCube(a, 4, 0).positions;
    const nb = normalizeToUnitCube(b, 4, 0).positions;
    na.forEach((x, i) => expect(nb[i]).toBeCloseTo(x, 4));
  });

  it("lets a trimmed outlier sit outside the cube instead of shrinking the rest", () => {
    const rows = Array.from({ length: 1000 }, (_, i) => [i / 999, (i % 10) / 9, 0]);
    rows.push([1000, 0, 0]);
    const { positions } = normalizeToUnitCube(pts(rows), rows.length, 0.005);
    const bulkX = rows.slice(0, 1000).map((_, i) => positions[i * 3]);
    expect(Math.max(...bulkX) - Math.min(...bulkX)).toBeGreaterThan(0.9);
    expect(positions[1000 * 3]).toBeGreaterThan(0.5);
  });

  it("handles a single point or all-equal points without dividing by zero", () => {
    const { positions, scale } = normalizeToUnitCube(pts([[3, 3, 3], [3, 3, 3]]), 2);
    expect(scale).toBe(1);
    expect(Array.from(positions)).toEqual([0, 0, 0, 0, 0, 0]);
  });
});

describe("groupClasses", () => {
  it("colours every class when there are at most 8, largest first, ties by name", () => {
    const labels = ["b", "a", "a", "c", "c", "b", "a"];
    const { groups, groupOf } = groupClasses(labels);
    expect(groups.map((g) => [g.name, g.count])).toEqual([["a", 3], ["b", 2], ["c", 2]]);
    expect(groups.map((g) => g.color)).toEqual(OKABE_ITO.slice(0, 3));
    expect(Array.from(groupOf)).toEqual([1, 0, 0, 2, 2, 1, 0]);
  });

  it("keeps exactly 8 classes without an Other group", () => {
    const labels = Array.from({ length: 8 }, (_, i) => `k${i}`);
    const { groups } = groupClasses(labels);
    expect(groups).toHaveLength(8);
    expect(groups.some((g) => g.name === OTHER)).toBe(false);
    expect(new Set(groups.map((g) => g.color)).size).toBe(8);
  });

  it("shows the 7 largest plus Other above 8 classes, and counts add up", () => {
    const labels: string[] = [];
    for (let k = 0; k < 12; k++) for (let j = 0; j <= k; j++) labels.push(`class${k}`);
    const { groups, groupOf } = groupClasses(labels);
    expect(groups).toHaveLength(MAX_GROUPS);
    expect(groups.slice(0, 7).map((g) => g.name)).toEqual(["class11", "class10", "class9", "class8", "class7", "class6", "class5"]);
    const other = groups[7];
    expect(other.name).toBe(OTHER);
    expect(other.members.sort()).toEqual(["class0", "class1", "class2", "class3", "class4"]);
    expect(other.count).toBe(1 + 2 + 3 + 4 + 5);
    expect(groups.reduce((s, g) => s + g.count, 0)).toBe(labels.length);
    expect(groupOf[labels.indexOf("class0")]).toBe(7);
  });

  it("is deterministic: the same labels always get the same colours", () => {
    const labels = ["x", "y", "z", "y", "x", "x"];
    expect(groupClasses(labels)).toEqual(groupClasses([...labels]));
  });
});

describe("labels and notes", () => {
  it("formats PCA axis labels as % of spread", () => {
    expect(pcAxisLabel(0, 0.3412)).toBe("PC1 (34% of spread)");
    expect(pcAxisLabel(2, 0.004)).toBe("PC3 (<1% of spread)");
    expect(pcAxisLabel(1, 0)).toBe("PC2 (0% of spread)");
  });
  it("announces sampling only when sampled", () => {
    expect(samplingNote(20_000, 50_000, 42)).toBe("Showing 20,000 of 50,000 rows (random sample, seed 42)");
    expect(samplingNote(891, 891, 42)).toBeNull();
    expect(umapCapNote(10_000, 20_000)).toBe("UMAP shows 10,000 of 20,000 points");
    expect(umapCapNote(891, 891)).toBeNull();
  });
});

describe("UMAP input", () => {
  it("takes the first rows of the matrix as plain arrays", () => {
    const v = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(umapInput(v, 4, 2, 3)).toEqual([[1, 2], [3, 4], [5, 6]]);
    expect(umapInput(v, 2, 4)).toEqual([[1, 2, 3, 4], [5, 6, 7, 8]]);
  });
  it("uses UMAP-js's default epoch counts", () => {
    expect([umapEpochs(100), umapEpochs(4000), umapEpochs(7000), umapEpochs(10_000)]).toEqual([500, 400, 300, 200]);
  });
});

describe("pickNearest", () => {
  // Identity view-projection: clip space = world space, so x,y in [-1, 1] map onto the screen.
  const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const positions = Float32Array.from([0, 0, 0, 0.5, 0.5, 0, -0.5, -0.5, 0.5]);
  const all = () => true;

  it("finds the point under the pointer", () => {
    // (0.5, 0.5) → screen (150, 50) on a 200×200 canvas.
    expect(pickNearest(positions, all, I, 200, 200, 151, 51)).toBe(1);
    expect(pickNearest(positions, all, I, 200, 200, 100, 100)).toBe(0);
  });
  it("returns -1 when nothing is close enough", () => {
    expect(pickNearest(positions, all, I, 200, 200, 10, 190, 8)).toBe(-1);
  });
  it("skips hidden points", () => {
    expect(pickNearest(positions, (i) => i !== 1, I, 200, 200, 151, 51)).toBe(-1);
  });
  it("prefers the point nearer the camera on a tie", () => {
    const stacked = Float32Array.from([0, 0, 0.5, 0, 0, -0.5]);
    expect(pickNearest(stacked, all, I, 200, 200, 100, 100)).toBe(1);
  });
});

describe("throttle", () => {
  it("runs at most once per interval and keeps the last call", () => {
    vi.useFakeTimers();
    let t = 0;
    const calls: number[] = [];
    const f = throttle((x: number) => calls.push(x), 33, () => t);
    f(1);
    t = 10;
    f(2);
    t = 20;
    f(3);
    expect(calls).toEqual([1]);
    t = 33;
    vi.advanceTimersByTime(33);
    expect(calls).toEqual([1, 3]);
    f.cancel();
    vi.useRealTimers();
  });
});

describe("cloudCheckCode", () => {
  const c = Float32Array.from([0.1, 0.2, 0.3, 1, 2, 3]);
  it("is stable for the same cloud and changes with coordinates or labels", () => {
    expect(cloudCheckCode(c, 2, ["a", "b"])).toBe(cloudCheckCode(Float32Array.from(c), 2, ["a", "b"]));
    expect(cloudCheckCode(c, 2, ["a", "b"])).toMatch(/^[0-9a-f]{8}$/);
    expect(cloudCheckCode(c, 2, ["a", "b"])).not.toBe(cloudCheckCode(Float32Array.from([0.1, 0.2, 0.3, 1, 2, 3.0001]), 2, ["a", "b"]));
    expect(cloudCheckCode(c, 2, ["a", "b"])).not.toBe(cloudCheckCode(c, 2, ["ab", ""]));
  });
});
