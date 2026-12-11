// Deterministic synthetic tabular data for SPIKE C (and later perf tests).

/** mulberry32: tiny seeded PRNG returning floats in [0, 1). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const CATEGORIES: Record<string, string[]> = {
  region: ["north", "south", "east", "west"],
  plan: ["free", "basic", "plus", "pro", "team", "edu", "trial", "legacy"],
  channel: ["web", "app", "store"],
};

/**
 * Build a CSV with `rows` rows: 10 numeric columns (num_0..num_9),
 * 3 categorical columns (region, plan, channel) and a binary `target`.
 * Same seed and row count always give the same text.
 */
export function makeSyntheticCsv(rows: number, seed = 42): string {
  const rand = mulberry32(seed);
  const gauss = () => {
    const u = Math.max(rand(), 1e-12);
    const v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const weights = Array.from({ length: 10 }, (_, i) => (i % 2 === 0 ? 1 : -1) * (1 / (i + 1)));
  const catNames = Object.keys(CATEGORIES);
  const header = [...weights.map((_, i) => `num_${i}`), ...catNames, "target"].join(",");
  const lines: string[] = [header];

  for (let r = 0; r < rows; r++) {
    const nums = weights.map(() => gauss());
    let z = nums.reduce((acc, x, i) => acc + x * weights[i], 0);
    const cats = catNames.map((name) => {
      const levels = CATEGORIES[name];
      const k = Math.floor(rand() * levels.length);
      z += (k - levels.length / 2) * 0.15;
      return levels[k];
    });
    const p = 1 / (1 + Math.exp(-z));
    const target = rand() < p ? 1 : 0;
    lines.push([...nums.map((x) => x.toFixed(5)), ...cats, String(target)].join(","));
  }
  return lines.join("\n") + "\n";
}
