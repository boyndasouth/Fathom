// M10a: classification must not change. tests/fixtures/classification-baseline.json was captured from
// `main` (6dfd374) by python/tests/classification_baseline.py; the pytest of the same name checks that
// Python still produces exactly those payloads. This test checks the other half: the app's check codes
// for them are unchanged, and the payloads still pass the runtime checks with no `task` field.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { preflightCheckCode } from "../src/data/checkCode";
import { cloudCheckCode } from "../src/data/cloud";
import { rankResults, searchCheckCode } from "../src/data/leaderboard";
import { terrainCheckCode } from "../src/data/terrain";
import { isModelResult, isPreflightPayload, isSearchPayload, isTrialResult, type PreflightPayload, type SearchPayload, type TerrainPayload } from "../src/worker/protocol";

type Sample = {
  preflight: Omit<PreflightPayload, "ms">;
  search: Omit<SearchPayload, "seconds">;
  terrain: Pick<TerrainPayload, "family" | "skipped" | "trials"> & { tuned: unknown };
  cloud: { n: number; coords: number[]; labels: string[]; projectionCode: string };
};

const baseline = JSON.parse(readFileSync(new URL("./fixtures/classification-baseline.json", import.meta.url), "utf8")) as Record<string, Sample>;

/** Check codes on `main` for these payloads (desktop scikit-learn; the browser's may differ, compare like with like). */
const MAIN_CODES: Record<string, { preflight: string; search: string; terrain: string; cloud: string }> = {
  penguins: { preflight: "27e8a44b", search: "da9e65a6", terrain: "c0f0162a", cloud: "b55e3fa8" },
  "breast-cancer": { preflight: "a1b95fa5", search: "bd136e51", terrain: "874e2370", cloud: "e1bc8558" },
};

function codes(s: Sample) {
  return {
    preflight: preflightCheckCode({ ...s.preflight, ms: 0 }),
    search: searchCheckCode({ ...s.search, seconds: 0 }),
    terrain: terrainCheckCode(s.terrain),
    cloud: cloudCheckCode(new Float32Array(s.cloud.coords), s.cloud.n, s.cloud.labels),
  };
}

describe("classification is unchanged (M10a)", () => {
  for (const [name, sample] of Object.entries(baseline)) {
    it(`${name}: check codes match main`, () => {
      expect(codes(sample)).toEqual(MAIN_CODES[name]);
    });

    it(`${name}: payloads have no task field and still pass the runtime checks`, () => {
      expect(isPreflightPayload({ ...sample.preflight, ms: 1 })).toBe(true);
      const search = { ...sample.search, seconds: 1 };
      expect(isSearchPayload(search)).toBe(true);
      expect("task" in search).toBe(false);
      expect(search.results.every((r) => !("task" in r) && isModelResult(r))).toBe(true);
      expect(sample.terrain.trials.every((t) => isTrialResult({ ...t, seconds: 0 }) && !("task" in t))).toBe(true);
      // Ranking in the browser gives the same order as Python's.
      expect(rankResults(search.results).map((r) => r.modelId)).toEqual(search.results.map((r) => r.modelId));
    });
  }
});
