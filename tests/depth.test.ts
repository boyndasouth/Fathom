import { describe, expect, it } from "vitest";
import {
  DEPTH_ZONES,
  deepestZone,
  lockedText,
  metres,
  reachedZones,
  zoneIndexAt,
  type DepthProgress,
} from "../src/ui/depth";

const none: DepthProgress = { data: false, target: false, checks: false, models: false };
const loaded: DepthProgress = { ...none, data: true, target: true };
const checked: DepthProgress = { ...loaded, checks: true };
const trained: DepthProgress = { ...checked, models: true };

describe("depth zones", () => {
  it("are in order of depth, starting at the surface", () => {
    expect(DEPTH_ZONES.map((z) => z.id)).toEqual(["surface", "checks", "models", "explore", "export"]);
    const f = DEPTH_ZONES.map((z) => z.fathoms);
    expect(f[0]).toBe(0);
    expect([...f].sort((a, b) => a - b)).toEqual(f);
  });

  it("open one stage at a time", () => {
    expect(reachedZones(none)).toEqual(["surface"]);
    expect(reachedZones({ ...none, data: true })).toEqual(["surface"]);
    expect(reachedZones(loaded)).toEqual(["surface", "checks"]);
    expect(reachedZones(checked)).toEqual(["surface", "checks", "models", "explore"]);
    expect(reachedZones(trained)).toEqual(["surface", "checks", "models", "explore", "export"]);
  });

  it("name the earliest missing step", () => {
    expect(lockedText("surface", none)).toBeNull();
    expect(lockedText("export", none)).toMatch(/Load a file/);
    expect(lockedText("checks", { ...none, data: true })).toMatch(/Pick the column/);
    expect(lockedText("explore", loaded)).toMatch(/Check my data/);
    expect(lockedText("export", checked)).toMatch(/Train models/);
    expect(lockedText("export", trained)).toBeNull();
  });

  it("know the deepest open zone", () => {
    expect(deepestZone(none)).toBe("surface");
    expect(deepestZone(checked)).toBe("explore");
    expect(deepestZone(trained)).toBe("export");
  });

  it("convert fathoms to metres", () => {
    expect(metres(10)).toBe(18);
    expect(metres(100)).toBe(183);
  });

  it("know which zone the reader is in", () => {
    // Window 1000 px tall; the 20% line is at 200 px.
    expect(zoneIndexAt([0, 900, 2000, 3000, 4000], 1000)).toBe(0);
    // Jumped to a short zone (its top at the window top): that zone, not the one below the middle.
    expect(zoneIndexAt([-1500, 8, 290, 1200, 2400], 1000)).toBe(1);
    expect(zoneIndexAt([-3000, -2000, -500, 180, 2400], 1000)).toBe(3);
    // Several short locked zones on one screen: still the one at the top.
    expect(zoneIndexAt([-900, 8, 300, 600, 900], 1000)).toBe(1);
    // Zones that aren't found (Infinity) never count.
    expect(zoneIndexAt([0, Infinity, Infinity, Infinity, Infinity], 1000)).toBe(0);
  });
});
