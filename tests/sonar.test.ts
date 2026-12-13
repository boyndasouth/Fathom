import { describe, expect, it } from "vitest";
import { animationMs, maxDistance, pingFront, PING_MS, pulseEnvelope, PULSE_MS, revealAt } from "../src/data/sonar";

describe("sonar ping", () => {
  it("sweeps from the centre to the edge, then stays there", () => {
    expect(pingFront(0, 0.8)).toBe(0);
    expect(pingFront(PING_MS, 0.8)).toBeCloseTo(0.8);
    expect(pingFront(PING_MS * 3, 0.8)).toBeCloseTo(0.8);
    expect(pingFront(-50, 0.8)).toBe(0);
    // Fast then slowing: past halfway by half time.
    expect(pingFront(PING_MS / 2, 1)).toBeGreaterThan(0.5);
  });

  it("only grows", () => {
    let prev = -1;
    for (let t = 0; t <= PING_MS; t += 50) {
      const f = pingFront(t, 1);
      expect(f).toBeGreaterThanOrEqual(prev);
      prev = f;
    }
  });

  it("reveals points as the ring passes them", () => {
    expect(revealAt(0.5, 0, 1)).toBe(0);
    // The centre point appears almost at once; a far point only near the end.
    expect(revealAt(0, 60, 1)).toBeGreaterThan(0.9);
    expect(revealAt(0.95, PING_MS / 4, 1)).toBe(0);
    for (let t = 0; t <= PING_MS; t += 100) {
      const r = revealAt(0.4, t, 1);
      expect(r).toBeGreaterThanOrEqual(0);
      expect(r).toBeLessThanOrEqual(1);
    }
  });

  it("leaves every point visible when it ends, even ones past the edge", () => {
    expect(revealAt(1, PING_MS, 1)).toBe(1);
    expect(revealAt(5, PING_MS, 1)).toBe(1);
    expect(revealAt(0.3, PING_MS, 0)).toBe(1);
  });
});

describe("training pulse", () => {
  it("rises and falls once", () => {
    expect(pulseEnvelope(0)).toBe(0);
    expect(pulseEnvelope(PULSE_MS / 2)).toBeCloseTo(1);
    expect(pulseEnvelope(PULSE_MS)).toBe(0);
    expect(pulseEnvelope(PULSE_MS + 100)).toBe(0);
    expect(pulseEnvelope(-10)).toBe(0);
  });
});

describe("animation length", () => {
  it("is zero with reduced motion", () => {
    expect(animationMs("ping", true)).toBe(0);
    expect(animationMs("pulse", true)).toBe(0);
    expect(animationMs("ping", false)).toBe(PING_MS);
    expect(animationMs("pulse", false)).toBe(PULSE_MS);
    expect(PULSE_MS).toBeLessThan(600);
  });
});

describe("cloud radius", () => {
  it("is the farthest point from the origin", () => {
    expect(maxDistance(new Float32Array([0, 0, 0, 0.3, 0.4, 0, -0.1, 0, 0]), 3)).toBeCloseTo(0.5);
    expect(maxDistance(new Float32Array(0), 0)).toBe(0);
    // Only the first `count` points count.
    expect(maxDistance(new Float32Array([0.1, 0, 0, 9, 9, 9]), 1)).toBeCloseTo(0.1);
  });
});
