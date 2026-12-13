// M9b: timing for the sonar ping (points appear as a ring passes them) and the training pulse.
// Pure, no three.js: tested in tests/sonar.test.ts. src/scenes/Sonar.tsx runs the same formulas in
// the points' shader, so keep the two in step.

/** How long the ping takes to sweep from the centre to the farthest point. */
export const PING_MS = 1200;
/** How long one pulse (a model finished training) lasts. */
export const PULSE_MS = 500;
/** Width of the soft edge where points fade in behind the ring, as a fraction of the cloud radius. */
export const PING_SOFT = 0.12;

const easeOutCubic = (t: number) => 1 - (1 - t) ** 3;
const clamp01 = (t: number) => Math.max(0, Math.min(1, t));

/** Ring radius at a moment (0 → maxRadius over PING_MS, fast then slowing). */
export function pingFront(elapsedMs: number, maxRadius: number): number {
  return easeOutCubic(clamp01(elapsedMs / PING_MS)) * maxRadius;
}

/** How visible a point is (0..1): 1 once the ring has passed it, and always 1 once the ping is over. */
export function revealAt(distance: number, elapsedMs: number, maxRadius: number): number {
  if (elapsedMs >= PING_MS) return 1;
  const soft = Math.max(PING_SOFT * maxRadius, 1e-6);
  const t = clamp01((pingFront(elapsedMs, maxRadius) - (distance - soft)) / soft);
  return t * t * (3 - 2 * t); // smoothstep
}

/** Pulse strength: 0 → 1 → 0 over PULSE_MS, 0 outside it. */
export function pulseEnvelope(elapsedMs: number): number {
  if (elapsedMs <= 0 || elapsedMs >= PULSE_MS) return 0;
  return Math.sin((Math.PI * elapsedMs) / PULSE_MS);
}

/** How long an animation runs: 0 when the user asked for reduced motion. */
export function animationMs(kind: "ping" | "pulse", reducedMotion: boolean): number {
  if (reducedMotion) return 0;
  return kind === "ping" ? PING_MS : PULSE_MS;
}

/** Distance of the farthest point from the origin (the cloud is centred there): how far the ring goes. */
export function maxDistance(positions: Float32Array, count: number): number {
  let best = 0;
  for (let i = 0; i < count; i++) {
    const d = Math.hypot(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
    if (d > best) best = d;
  }
  return best;
}
