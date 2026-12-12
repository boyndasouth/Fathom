import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { PY_LOAD_IDLE_MS, PY_LOAD_TOTAL_MS } from "../src/data/limits";
import { createWatchdog } from "../src/worker/watchdog";

describe("createWatchdog", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("keeps the agreed limits", () => {
    expect(PY_LOAD_IDLE_MS).toBe(45_000);
    expect(PY_LOAD_TOTAL_MS).toBe(150_000);
  });

  it("fires 'idle' when no event arrives in time", () => {
    const onStall = vi.fn();
    createWatchdog({ idleMs: 45_000, totalMs: 150_000, onStall });
    vi.advanceTimersByTime(44_999);
    expect(onStall).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(onStall).toHaveBeenCalledExactlyOnceWith("idle");
  });

  it("kick() restarts the idle timer", () => {
    const onStall = vi.fn();
    const dog = createWatchdog({ idleMs: 45_000, totalMs: 150_000, onStall });
    vi.advanceTimersByTime(40_000);
    dog.kick();
    vi.advanceTimersByTime(40_000);
    expect(onStall).not.toHaveBeenCalled();
    vi.advanceTimersByTime(5_000);
    expect(onStall).toHaveBeenCalledExactlyOnceWith("idle");
  });

  it("fires 'total' even when events keep arriving", () => {
    const onStall = vi.fn();
    const dog = createWatchdog({ idleMs: 45_000, totalMs: 150_000, onStall });
    for (let t = 0; t < 149; t++) {
      vi.advanceTimersByTime(1_000);
      dog.kick();
    }
    expect(onStall).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1_000);
    expect(onStall).toHaveBeenCalledExactlyOnceWith("total");
    vi.advanceTimersByTime(200_000);
    expect(onStall).toHaveBeenCalledTimes(1);
  });

  it("never fires after stop(), and kick() after stop() is harmless", () => {
    const onStall = vi.fn();
    const dog = createWatchdog({ idleMs: 2_000, totalMs: 2_000, onStall });
    vi.advanceTimersByTime(1_000);
    dog.stop();
    dog.kick();
    vi.advanceTimersByTime(10_000);
    expect(onStall).not.toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("fires only once when both limits are equal (forced 2 s stall)", () => {
    const onStall = vi.fn();
    createWatchdog({ idleMs: 2_000, totalMs: 2_000, onStall });
    vi.advanceTimersByTime(5_000);
    expect(onStall).toHaveBeenCalledTimes(1);
  });
});
