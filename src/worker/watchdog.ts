// Stall watchdog for Python loading. Pure timer logic (no DOM, no worker), so it is
// unit-tested with fake timers.

export type StallReason = "idle" | "total";

export interface WatchdogOptions {
  /** Fire if no event arrives for this long. */
  idleMs: number;
  /** Fire if loading takes longer than this overall, even with events arriving. */
  totalMs: number;
  onStall(reason: StallReason): void;
}

export interface Watchdog {
  /** An event arrived: restart the idle timer. */
  kick(): void;
  /** Loading finished or was abandoned: never fire. */
  stop(): void;
}

export function createWatchdog({ idleMs, totalMs, onStall }: WatchdogOptions): Watchdog {
  let done = false;
  let idle: ReturnType<typeof setTimeout> | undefined;
  const clear = () => {
    clearTimeout(idle);
    clearTimeout(total);
  };
  const fire = (reason: StallReason) => {
    if (done) return;
    done = true;
    clear();
    onStall(reason);
  };
  const total = setTimeout(() => fire("total"), totalMs);
  idle = setTimeout(() => fire("idle"), idleMs);

  return {
    kick() {
      if (done) return;
      clearTimeout(idle);
      idle = setTimeout(() => fire("idle"), idleMs);
    },
    stop() {
      done = true;
      clear();
    },
  };
}
