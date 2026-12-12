// Size guard. One place for every "this is too big" number.

export const LIMITS = {
  /** Warn above about 100 MB of CSV text (after unzipping). */
  warnBytes: 100_000_000,
  /** Warn above this many rows. */
  warnRows: 300_000,
  /** Size of the one-click sample. M0 measured a 100-tree forest at 23-30 s on 50k rows. */
  sampleRows: 50_000,
} as const;

/**
 * Python loading watchdog (M2). Live loads took 23-80 s, and one stalled for over 120 s while
 * downloading packages. Show "Try again" when no progress arrives for this long...
 */
export const PY_LOAD_IDLE_MS = 45_000;
/** ...or when loading takes longer than this in total. */
export const PY_LOAD_TOTAL_MS = 150_000;

export interface SizeCheck {
  tooBig: boolean;
  /** Plain-language reasons, empty when the file is fine. */
  reasons: string[];
}

function formatMb(bytes: number): string {
  return `${Math.round(bytes / 1_000_000).toLocaleString("en-US")} MB`;
}

/** Decide whether to show the "large file" warning. Pure, so it can be unit-tested. */
export function checkSize(bytes: number, rows: number): SizeCheck {
  const reasons: string[] = [];
  if (bytes > LIMITS.warnBytes) {
    reasons.push(`The file is ${formatMb(bytes)} (more than about ${formatMb(LIMITS.warnBytes)}).`);
  }
  if (rows > LIMITS.warnRows) {
    reasons.push(
      `It has ${rows.toLocaleString("en-US")} rows (more than ${LIMITS.warnRows.toLocaleString("en-US")}).`,
    );
  }
  return { tooBig: reasons.length > 0, reasons };
}
