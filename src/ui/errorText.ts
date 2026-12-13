// Error states (M8a): one plain message and one next step for each thing that can go wrong.
// Pure functions (tested in tests/polish.test.ts); the components only show what these return.
import type { CsvShapeProblem } from "../data/csvShape";

export interface ErrorText {
  /** What happened, in plain words. */
  message: string;
  /** The one thing to do next. */
  next: string;
}

/** One line for places that show a single string. */
export function joinText(e: ErrorText): string {
  return `${e.message} ${e.next}`;
}

/** Can this browser run Fathom at all? null when it can. */
export function capabilityProblem(has: { wasm: boolean; worker: boolean }): ErrorText | null {
  if (has.wasm && has.worker) return null;
  const missing = [!has.wasm && "WebAssembly", !has.worker && "Web Workers"].filter(Boolean).join(" and ");
  return {
    message: `This browser can't run Fathom: it doesn't support ${missing}, which Fathom needs to run Python on your computer.`,
    next: "Open this page in a current version of Chrome, Edge, Firefox or Safari.",
  };
}

export const NO_WEBGL: ErrorText = {
  message: "Your browser can't draw 3D here (WebGL isn't available), so the data is shown as a flat 2D picture. Decision boundaries need 3D and are off.",
  next: "Everything else works. For 3D, turn on hardware acceleration in your browser's settings or try another browser.",
};

const OUT_OF_MEMORY = /out of memory|memory access out of bounds|cannot (?:allocate|enlarge memory)|array buffer allocation failed|maximum call stack|RangeError: (?:Invalid typed array length|WebAssembly\.Memory)/i;

/** Did this error come from running out of memory? */
export function isOutOfMemory(raw: string): boolean {
  return OUT_OF_MEMORY.test(raw);
}

/**
 * Python failed to load, or the worker crashed later. `online` and `cached` tell an offline first
 * visit apart from a real failure.
 */
export function pythonError(raw: string, ctx: { online: boolean; cached: boolean; loading: boolean }): ErrorText {
  if (isOutOfMemory(raw)) {
    return {
      message: "Python ran out of memory in this tab. Big files or many models at once can do this.",
      next: "Reload the page, then use a sample of the rows (the button under the file name) or fewer models.",
    };
  }
  if (ctx.loading && !ctx.cached && (!ctx.online || /failed to fetch|networkerror|load failed|dynamically imported module/i.test(raw))) {
    return OFFLINE_NOT_CACHED;
  }
  if (ctx.loading) {
    return { message: `Python couldn't start (${short(raw)}).`, next: "Reload the page. If it keeps happening, try another browser." };
  }
  return { message: `The Python engine stopped working (${short(raw)}).`, next: "Reload the page; your file needs to be loaded again." };
}

export const OFFLINE_NOT_CACHED: ErrorText = {
  message: "You're offline, and Fathom isn't stored on this device yet.",
  next: "Connect to the internet once and keep this tab open until \"Python ready\" shows; after that Fathom works offline.",
};

export function duckdbError(raw: string): ErrorText {
  return {
    message: `The table engine (DuckDB) couldn't start (${short(raw)}), so files can't be read.`,
    next: "Reload the page. If you are offline on a first visit, connect once first.",
  };
}

/** The line number in a CSV reader error, when the message has one. */
export function csvErrorLine(raw: string): number | null {
  const m = /\bline(?:\s*(?:number|no\.?))?\s*[:=]?\s*(\d+)/i.exec(raw);
  return m ? Number(m[1]) : null;
}

/** A dropped file couldn't be read as a table. */
export function csvError(raw: string): ErrorText {
  const line = csvErrorLine(raw);
  return {
    message: `Fathom couldn't read this file as a table${line !== null ? ` (the problem is around line ${line})` : ""}.`,
    next: "Check that it is a CSV with one header row and the same number of commas on every line, then drop it again.",
  };
}

/** The shape check found the exact line (src/data/csvShape.ts). */
export function csvShapeError(p: CsvShapeProblem): ErrorText {
  const message =
    p.kind === "quote"
      ? `Fathom couldn't read this file as a table: a quote mark (") that opens a value on line ${p.line} is never closed.`
      : `Fathom couldn't read this file as a table: line ${p.line} has ${p.found} values, but the header (line ${p.headerLine}) has ${p.expected}.`;
  return {
    message,
    next: "Fix that line in a text editor or spreadsheet (often a stray comma or a missing quote mark), save it as CSV, then drop it again.",
  };
}

/** The browser refused to store more (the offline caches). */
export function isQuotaError(err: unknown): boolean {
  const name = (err as { name?: string } | null)?.name ?? "";
  return name === "QuotaExceededError" || /quota/i.test(err instanceof Error ? err.message : String(err));
}

export const STORAGE_FULL: ErrorText = {
  message: "This device has no room left for Fathom's offline copy (about 90 MB), so it may need internet next time.",
  next: "Free up disk space or clear other sites' data, then press \"Prepare for offline\".",
};

function short(raw: string): string {
  const first = raw.trim().split("\n").find((l) => l.trim()) ?? "unknown error";
  return first.length > 160 ? `${first.slice(0, 157)}…` : first;
}
