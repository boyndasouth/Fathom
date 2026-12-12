// Short, stable code for a result, so a user can see that two runs gave identical output.
import type { PreflightPayload } from "../worker/protocol";

/** 32-bit FNV-1a of a string, as 8 hex digits. Not for security; only for "are these the same?". */
export function fnv1a(text: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, "0");
}

/** Code for the findings and column plan. Timing (`ms`) is left out because it always varies. */
export function preflightCheckCode(p: PreflightPayload): string {
  return fnv1a(JSON.stringify({ findings: p.findings, columns: p.columns, rows: p.rows }));
}
