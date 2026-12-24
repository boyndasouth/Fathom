// M13a: the answer before the table. The words come from summary.ts.
import type { AnySearchPayload } from "../worker/protocol";
import { resultSummary } from "./summary";

export default function ResultSummary({ payload, target }: { payload: AnySearchPayload; target: string }) {
  const s = resultSummary(payload, target);
  return s ? <p className={`notice result-summary ${s.tone === "good" ? "notice-ok" : "notice-warn"}`}>{s.text}</p> : null;
}
