// M13a: seeds, check codes and timings, one click away instead of always on screen. Closed by default.
// Warnings and sampling notes never go in here.
import type { ReactNode } from "react";

export default function RunDetails({ children }: { children: ReactNode }) {
  return (
    <details className="run-details">
      <summary>Run details</summary>
      <p className="timing">{children}</p>
    </details>
  );
}
