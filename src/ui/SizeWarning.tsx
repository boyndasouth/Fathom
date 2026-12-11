import { setSampleMode } from "../data/ingest";
import { checkSize, LIMITS } from "../data/limits";
import { useStore } from "../state/store";

export default function SizeWarning() {
  const file = useStore((s) => s.file);
  const sampled = useStore((s) => s.sampled);
  const sampleId = useStore((s) => s.sampleId);
  const seed = useStore((s) => s.seed);
  const busy = useStore((s) => s.busy);
  if (!file) return null;
  const check = checkSize(file.bytes, file.rows);
  if (!check.tooBig && !sampled) return null;
  const canSample = file.rows > LIMITS.sampleRows;
  const n = LIMITS.sampleRows.toLocaleString("en-US");

  if (sampled) {
    return (
      <div className="notice">
        <p>
          Using a random sample of {n} rows out of {file.rows.toLocaleString("en-US")} (seed {seed}). The same file
          and seed always give the same rows.
          {sampleId && <span className="hint"> Sample check code: {sampleId}</span>}
        </p>
        <button type="button" disabled={busy !== null} onClick={() => void setSampleMode(false)}>
          Use all rows
        </button>
      </div>
    );
  }

  return (
    <div className="notice notice-warn">
      <p>
        <strong>This file is large.</strong> {check.reasons.join(" ")} Training in the browser gets slow and may run
        out of memory.
      </p>
      {canSample && (
        <button type="button" disabled={busy !== null} onClick={() => void setSampleMode(true)}>
          Use a {n}-row sample
        </button>
      )}
    </div>
  );
}
