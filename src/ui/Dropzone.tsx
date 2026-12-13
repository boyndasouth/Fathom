import { useRef, useState, type DragEvent } from "react";
import { ingestFile, ingestSample } from "../data/ingest";
import { SAMPLES, sampleFileName } from "../data/samples";
import { useStore } from "../state/store";

export default function Dropzone() {
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const busy = useStore((s) => s.busy);
  const fileName = useStore((s) => s.file?.name ?? null);
  const activeSample = SAMPLES.find((s) => sampleFileName(s) === fileName) ?? null;

  const take = (files: FileList | null) => {
    const f = files?.[0];
    if (f) void ingestFile(f);
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    take(e.dataTransfer.files);
  };

  return (
    <div
      className={`dropzone${over ? " dropzone-over" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={onDrop}
    >
      <p>
        <strong>Drop a CSV file here</strong>, or a ZIP with one CSV inside.
      </p>
      <button type="button" onClick={() => input.current?.click()} disabled={busy !== null}>
        Choose a file…
      </button>
      <input
        ref={input}
        type="file"
        accept=".csv,.zip,text/csv,application/zip"
        hidden
        onChange={(e) => {
          take(e.target.files);
          e.target.value = ""; // allow picking the same file again
        }}
      />
      <p className="hint">Your file stays on this computer. Nothing is uploaded.</p>
      <div className="sample-data">
        <span>No file to hand? Try sample data:</span>{" "}
        {SAMPLES.map((s) => (
          <button key={s.id} type="button" className="sample-btn" disabled={busy !== null} onClick={() => void ingestSample(s)}>
            {s.title}
          </button>
        ))}
      </div>
      {activeSample && (
        <p className="hint sample-credit">
          {activeSample.credit}{" "}
          <a href="/samples/LICENSES.md" target="_blank" rel="noreferrer">
            Sources and licenses
          </a>
        </p>
      )}
    </div>
  );
}
