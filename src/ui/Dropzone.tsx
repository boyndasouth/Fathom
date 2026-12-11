import { useRef, useState, type DragEvent } from "react";
import { ingestFile } from "../data/ingest";
import { useStore } from "../state/store";

export default function Dropzone() {
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const busy = useStore((s) => s.busy);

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
    </div>
  );
}
