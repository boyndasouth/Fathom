// Drop → (unzip) → DuckDB → profile → store. Everything stays in this browser tab.
import { useStore } from "../state/store";
import {
  createSample,
  exportCsv,
  FULL_TABLE,
  loadCsvBytes,
  profileTable,
  SAMPLE_TABLE,
  tableFingerprint,
} from "./duckdb";
import { extractCsvFromZip, FileError, fileKind } from "./zip";

let loadToken = 0;
/** The CSV exactly as dropped (after unzipping), kept for Python when no sample is active. */
let originalCsv: Uint8Array | null = null;

function friendly(err: unknown): string {
  if (err instanceof FileError) return err.message;
  const msg = err instanceof Error ? err.message : String(err);
  if (/sniff|csv|parser|conversion/i.test(msg)) {
    return `Fathom couldn't read this file as a table. Check that it is a CSV with a header row. (Details: ${msg})`;
  }
  return `Something went wrong while reading the file: ${msg}`;
}

export async function ingestFile(file: File): Promise<void> {
  const token = ++loadToken;
  const store = useStore.getState();
  const t0 = performance.now();
  try {
    const kind = fileKind(file.name);
    store.setError(null);
    store.setBusy("Reading the file…");
    let bytes: Uint8Array = new Uint8Array(await file.arrayBuffer());
    let name = file.name;
    if (kind === "zip") {
      store.setBusy("Unzipping…");
      const csv = await extractCsvFromZip(bytes);
      bytes = csv.data;
      name = `${file.name} → ${csv.name}`;
    }
    const size = bytes.byteLength;
    store.setBusy("Loading into the table engine…");
    const keep = bytes.slice(); // DuckDB takes ownership of `bytes`
    const rows = await loadCsvBytes(bytes); // bytes are transferred to the DuckDB worker
    if (token !== loadToken) return;
    store.setBusy("Profiling columns…");
    const profile = await profileTable(FULL_TABLE);
    if (token !== loadToken) return;
    originalCsv = keep;
    useStore.getState().setLoaded({ name, bytes: size, rows, loadMs: performance.now() - t0 }, profile);
  } catch (err) {
    if (token === loadToken) {
      originalCsv = null;
      useStore.getState().clearFile(friendly(err));
    }
  }
}

/**
 * The CSV text to hand to Python: the seeded sample (exported from DuckDB) when the sample
 * is on, otherwise the original file. Either way it only moves between this tab's workers.
 */
export async function csvTextForPython(): Promise<string> {
  if (useStore.getState().sampled) return exportCsv(SAMPLE_TABLE);
  if (!originalCsv) throw new Error("No file is loaded.");
  return new TextDecoder().decode(originalCsv);
}

/** Switch the seeded sample on or off and re-profile. */
export async function setSampleMode(on: boolean): Promise<void> {
  const token = ++loadToken;
  const store = useStore.getState();
  try {
    store.setBusy(on ? "Taking a sample…" : "Switching back to all rows…");
    if (on) await createSample(store.seed);
    const profile = await profileTable(on ? SAMPLE_TABLE : FULL_TABLE);
    const sampleId = on ? await tableFingerprint(SAMPLE_TABLE) : null;
    if (token === loadToken) useStore.getState().setProfile(profile, sampleId);
  } catch (err) {
    if (token === loadToken) useStore.getState().setError(friendly(err));
  }
}
