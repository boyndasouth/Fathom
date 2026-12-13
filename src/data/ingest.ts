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
import { sampleFileName, type SampleDataset } from "./samples";
import { extractCsvFromZip, FileError, fileKind } from "./zip";
import { csvError, csvShapeError, joinText } from "../ui/errorText";
import { checkCsvShape, headerDelimiter } from "./csvShape";
import { devFail } from "./devFlags";

let loadToken = 0;
/** The CSV exactly as dropped (after unzipping), kept for Python when no sample is active. */
let originalCsv: Uint8Array | null = null;
/** True when the original file is comma-separated, so pandas can read it as it is. */
let originalIsComma = true;

function friendly(err: unknown): string {
  if (err instanceof FileError) return err.message;
  const msg = err instanceof Error ? err.message : String(err);
  if (/sniff|csv|parser|conversion|line/i.test(msg)) return joinText(csvError(msg));
  return `Something went wrong while reading the file (${msg}). Try dropping it again.`;
}

/** `displayName` replaces the file's name in the app (sample datasets: "penguins.csv (sample data)"). */
export async function ingestFile(file: File, displayName?: string): Promise<void> {
  const token = ++loadToken;
  const store = useStore.getState();
  const t0 = performance.now();
  try {
    const kind = fileKind(file.name);
    store.setError(null);
    store.setBusy("Reading the file…");
    let bytes: Uint8Array = new Uint8Array(await file.arrayBuffer());
    let name = displayName ?? file.name;
    if (kind === "zip") {
      store.setBusy("Unzipping…");
      const csv = await extractCsvFromZip(bytes);
      bytes = csv.data;
      name = `${file.name} → ${csv.name}`;
    }
    const size = bytes.byteLength;
    store.setBusy("Checking the file…");
    // DuckDB's sniffer accepts malformed files by guessing another layout, so check first.
    const shape = checkCsvShape(bytes);
    if (shape) throw new FileError(joinText(csvShapeError(shape)));
    store.setBusy("Loading into the table engine…");
    const keep = bytes.slice(); // DuckDB takes ownership of `bytes`
    if (devFail() === "csv") throw new Error("Invalid Input Error: CSV Error on Line: 7 (dev ?fail=csv)");
    const rows = await loadCsvBytes(bytes); // bytes are transferred to the DuckDB worker
    if (token !== loadToken) return;
    store.setBusy("Profiling columns…");
    const profile = await profileTable(FULL_TABLE);
    if (token !== loadToken) return;
    originalCsv = keep;
    originalIsComma = headerDelimiter(keep) === ",".charCodeAt(0);
    useStore.getState().setLoaded({ name, bytes: size, rows, loadMs: performance.now() - t0 }, profile);
  } catch (err) {
    if (token === loadToken) {
      originalCsv = null;
      useStore.getState().clearFile(friendly(err));
    }
  }
}

/**
 * Load one of the bundled sample datasets (M8a) through the same path as a dropped file, shown as
 * sample data, then pick its suggested target. Works offline: the service worker precaches samples.
 */
export async function ingestSample(sample: SampleDataset): Promise<void> {
  const store = useStore.getState();
  store.setError(null);
  store.setBusy(`Loading the sample data (${sample.title})…`);
  let bytes: ArrayBuffer;
  try {
    const res = await fetch(sample.file);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    bytes = await res.arrayBuffer();
  } catch (err) {
    store.clearFile(`Couldn't load the sample data (${err instanceof Error ? err.message : String(err)}). Reload the page and try again.`);
    return;
  }
  const name = sampleFileName(sample);
  await ingestFile(new File([bytes], sample.file.split("/").pop()!, { type: "text/csv" }), name);
  const now = useStore.getState();
  if (now.file?.name === name && now.profile?.columns.some((c) => c.name === sample.target)) now.setTarget(sample.target);
}

/**
 * The CSV text to hand to Python. Either way it only moves between this tab's workers.
 * - The seeded sample is on: DuckDB's export of the sample.
 * - The file isn't comma-separated (semicolons, tabs, pipes): DuckDB's comma export of the whole
 *   table in the file's row order, because pandas reads commas only (M8b).
 * - Otherwise the original file as it is, so existing results stay the same.
 */
export async function csvTextForPython(): Promise<string> {
  if (useStore.getState().sampled) return exportCsv(SAMPLE_TABLE);
  if (!originalCsv) throw new Error("No file is loaded.");
  if (!originalIsComma) return exportCsv(FULL_TABLE, "file");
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
