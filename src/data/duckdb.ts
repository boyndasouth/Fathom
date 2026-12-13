// DuckDB-WASM in its own Web Worker, single-threaded, no cross-origin isolation needed.
//
// M7b: served from our own site, so the service worker can cache it for offline use. Its .wasm files
// (36-41 MB) are over Cloudflare's 25 MiB per-file limit, so scripts/copy-duckdb.mjs copies them from
// node_modules (the exact installed version) into public/duckdb/<version>/ as parts of at most 20 MiB;
// here the parts are downloaded, joined in memory and handed to DuckDB as one blob: URL.
// Only the engine is downloaded; the user's CSV is handed to the worker in memory.
import * as duckdb from "@duckdb/duckdb-wasm";
import type { DuckDbFiles } from "../offline/cacheNames";
import { LIMITS } from "./limits";
import { NA_STRINGS } from "./csvShape";
import {
  buildSamplesSql,
  buildStatsSql,
  quoteIdent,
  toColumnProfiles,
  type DatasetProfile,
  type SchemaColumn,
} from "./profile";

const FILE_NAME = "upload.csv";
export const FULL_TABLE = "data";
export const SAMPLE_TABLE = "sample";

/** The installed @duckdb/duckdb-wasm version (Vite reads it from package.json at build time). */
export const DUCKDB_VERSION = __DUCKDB_VERSION__;
export const DUCKDB_BASE = `/duckdb/${DUCKDB_VERSION}/`;
export const DUCKDB_FILES_JSON = `${DUCKDB_BASE}fathom-files.json`;

let dbPromise: Promise<duckdb.AsyncDuckDB> | null = null;
let connPromise: Promise<duckdb.AsyncDuckDBConnection> | null = null;
let picked: "eh" | "mvp" | null = null;

/** The DuckDB build this browser uses ("eh" on current browsers), once DuckDB has started. */
export function pickedDuckDbBundle(): "eh" | "mvp" | null {
  return picked;
}

async function fetchOk(url: string): Promise<Response> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Couldn't load ${url} (HTTP ${res.status}).`);
  return res;
}

/**
 * Download a bundle's parts and join them into one .wasm blob (checked against its recorded size).
 * Each part is read as bytes, not with `response.blob()`: Chrome and Edge keep a large response blob
 * in their own disk-backed blob store, which refuses it when the disk is nearly full, and the fetch
 * then fails with a bare "Failed to fetch" (seen with ~3.6 GB free on a 238 GB drive; the server
 * sent the files in full). Reading bytes keeps the parts in memory, which works in that state.
 */
async function joinedWasm(files: DuckDbFiles, which: "eh" | "mvp"): Promise<Blob> {
  const b = files.bundles[which];
  const parts = await Promise.all(b.parts.map(async (p) => (await fetchOk(`${DUCKDB_BASE}${p}`)).arrayBuffer()));
  const blob = new Blob(parts, { type: "application/wasm" });
  if (blob.size !== b.bytes) throw new Error(`DuckDB's engine file is incomplete (${blob.size} of ${b.bytes} bytes).`);
  return blob;
}

async function start(): Promise<duckdb.AsyncDuckDB> {
  const files = (await (await fetchOk(DUCKDB_FILES_JSON)).json()) as DuckDbFiles;
  // selectBundle only picks; the URLs are markers for which bundle it picked.
  const choice = await duckdb.selectBundle({
    eh: { mainModule: "eh", mainWorker: `${DUCKDB_BASE}${files.bundles.eh.worker}` },
    mvp: { mainModule: "mvp", mainWorker: `${DUCKDB_BASE}${files.bundles.mvp.worker}` },
  });
  const which = choice.mainModule === "eh" ? "eh" : "mvp";
  const wasmUrl = URL.createObjectURL(await joinedWasm(files, which));
  const worker = new Worker(choice.mainWorker!);
  const db = new duckdb.AsyncDuckDB(new duckdb.ConsoleLogger(duckdb.LogLevel.WARNING), worker);
  try {
    await db.instantiate(wasmUrl, null);
  } finally {
    URL.revokeObjectURL(wasmUrl);
  }
  picked = which;
  return db;
}

/** Start DuckDB once (idempotent). Call early so it is warm by the time a file is dropped. */
export function getDb(): Promise<duckdb.AsyncDuckDB> {
  if (!dbPromise) {
    dbPromise = start().catch((err: unknown) => {
      dbPromise = null;
      throw err;
    });
  }
  return dbPromise;
}

async function getConn(): Promise<duckdb.AsyncDuckDBConnection> {
  if (!connPromise) {
    connPromise = getDb().then((db) => db.connect());
    connPromise.catch(() => (connPromise = null));
  }
  return connPromise;
}

/** Run SQL and return plain objects. */
export async function query(sql: string): Promise<Record<string, unknown>[]> {
  const conn = await getConn();
  const table = await conn.query(sql);
  return table.toArray().map((row) => (row as { toJSON(): Record<string, unknown> }).toJSON());
}

const NULLSTR_SQL = `[${NA_STRINGS.map((v) => `'${v.replace(/'/g, "''")}'`).join(", ")}]`;

/** Load CSV bytes (already in memory) into the `data` table. Returns the row count. */
export async function loadCsvBytes(bytes: Uint8Array): Promise<number> {
  const db = await getDb();
  await query(`DROP TABLE IF EXISTS ${SAMPLE_TABLE}`);
  await query(`DROP TABLE IF EXISTS ${FULL_TABLE}`);
  await db.dropFile(FILE_NAME).catch(() => null);
  await db.registerFileBuffer(FILE_NAME, bytes);
  // nullstr: the same "missing" words pandas uses, so the profile matches what Python trains on.
  await query(`CREATE TABLE ${FULL_TABLE} AS SELECT * FROM read_csv('${FILE_NAME}', nullstr=${NULLSTR_SQL})`);
  // The table holds the data now; free the registered copy of the file.
  await db.dropFile(FILE_NAME).catch(() => null);
  const [row] = await query(`SELECT count(*)::DOUBLE AS n FROM ${FULL_TABLE}`);
  return Number(row.n);
}

/** Seeded reservoir sample: the same file and seed always give the same rows. */
export async function createSample(seed: number, rows = LIMITS.sampleRows): Promise<void> {
  const s = Math.trunc(seed);
  const n = Math.trunc(rows);
  await query(
    `CREATE OR REPLACE TABLE ${SAMPLE_TABLE} AS ` +
      `SELECT * FROM ${FULL_TABLE} USING SAMPLE reservoir(${n} ROWS) REPEATABLE (${s})`,
  );
}

/** Profile a table: DESCRIBE, one aggregate pass, and a peek at leading rows for examples. */
export async function profileTable(table: string): Promise<DatasetProfile> {
  const t0 = performance.now();
  const schema: SchemaColumn[] = (await query(`DESCRIBE ${quoteIdent(table)}`)).map((r) => ({
    name: String(r.column_name),
    duckType: String(r.column_type),
  }));
  const [stats] = await query(buildStatsSql(table, schema));
  const samples = await query(buildSamplesSql(table, schema));
  const { rows, columns } = toColumnProfiles(schema, stats, samples);
  return { rows, columns, sampled: table === SAMPLE_TABLE, ms: performance.now() - t0 };
}

/** Order-independent fingerprint of a table, to check that a sample is reproducible. */
export async function tableFingerprint(table: string): Promise<string> {
  const [row] = await query(`SELECT hash(list(h ORDER BY h))::VARCHAR AS fp FROM (SELECT hash(t) AS h FROM ${quoteIdent(table)} t)`);
  return String(row.fp);
}

/**
 * Export a table as comma-separated CSV text, for the Python worker. `order: "hash"` (the seeded
 * sample) sorts rows by a hash of each row so the same table always gives the same text (the
 * holdout split depends on row order). `order: "file"` keeps the file's row order, so "row N" in
 * the app still means row N of the user's file (used when the file isn't comma-separated).
 * Missing values are written as empty fields. The file lives only in DuckDB's in-memory
 * filesystem; nothing leaves the browser.
 */
export async function exportCsv(table: string, order: "hash" | "file" = "hash"): Promise<string> {
  const db = await getDb();
  const out = "fathom-export.csv";
  await db.dropFile(out).catch(() => null);
  await query(
    `COPY (SELECT t.* FROM ${quoteIdent(table)} t${order === "hash" ? " ORDER BY hash(t)" : ""}) TO '${out}' (FORMAT csv, HEADER true, DELIMITER ',')`,
  );
  try {
    return new TextDecoder().decode(await db.copyFileToBuffer(out));
  } finally {
    await db.dropFile(out).catch(() => null);
  }
}
