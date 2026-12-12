// DuckDB-WASM in its own Web Worker, single-threaded, no cross-origin isolation needed.
//
// The .wasm files are 35-41 MB each, over Cloudflare Pages' 25 MiB per-file limit, so
// they are NOT bundled into dist. The worker script and .wasm come from the jsDelivr
// bundle for the exact installed package version (same approach M0 uses for Pyodide).
// Only the engine code is downloaded; the user's CSV is handed to the worker in memory.
import * as duckdb from "@duckdb/duckdb-wasm";
import { LIMITS } from "./limits";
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

let dbPromise: Promise<duckdb.AsyncDuckDB> | null = null;
let connPromise: Promise<duckdb.AsyncDuckDBConnection> | null = null;

async function start(): Promise<duckdb.AsyncDuckDB> {
  const bundle = await duckdb.selectBundle(duckdb.getJsDelivrBundles());
  if (!bundle.mainWorker) throw new Error("No DuckDB worker found for this browser.");
  // A cross-origin script cannot be a Worker directly; wrap it in a same-origin blob.
  const workerUrl = URL.createObjectURL(
    new Blob([`importScripts(${JSON.stringify(bundle.mainWorker)});`], { type: "text/javascript" }),
  );
  const worker = new Worker(workerUrl);
  const db = new duckdb.AsyncDuckDB(new duckdb.ConsoleLogger(duckdb.LogLevel.WARNING), worker);
  try {
    await db.instantiate(bundle.mainModule, bundle.pthreadWorker);
  } finally {
    URL.revokeObjectURL(workerUrl);
  }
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

/** Load CSV bytes (already in memory) into the `data` table. Returns the row count. */
export async function loadCsvBytes(bytes: Uint8Array): Promise<number> {
  const db = await getDb();
  await query(`DROP TABLE IF EXISTS ${SAMPLE_TABLE}`);
  await query(`DROP TABLE IF EXISTS ${FULL_TABLE}`);
  await db.dropFile(FILE_NAME).catch(() => null);
  await db.registerFileBuffer(FILE_NAME, bytes);
  await query(`CREATE TABLE ${FULL_TABLE} AS SELECT * FROM read_csv('${FILE_NAME}')`);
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
 * Export a table as CSV text, for the Python worker. Rows are ordered by a hash of each row so
 * the same table always gives the same text (the holdout split depends on row order).
 * The file lives only in DuckDB's in-memory filesystem; nothing leaves the browser.
 */
export async function exportCsv(table: string): Promise<string> {
  const db = await getDb();
  const out = "fathom-export.csv";
  await db.dropFile(out).catch(() => null);
  await query(
    `COPY (SELECT t.* FROM ${quoteIdent(table)} t ORDER BY hash(t)) TO '${out}' (FORMAT csv, HEADER true, DELIMITER ',')`,
  );
  try {
    return new TextDecoder().decode(await db.copyFileToBuffer(out));
  } finally {
    await db.dropFile(out).catch(() => null);
  }
}
