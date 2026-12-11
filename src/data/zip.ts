// In-browser unzip with fflate (pure JS). A ZIP must hold exactly one CSV.
import { unzip, unzipSync } from "fflate";

export class FileError extends Error {}

function baseName(path: string): string {
  return path.split("/").pop() ?? path;
}

/** Entries we ignore: folders, macOS resource forks, and hidden files. */
export function isIgnoredEntry(path: string): boolean {
  if (path.endsWith("/")) return true;
  if (path.startsWith("__MACOSX/") || path.includes("/__MACOSX/")) return true;
  return path.split("/").some((part) => part.startsWith("."));
}

/** Pick the single CSV from a list of entry names, or throw a plain-language error. */
export function pickCsvEntry(names: string[]): string {
  const csvs = names.filter((n) => !isIgnoredEntry(n) && n.toLowerCase().endsWith(".csv"));
  if (csvs.length === 0) {
    throw new FileError("This ZIP has no CSV file inside. Fathom needs a ZIP with exactly one CSV.");
  }
  if (csvs.length > 1) {
    const shown = csvs.slice(0, 5).map(baseName).join(", ");
    throw new FileError(
      `This ZIP has ${csvs.length} CSV files (${shown}${csvs.length > 5 ? ", …" : ""}). ` +
        "Fathom needs exactly one. Zip only the file you want to use and try again.",
    );
  }
  return csvs[0];
}

function listEntries(zip: Uint8Array): string[] {
  const names: string[] = [];
  try {
    // Reading names only: the filter returns false, so nothing is decompressed.
    unzipSync(zip, { filter: (f) => (names.push(f.name), false) });
  } catch {
    throw new FileError("This file could not be opened as a ZIP. It may be damaged.");
  }
  return names;
}

/** Extract the one CSV from a ZIP. Decompression runs off the main thread (fflate's async API). */
export async function extractCsvFromZip(zip: Uint8Array): Promise<{ name: string; data: Uint8Array }> {
  const entry = pickCsvEntry(listEntries(zip));
  const files = await new Promise<Record<string, Uint8Array>>((resolve, reject) => {
    unzip(zip, { filter: (f) => f.name === entry }, (err, out) => (err ? reject(err) : resolve(out)));
  }).catch((err: unknown) => {
    throw new FileError(
      `Could not unzip "${baseName(entry)}": ${err instanceof Error ? err.message : String(err)}`,
    );
  });
  const data = files[entry];
  if (!data) throw new FileError(`Could not unzip "${baseName(entry)}".`);
  return { name: baseName(entry), data };
}

/** Accept .csv and .zip by file name. Returns the kind, or throws a plain-language error. */
export function fileKind(name: string): "csv" | "zip" {
  const lower = name.toLowerCase();
  if (lower.endsWith(".csv")) return "csv";
  if (lower.endsWith(".zip")) return "zip";
  throw new FileError(`"${name}" is not a CSV or ZIP file. Fathom reads CSV files, or a ZIP with one CSV inside.`);
}
