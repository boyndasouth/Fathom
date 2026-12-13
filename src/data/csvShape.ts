// A quick shape check on the raw CSV bytes before DuckDB reads them (M8a).
//
// Why: DuckDB-WASM's CSV sniffer does not reject a malformed file. Given a ragged row or a quote
// that is never closed it quietly picks another reading (a different delimiter, no header, or only
// some of the rows) and reports success, so the user would see a wrong table with no warning. This
// check finds the first line whose number of values differs from the header's, or a quote that is
// never closed, so the app can say which line to fix.
//
// It scans bytes, not text: the delimiter, quote and line-break characters are all ASCII, and UTF-8
// never uses bytes below 128 inside a multi-byte character, so no decoding is needed. One pass.

/**
 * Text that means "missing" (M8b). This is pandas' default list (`pandas._libs.parsers.STR_NA_VALUES`,
 * pandas 3.0.2 as pinned by Pyodide 314.0.8), so DuckDB's profile and Python's training see the
 * same missing values. python/tests/test_na_strings.py fails if pandas' list changes.
 */
export const NA_STRINGS: readonly string[] = [
  "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
  "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
];

export type CsvShapeProblem =
  | { kind: "columns"; line: number; expected: number; found: number; headerLine: number }
  | { kind: "quote"; line: number };

const COMMA = 44;
const QUOTE = 34;
const LF = 10;
const CR = 13;
/** Candidate delimiters, in tie-break order: comma, semicolon, tab, pipe. */
const DELIMITERS = [COMMA, 59, 9, 124];

function bomLength(b: Uint8Array): number {
  return b.length >= 3 && b[0] === 0xef && b[1] === 0xbb && b[2] === 0xbf ? 3 : 0;
}

/** The delimiter the header line uses most (outside quotes); a comma when it has none. */
export function headerDelimiter(bytes: Uint8Array): number {
  const counts = new Map<number, number>(DELIMITERS.map((d) => [d, 0]));
  let inQuote = false;
  let seen = false;
  for (let i = bomLength(bytes); i < bytes.length; i++) {
    const c = bytes[i];
    if (c === QUOTE) {
      inQuote = !inQuote;
      seen = true;
    } else if (!inQuote && (c === LF || c === CR)) {
      if (seen) break; // the first non-blank line is done
    } else if (!inQuote && counts.has(c)) {
      counts.set(c, counts.get(c)! + 1);
      seen = true;
    } else if (c !== 32) seen = true;
  }
  let best = COMMA;
  for (const d of DELIMITERS) if (counts.get(d)! > counts.get(best)!) best = d;
  return best;
}

/**
 * The first shape problem in the file, or null when every non-blank line has as many values as the
 * header. Quotes follow the usual CSV rule: a quote at the start of a value opens a quoted value
 * (which may contain delimiters and line breaks), and `""` inside it is a literal quote.
 */
export function checkCsvShape(bytes: Uint8Array, delimiter = headerDelimiter(bytes)): CsvShapeProblem | null {
  let line = 1;
  let recordLine = 1;
  let quoteLine = 0;
  let inQuote = false;
  let fieldStart = true;
  let fields = 1;
  let content = false;
  let expected = 0;
  let headerLine = 0;

  const endRecord = (): CsvShapeProblem | null => {
    if (content) {
      if (expected === 0) {
        expected = fields;
        headerLine = recordLine;
      } else if (fields !== expected) {
        return { kind: "columns", line: recordLine, expected, found: fields, headerLine };
      }
    }
    fields = 1;
    content = false;
    fieldStart = true;
    return null;
  };

  for (let i = bomLength(bytes); i < bytes.length; i++) {
    const c = bytes[i];
    if (inQuote) {
      if (c === QUOTE) {
        if (bytes[i + 1] === QUOTE) i++;
        else inQuote = false;
      } else if (c === LF || (c === CR && bytes[i + 1] !== LF)) line++;
      continue;
    }
    if (c === QUOTE && fieldStart) {
      inQuote = true;
      quoteLine = line;
      fieldStart = false;
      content = true;
    } else if (c === delimiter) {
      fields++;
      fieldStart = true;
      content = true;
    } else if (c === LF || c === CR) {
      if (c === CR && bytes[i + 1] === LF) i++;
      const problem = endRecord();
      if (problem) return problem;
      line++;
      recordLine = line;
    } else {
      fieldStart = false;
      if (c !== 32 && c !== 9) content = true;
    }
  }
  if (inQuote) return { kind: "quote", line: quoteLine };
  return endRecord();
}
