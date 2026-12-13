// M8a: sample datasets, the guided tour's logic, error texts and the loading screen's progress.
import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { checkCsvShape, headerDelimiter, NA_STRINGS } from "../src/data/csvShape";
import { SAMPLES, sampleFileName } from "../src/data/samples";
import {
  capabilityProblem,
  csvError,
  csvErrorLine,
  csvShapeError,
  duckdbError,
  isOutOfMemory,
  isQuotaError,
  joinText,
  NO_WEBGL,
  OFFLINE_NOT_CACHED,
  pythonError,
  STORAGE_FULL,
} from "../src/ui/errorText";
import { EXPLAINERS } from "../src/ui/explainers";
import { downloadNote, LOAD_STEPS, stepStates } from "../src/ui/loadingProgress";
import { blockedText, easeInOutCubic, lerpVec, moveMs, TOUR_STEPS, type TourProgress } from "../src/ui/tourSteps";

const csvLines = (path: string) => readFileSync(`public${path}`, "utf8").trimEnd().split("\n");

describe("sample datasets", () => {
  it("each file exists, its header has the target, and the row count matches", () => {
    expect(SAMPLES.map((s) => s.id)).toEqual(["penguins", "breast-cancer"]);
    for (const s of SAMPLES) {
      expect(existsSync(`public${s.file}`)).toBe(true);
      const lines = csvLines(s.file);
      const header = lines[0].split(",");
      expect(header).toContain(s.target);
      expect(lines.length - 1).toBe(s.rows);
      // Every row has as many fields as the header.
      expect(lines.every((l) => l.split(",").length === header.length)).toBe(true);
      expect(s.credit).toContain("Sample data");
      expect(s.credit).toContain(s.license.split(" ")[0]);
      expect(s.sourceUrl).toMatch(/^https:\/\//);
    }
  });

  it("Penguins: missing values are empty fields, never the text NA", () => {
    const lines = csvLines("/samples/penguins.csv");
    expect(lines[0]).toBe("species,island,bill_length_mm,bill_depth_mm,flipper_length_mm,body_mass_g,sex,year");
    expect(lines.slice(1).some((l) => l.split(",").includes("NA"))).toBe(false);
    expect(lines.slice(1).filter((l) => l.split(",").includes("")).length).toBe(11);
    expect(new Set(lines.slice(1).map((l) => l.split(",")[0]))).toEqual(new Set(["Adelie", "Chinstrap", "Gentoo"]));
  });

  it("Breast cancer: header added, id first, 357 benign and 212 malignant", () => {
    const lines = csvLines("/samples/breast-cancer-wisconsin.csv");
    const header = lines[0].split(",");
    expect(header.length).toBe(32);
    expect(header.slice(0, 3)).toEqual(["id", "diagnosis", "radius_mean"]);
    expect(header[12]).toBe("radius_se");
    expect(header[22]).toBe("radius_worst");
    expect(header[31]).toBe("fractal_dimension_worst");
    const dx = lines.slice(1).map((l) => l.split(",")[1]);
    expect(dx.filter((d) => d === "B").length).toBe(357);
    expect(dx.filter((d) => d === "M").length).toBe(212);
  });

  it("is shown as sample data, with licenses written down", () => {
    expect(sampleFileName(SAMPLES[0])).toBe("penguins.csv (sample data)");
    const lic = readFileSync("public/samples/LICENSES.md", "utf8");
    for (const s of ["CC0 1.0", "CC BY 4.0", "doi:10.24432/C5DW2B", "doi:10.5281/zenodo.3960218", "doi:10.1371/journal.pone.0090081", "Changes made"]) {
      expect(lic).toContain(s);
    }
  });
});

describe("guided tour", () => {
  const none: TourProgress = { data: false, checks: false, models: false, cloud: false };
  const all: TourProgress = { data: true, checks: true, models: true, cloud: true };

  it("walks load → checks → leaderboard → cloud → boundaries → error explorer → export", () => {
    expect(TOUR_STEPS.map((s) => s.id)).toEqual(["load", "checks", "leaderboard", "cloud", "boundaries", "errors", "export"]);
    expect(TOUR_STEPS.map((s) => s.title.split(".")[0])).toEqual(["1", "2", "3", "4", "5", "6", "7"]);
    expect(TOUR_STEPS.filter((s) => s.camera).map((s) => s.id)).toEqual(["cloud", "boundaries", "errors"]);
  });

  it("says what to do first, naming the earliest missing step", () => {
    const byId = Object.fromEntries(TOUR_STEPS.map((s) => [s.id, s]));
    expect(blockedText(byId.load, none)).toBeNull();
    expect(blockedText(byId.export, none)).toBe("Load a file or press a sample dataset first (at the top of the page).");
    expect(blockedText(byId.export, { ...none, data: true })).toBe("Run the pre-flight checks first: press Check my data.");
    expect(blockedText(byId.export, { ...none, data: true, checks: true })).toBe("Train the models first: press Train models.");
    expect(blockedText(byId.boundaries, { ...all, cloud: false })).toBe("Open the 3D view first: press Explore your data.");
    expect(blockedText(byId.cloud, { ...none, data: true, checks: true })).toBeNull();
    for (const s of TOUR_STEPS) expect(blockedText(s, all)).toBeNull();
  });

  it("eases the camera smoothly, and not at all with reduced motion", () => {
    expect(easeInOutCubic(0)).toBe(0);
    expect(easeInOutCubic(1)).toBe(1);
    expect(easeInOutCubic(0.5)).toBe(0.5);
    expect(easeInOutCubic(-1)).toBe(0);
    expect(easeInOutCubic(2)).toBe(1);
    expect(easeInOutCubic(0.25)).toBeLessThan(0.25); // slow start
    expect(lerpVec([0, 0, 0], [2, 4, -2], 0.5)).toEqual([1, 2, -1]);
    expect(lerpVec([1, 1, 1], [3, 3, 3], 1)).toEqual([3, 3, 3]);
    expect(moveMs(true)).toBe(0);
    expect(moveMs(false)).toBeGreaterThan(0);
  });

  it("has an explainer for every scene, 2-4 sentences, with the honest labels", () => {
    for (const paras of Object.values(EXPLAINERS)) expect(paras.length).toBeGreaterThanOrEqual(2);
    for (const paras of Object.values(EXPLAINERS)) expect(paras.length).toBeLessThanOrEqual(4);
    expect(EXPLAINERS.cloud.join(" ")).toContain("PCA view (used for boundaries)");
    expect(EXPLAINERS.cloud.join(" ")).toContain("UMAP view (display only)");
    expect(EXPLAINERS.boundaries.join(" ")).toContain("Approximate");
  });
});

describe("error texts", () => {
  it("says when the browser can't run Fathom at all", () => {
    expect(capabilityProblem({ wasm: true, worker: true })).toBeNull();
    expect(capabilityProblem({ wasm: false, worker: true })?.message).toContain("doesn't support WebAssembly,");
    expect(capabilityProblem({ wasm: false, worker: false })?.message).toContain("WebAssembly and Web Workers");
    expect(capabilityProblem({ wasm: true, worker: false })?.next).toContain("current version");
  });

  it("recognises out-of-memory and suggests sampling", () => {
    for (const raw of ["RangeError: WebAssembly.Memory(): could not allocate memory", "RuntimeError: memory access out of bounds", "MemoryError: out of memory", "Array buffer allocation failed"]) {
      expect(isOutOfMemory(raw)).toBe(true);
    }
    expect(isOutOfMemory("ValueError: bad input")).toBe(false);
    const e = pythonError("RuntimeError: memory access out of bounds", { online: true, cached: true, loading: false });
    expect(e.message).toContain("ran out of memory");
    expect(e.next).toContain("sample of the rows");
  });

  it("tells an offline first visit apart from a real failure", () => {
    expect(pythonError("TypeError: Failed to fetch dynamically imported module", { online: false, cached: false, loading: true })).toBe(OFFLINE_NOT_CACHED);
    expect(pythonError("TypeError: Failed to fetch", { online: true, cached: false, loading: true })).toBe(OFFLINE_NOT_CACHED);
    const cachedButBroken = pythonError("TypeError: Failed to fetch", { online: false, cached: true, loading: true });
    expect(cachedButBroken.message).toContain("Python couldn't start");
    expect(pythonError("Error: boom", { online: true, cached: true, loading: false }).next).toContain("loaded again");
  });

  it("finds the CSV line number when the reader gives one", () => {
    expect(csvErrorLine("Invalid Input Error: CSV Error on Line: 7")).toBe(7);
    expect(csvErrorLine("Error when sniffing file")).toBeNull();
    expect(csvErrorLine("Conversion Error at line 1203 in column x")).toBe(1203);
    expect(csvError("CSV Error on Line: 7").message).toBe("Fathom couldn't read this file as a table (the problem is around line 7).");
    expect(csvError("sniff failed").message).toBe("Fathom couldn't read this file as a table.");
  });

  it("covers DuckDB, storage, WebGL; every text has one next step", () => {
    expect(duckdbError("Error: x").message).toContain("table engine (DuckDB) couldn't start (Error: x)");
    expect(isQuotaError(new DOMException("full", "QuotaExceededError"))).toBe(true);
    expect(isQuotaError(new Error("Quota exceeded"))).toBe(true);
    expect(isQuotaError(new Error("nope"))).toBe(false);
    for (const t of [NO_WEBGL, OFFLINE_NOT_CACHED, STORAGE_FULL, duckdbError("e"), csvError("e")]) {
      expect(t.message.length).toBeGreaterThan(10);
      expect(t.next.length).toBeGreaterThan(10);
      expect(joinText(t)).toBe(`${t.message} ${t.next}`);
    }
    // Long technical errors are cut short.
    expect(duckdbError("x".repeat(400)).message.length).toBeLessThan(260);
  });
});

describe("loading screen", () => {
  it("maps the worker's progress onto the steps", () => {
    expect(LOAD_STEPS.map((s) => s.id)).toEqual(["python", "numpy", "pandas", "scipy", "scikit-learn", "setup"]);
    expect(stepStates(2)).toEqual(["current", "waiting", "waiting", "waiting", "waiting", "waiting"]);
    expect(stepStates(20)).toEqual(["done", "current", "waiting", "waiting", "waiting", "waiting"]);
    expect(stepStates(52.5)).toEqual(["done", "done", "done", "current", "waiting", "waiting"]);
    expect(stepStates(88)).toEqual(["done", "done", "done", "done", "done", "current"]);
    expect(stepStates(100)).toEqual(Array(6).fill("done"));
    expect(stepStates(-5)).toEqual(stepStates(0));
    expect(stepStates(NaN)).toEqual(stepStates(0));
  });

  it("matches the worker's own progress numbers", () => {
    // pyodide.worker.ts: package i of 4 starts at 20 + 65 * i / 4.
    expect(LOAD_STEPS.slice(1, 5).map((s) => s.from)).toEqual([0, 1, 2, 3].map((i) => 20 + (65 * i) / 4));
    const worker = readFileSync("src/worker/pyodide.worker.ts", "utf8");
    expect(worker).toContain("const pct = 20 + (65 * i) / PACKAGES.length;");
    expect(worker).toContain('const PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn"] as const;');
  });

  it("says honestly what the load downloads", () => {
    expect(downloadNote(false)).toContain("First visit downloads about 90 MB");
    expect(downloadNote(true)).toContain("Loading from this device");
  });
});

describe("CSV shape check (DuckDB accepts malformed files, so Fathom checks first)", () => {
  const enc = (t: string) => new TextEncoder().encode(t);

  it("passes well-formed files, including both samples", () => {
    for (const s of SAMPLES) expect(checkCsvShape(new Uint8Array(readFileSync(`public${s.file}`)))).toBeNull();
    for (const t of [
      "a,b,label\n1,2,x\n3,4,y\n",
      "a,b,label\n1,2,x\n3,4,y", // no final line break
      "a,b,label\r\n1,2,x\r\n3,4,y\r\n", // Windows line breaks
      "\uFEFFa,b,label\n1,2,x\n", // byte-order mark
      'a,b,label\n1,"two\nlines",x\n3,"say ""hi"", ok",y\n', // quoted line break, comma and quote
      "a;b;label\n1;2;x\n3;4;y\n", // semicolons
      "a\tb\tlabel\n1\t2\tx\n", // tabs
      "a,b,label\n\n1,2,x\n\n", // blank lines
      'size,label\n12" pipe,x\n', // a quote inside a value is just a character
      "only\n1\n2\n", // one column
      "",
    ]) {
      expect(checkCsvShape(enc(t)), JSON.stringify(t)).toBeNull();
    }
  });

  it("finds the first line with the wrong number of values", () => {
    expect(checkCsvShape(enc("a,b,label\n1,2,x\n3,4,y\n5,6\n7,8,x,extra\n"))).toEqual({
      kind: "columns",
      line: 4,
      expected: 3,
      found: 2,
      headerLine: 1,
    });
    // Line numbers count physical lines, so a quoted line break moves later lines down.
    expect(checkCsvShape(enc('a,b\n"x\ny",1\n2,3,4\n'))).toMatchObject({ kind: "columns", line: 4 });
    expect(checkCsvShape(enc("\n\na,b\n1,2,3\n"))).toMatchObject({ line: 4, headerLine: 3 });
  });

  it("finds a quote that is never closed", () => {
    expect(checkCsvShape(enc('a,b,label\n1,2,x\n7,"8,y\n9,10,x\n11,12,y,extra\n'))).toEqual({ kind: "quote", line: 3 });
  });

  it("takes the delimiter from the header line", () => {
    expect(headerDelimiter(enc("a;b;c\n1,5;2;3\n"))).toBe(59);
    expect(headerDelimiter(enc('"x,y";b;c\n'))).toBe(59); // commas inside quotes don't count
    expect(headerDelimiter(enc("a\tb\n"))).toBe(9);
    expect(headerDelimiter(enc("only\n1,2,3,4\n"))).toBe(44); // stops at the header line
  });

  it("names the line in plain words", () => {
    const cols = joinText(csvShapeError({ kind: "columns", line: 7, expected: 3, found: 5, headerLine: 1 }));
    expect(cols).toContain("line 7 has 5 values, but the header (line 1) has 3");
    expect(joinText(csvShapeError({ kind: "quote", line: 5 }))).toContain("on line 5 is never closed");
  });
});

describe("missing-value words (M8b)", () => {
  it("are pandas' defaults: unique, with the empty field and NA", () => {
    // The exact list is pinned to pandas by python/tests/test_na_strings.py.
    expect(new Set(NA_STRINGS).size).toBe(NA_STRINGS.length);
    expect(NA_STRINGS).toContain("");
    expect(NA_STRINGS).toContain("NA");
    expect(NA_STRINGS).toHaveLength(19);
  });
});
