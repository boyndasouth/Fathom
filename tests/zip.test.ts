import { strFromU8, strToU8, zipSync } from "fflate";
import { describe, expect, it } from "vitest";
import { extractCsvFromZip, FileError, fileKind, isIgnoredEntry, pickCsvEntry } from "../src/data/zip";

const junk = { "__MACOSX/._data.csv": strToU8("x"), ".DS_Store": strToU8("x"), "notes/readme.txt": strToU8("hi") };

describe("extractCsvFromZip", () => {
  it("extracts the single CSV and ignores __MACOSX and hidden files", async () => {
    const zip = zipSync({ ...junk, "folder/data.csv": strToU8("a,b\n1,2\n") });
    const out = await extractCsvFromZip(zip);
    expect(out.name).toBe("data.csv");
    expect(strFromU8(out.data)).toBe("a,b\n1,2\n");
  });

  it("rejects a ZIP with no CSV", async () => {
    await expect(extractCsvFromZip(zipSync(junk))).rejects.toThrow(/no CSV file inside/);
  });

  it("rejects a ZIP with two CSVs and names them", async () => {
    const zip = zipSync({ "a.csv": strToU8("x\n1\n"), "sub/b.CSV": strToU8("y\n2\n") });
    const err = await extractCsvFromZip(zip).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(FileError);
    expect((err as Error).message).toMatch(/has 2 CSV files \(a\.csv, b\.CSV\)/);
  });

  it("rejects bytes that are not a ZIP", async () => {
    await expect(extractCsvFromZip(strToU8("not a zip at all"))).rejects.toThrow(/could not be opened as a ZIP/);
  });
});

describe("entry helpers", () => {
  it("ignores folders, resource forks and hidden files", () => {
    expect(isIgnoredEntry("dir/")).toBe(true);
    expect(isIgnoredEntry("__MACOSX/x.csv")).toBe(true);
    expect(isIgnoredEntry("a/.hidden.csv")).toBe(true);
    expect(isIgnoredEntry(".git/x.csv")).toBe(true);
    expect(isIgnoredEntry("a/data.csv")).toBe(false);
  });
  it("picks the one CSV regardless of letter case", () => {
    expect(pickCsvEntry(["readme.md", "DATA.CSV"])).toBe("DATA.CSV");
  });
  it("accepts only .csv and .zip names", () => {
    expect(fileKind("x.CSV")).toBe("csv");
    expect(fileKind("x.zip")).toBe("zip");
    expect(() => fileKind("x.xlsx")).toThrow(FileError);
  });
});
