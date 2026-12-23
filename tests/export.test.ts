// M7a: test-a-row form generation, ONNX feeds from onnx_inputs.json, the ZIP manifest, and the
// ExportPayload runtime check.
import { unzipSync } from "fflate";
import { describe, expect, it } from "vitest";
import { bundleFolder, onnxFromBundle, onnxStatusLine, zipBundle, zipManifest } from "../src/data/exportBundle";
import { buildFeeds, compareParity, tiedRows, datePart, isOnnxInputsDoc, numberOf, parseDate, toIsoDate, type OnnxInputsDoc } from "../src/data/onnxFeeds";
import type { DatasetProfile } from "../src/data/profile";
import {
  applyStats,
  buildMediansSql,
  buildTopValuesSql,
  formFields,
  rangeHint,
  rowFromForm,
  unusedColumns,
  valuesFromRow,
} from "../src/data/testRow";
import { isExportPayload, type ColumnPlan, type ExportFile, type ExportPayload } from "../src/worker/protocol";

const enc = (s: string) => new TextEncoder().encode(s);

// ---------------------------------------------------------------- the form

const PLAN: ColumnPlan[] = [
  { column: "PassengerId", kind: "numeric", action: "drop", reason: "ID" },
  { column: "Survived", kind: "numeric", action: "impute_scale", reason: "" },
  { column: "Age", kind: "numeric", action: "impute_scale", reason: "" },
  { column: "Sex", kind: "categorical", action: "impute_onehot", reason: "" },
  { column: "Joined", kind: "date", action: "date_parts", reason: "" },
  { column: "VIP", kind: "numeric", action: "impute_scale", reason: "" },
  { column: "Name", kind: "text", action: "drop", reason: "free text" },
];

const PROFILE: DatasetProfile = {
  rows: 900,
  sampled: false,
  ms: 1,
  columns: [
    { name: "PassengerId", type: "number", missingPct: 0, unique: 900, min: 1, max: 900, samples: [] },
    { name: "Survived", type: "number", missingPct: 0, unique: 2, min: 0, max: 1, samples: [] },
    { name: "Age", type: "number", missingPct: 20, unique: 80, min: 0.42, max: 80, samples: [] },
    { name: "Sex", type: "text", missingPct: 0, unique: 2, min: null, max: null, samples: ["male"] },
    { name: "Joined", type: "date", missingPct: 0, unique: 300, min: "2020-01-01", max: "2023-12-31", samples: [] },
    { name: "VIP", type: "boolean", missingPct: 1, unique: 2, min: null, max: null, samples: [] },
    { name: "Name", type: "text", missingPct: 0, unique: 900, min: null, max: null, samples: [] },
  ],
};

describe("test-a-row form", () => {
  const fields = formFields(PLAN, PROFILE, "Survived");

  it("has one field per used column, never the target or left-out columns", () => {
    expect(fields.map((f) => [f.column, f.kind])).toEqual([
      ["Age", "number"],
      ["Sex", "category"],
      ["Joined", "date"],
      ["VIP", "boolean"],
    ]);
    expect(fields[0]).toMatchObject({ min: 0.42, max: 80, missingPct: 20 });
    expect(rangeHint(fields[0])).toBe("seen from 0.42 to 80");
    expect(unusedColumns(PLAN, "Survived")).toEqual(["PassengerId", "Name"]);
  });

  it("builds DuckDB queries for seen values and medians", () => {
    const top = buildTopValuesSql("data", fields)!;
    expect(top).toContain(`(SELECT 1 AS k, "Sex"::VARCHAR AS v`);
    expect(top).toContain(`(SELECT 2 AS k, "Joined"::VARCHAR`);
    expect(top).toContain(`(SELECT 3 AS k, "VIP"::VARCHAR`);
    expect(top).not.toContain(`"Age"`);
    expect(top.split("UNION ALL")).toHaveLength(3);
    expect(buildMediansSql("data", fields)).toBe(`SELECT median("Age")::DOUBLE AS m0 FROM "data"`);
    expect(buildMediansSql("data", fields.filter((f) => f.kind !== "number"))).toBeNull();
  });

  it("fills dropdowns and typical values from the query results", () => {
    const top = [
      { k: 1, v: "male", n: 577 },
      { k: 1, v: "female", n: 314 },
      { k: 2, v: "07/26/2021", n: 3 },
      { k: 3, v: "false", n: 800 },
    ];
    const { fields: out, typical } = applyStats(fields, top, { m0: 28 });
    expect(out[1].options).toEqual(["male", "female"]);
    expect(typical).toEqual({ Age: "28", Sex: "male", Joined: "2021-07-26", VIP: "false" });
  });

  it("prefills from a cloud row and turns the form into a row to predict", () => {
    const typical = { Age: "28", Sex: "male", Joined: "2021-07-26", VIP: "false" };
    const v = valuesFromRow(fields, { Age: 22.5, Sex: null, Joined: "2020-01-31", VIP: "True", Other: 1 }, typical);
    expect(v).toEqual({ Age: "22.5", Sex: "", Joined: "2020-01-31", VIP: "true" });
    expect(rowFromForm(fields, v)).toEqual({ row: { Age: 22.5, Sex: null, Joined: "2020-01-31", VIP: true }, errors: [] });
    const bad = rowFromForm(fields, { Age: "old", Sex: "female", Joined: "someday", VIP: "" });
    expect(bad.row).toEqual({ Age: null, Sex: "female", Joined: null, VIP: null });
    expect(bad.errors).toHaveLength(2);
    expect(bad.errors[0]).toContain('"Age" needs a number');
  });
});

// ---------------------------------------------------------------- ONNX feeds

describe("dates and numbers, as pandas and export.py read them", () => {
  // Expected values from pandas (fathom.preprocess.to_datetime) and python/tests/test_export.py.
  it.each([
    ["2020-07-26", 2020, 7, 6],
    ["2020/7/6", 2020, 7, 0],
    ["2021-02-28 13:45:00", 2021, 2, 6],
    ["07/26/2020", 2020, 7, 6],
    ["26/07/2020", 2020, 7, 6],
    ["1/2/2020", 2020, 1, 3],
    ["2024-02-29", 2024, 2, 3],
    ["1999.12.31", 1999, 12, 4],
  ])("%s", (text, year, month, weekday) => {
    expect([datePart(text, "year"), datePart(text, "month"), datePart(text, "weekday")]).toEqual([year, month, weekday]);
  });

  it("unreadable dates are missing (NaN)", () => {
    for (const v of [null, undefined, "", "soon", "2020-13-01", "2021-02-29", 20200101]) expect(datePart(v, "year")).toBeNaN();
    expect(parseDate("2021-02-28")).toEqual({ year: 2021, month: 2, day: 28, weekday: 6 });
    expect(toIsoDate("1/2/2020")).toBe("2020-01-02");
    expect(toIsoDate("nope")).toBe("");
  });

  it("numbers", () => {
    expect(numberOf("3.5")).toBe(3.5);
    expect(numberOf(2)).toBe(2);
    expect(numberOf("True")).toBe(1);
    expect(numberOf(false)).toBe(0);
    for (const v of [null, undefined, "", "abc"]) expect(numberOf(v)).toBeNaN();
  });
});

const DOC: OnnxInputsDoc = {
  inputs: [
    { name: "Age", column: "Age", kind: "number", type: "float64", shape: ["N", 1], missing: "NaN" },
    { name: "Sex", column: "Sex", kind: "category", type: "string", shape: ["N", 1], missing: "" },
    { name: "Joined__year", column: "Joined", kind: "date_part", part: "year", type: "float64" },
    { name: "Joined__month", column: "Joined", kind: "date_part", part: "month", type: "float64" },
    { name: "Joined__weekday", column: "Joined", kind: "date_part", part: "weekday", type: "float64" },
  ],
  outputs: { label: "label", probabilities: "probabilities", classes: ["0", "1"] },
  opset: 17,
};

describe("ONNX feeds from onnx_inputs.json", () => {
  it("accepts the document export.py writes, rejects broken ones", () => {
    expect(isOnnxInputsDoc(DOC)).toBe(true);
    expect(isOnnxInputsDoc({ ...DOC, inputs: [] })).toBe(false);
    expect(isOnnxInputsDoc({ ...DOC, inputs: [{ ...DOC.inputs[1], type: "float64" }] })).toBe(false);
    expect(isOnnxInputsDoc({ ...DOC, inputs: [{ ...DOC.inputs[2], part: "day" }] })).toBe(false);
    expect(isOnnxInputsDoc({ ...DOC, outputs: { label: "label" } })).toBe(false);
  });

  it("builds one [N, 1] feed per input with the missing-value rules", () => {
    const feeds = buildFeeds(DOC.inputs, [
      { Age: 22, Sex: "male", Joined: "2020-07-26" },
      { Age: null, Sex: null, Joined: null },
      { Age: "31", Sex: "", Joined: "07/26/2020" },
    ]);
    expect(Object.keys(feeds)).toEqual(DOC.inputs.map((i) => i.name));
    expect(feeds.Sex).toEqual({ type: "string", data: ["male", "", ""] });
    const age = feeds.Age.data as Float64Array;
    expect(age[0]).toBe(22);
    expect(age[1]).toBeNaN();
    expect(age[2]).toBe(31);
    expect(Array.from(feeds.Joined__year.data as Float64Array)).toEqual([2020, NaN, 2020]);
    expect(Array.from(feeds.Joined__weekday.data as Float64Array)).toEqual([6, NaN, 6]);
    expect(feeds.Joined__month.type).toBe("float64");
  });

  it("compares with Python like export.py does", () => {
    const exp = { labels: ["a", "b"], proba: [[0.9, 0.1], [0.2, 0.8]] };
    expect(compareParity(exp, ["a", "b"], Float32Array.from([0.9, 0.1, 0.2, 0.8]))).toMatchObject({ ok: true, parityRows: 2 });
    expect(compareParity(exp, ["a", "a"], [0.9, 0.1, 0.2, 0.8]).ok).toBe(false);
    const off = compareParity(exp, ["a", "b"], [0.9, 0.1, 0.2003, 0.7997]);
    expect(off.ok).toBe(false);
    expect(off.reason).toBe(
      "The ONNX format rounds numbers to 32-bit before the model, which changed this model's predictions by up to 0.00030. The Python scorer is exact.",
    );
    expect(compareParity(exp, ["a"], [0.9, 0.1]).ok).toBe(false);
    expect(compareParity(exp, ["a", "b"], [0.9, 0.1, NaN, 0.8]).ok).toBe(false);
  });

  it("skips exact ties in the class check, counts them, and still checks their probabilities", () => {
    const exp = { labels: ["a", "a", "a"], proba: [[0.5, 0.5], [0.9, 0.1], [0.5, 0.5]] };
    // Python said "a" on the tied rows; the ONNX file said "b" on one. That's allowed.
    const tie = compareParity(exp, ["b", "a", "a"], [0.5, 0.5, 0.9, 0.1, 0.5, 0.5]);
    expect(tie).toEqual({ ok: true, parityRows: 3, maxProbaDiff: 0, tiedRowsSkipped: 2 });
    // A near tie (0.5 vs 0.49999) is not exact: a different class there still fails.
    const near = compareParity({ labels: ["a"], proba: [[0.50001, 0.49999]] }, ["b"], [0.50001, 0.49999]);
    expect(near).toMatchObject({ ok: false, tiedRowsSkipped: 0, reason: "Its predicted class differed from Python's on 1 of 1 held-out rows." });
    // Probabilities on a tied row still count.
    expect(compareParity(exp, ["a", "a", "a"], [0.5, 0.5, 0.9, 0.1, 0.6, 0.4]).ok).toBe(false);
    expect(tiedRows([[0.5, 0.5], [1 / 3, 1 / 3, 1 / 3], [0.7, 0.2, 0.1], [0.4, 0.4 + 1e-12, 0.2], [1]])).toEqual([0, 1, 3]);
  });

  it("gives the plain 32-bit reason for tree models", () => {
    const exp = { labels: ["a"], proba: [[0.6, 0.4]], roundsBefore: "the trees" };
    expect(compareParity(exp, ["a"], [0.614, 0.386]).reason).toBe(
      "The ONNX format rounds numbers to 32-bit before the trees, which changed this model's predictions by up to 0.014. The Python scorer is exact.",
    );
  });
});

// ---------------------------------------------------------------- the bundle

const BASE: ExportFile[] = ["model.pkl", "score.py", "requirements.txt", "metadata.json", "README.md", "fathom/__init__.py", "fathom/preprocess.py"].map(
  (name) => ({ name, bytes: enc(`contents of ${name}`) }),
);
const ONNX_BYTES = new Uint8Array([8, 7, 18, 3, 1, 2]);
const WITH_ONNX: ExportFile[] = [...BASE, { name: "model.onnx", bytes: ONNX_BYTES }, { name: "onnx_inputs.json", bytes: enc(JSON.stringify(DOC)) }];

const okPayload = (): ExportPayload => ({
  modelId: "forest_tuned",
  files: WITH_ONNX,
  onnx: { ok: true, sizeBytes: ONNX_BYTES.byteLength, parityRows: 200, maxProbaDiff: 1.8e-7, tiedRowsSkipped: 0, opset: 17 },
  ms: 1234,
});

describe("the ZIP", () => {
  it("puts every file in one folder named after the model, in bundle order", () => {
    const folder = bundleFolder("forest_tuned");
    expect(folder).toBe("fathom-forest_tuned");
    expect(bundleFolder("a b/../c")).toBe("fathom-a_b_c");
    const manifest = zipManifest(WITH_ONNX, folder);
    expect(manifest.map((m) => m.path)).toEqual(WITH_ONNX.map((f) => `${folder}/${f.name}`));
    expect(manifest[7]).toEqual({ path: "fathom-forest_tuned/model.onnx", bytes: 6 });
    const unzipped = unzipSync(zipBundle(WITH_ONNX, folder));
    expect(Object.keys(unzipped)).toEqual(manifest.map((m) => m.path));
    expect(unzipped["fathom-forest_tuned/model.onnx"]).toEqual(ONNX_BYTES);
    expect(new TextDecoder().decode(unzipped["fathom-forest_tuned/fathom/preprocess.py"])).toBe("contents of fathom/preprocess.py");
  });

  it("is byte-for-byte the same for the same files", () => {
    expect(zipBundle(BASE, "x")).toEqual(zipBundle(BASE, "x"));
  });

  it("status line says exactly what is inside", () => {
    expect(onnxStatusLine(okPayload().onnx)).toBe("Includes ONNX (checked against Python on 200 rows).");
    expect(onnxStatusLine({ ...okPayload().onnx, tiedRowsSkipped: 3 } as ExportPayload["onnx"])).toBe(
      "Includes ONNX (checked against Python on 200 rows; 3 tied rows skipped in the label check).",
    );
    expect(onnxStatusLine({ ok: false, reason: "Its predicted class differed from Python's on 2 of 200 held-out rows" })).toBe(
      "No ONNX for this model: Its predicted class differed from Python's on 2 of 200 held-out rows. The Python scorer is included.",
    );
    expect(
      onnxStatusLine({
        ok: false,
        reason: "The ONNX format rounds numbers to 32-bit before the trees, which changed this model's predictions by up to 0.014. The Python scorer is exact.",
      }),
    ).toBe(
      "No ONNX for this model: The ONNX format rounds numbers to 32-bit before the trees, which changed this model's predictions by up to 0.014. The Python scorer is exact and is included.",
    );
  });

  it("finds the ONNX file and its inputs in a bundle", () => {
    const got = onnxFromBundle(okPayload());
    expect(got?.bytes).toEqual(ONNX_BYTES);
    expect((got?.doc.outputs as { classes?: string[] } | undefined)?.classes).toEqual(["0", "1"]);
    expect(onnxFromBundle({ modelId: "m", files: BASE, onnx: { ok: false, reason: "x" }, ms: 1 })).toBeNull();
    const broken = okPayload();
    broken.files = [...BASE, { name: "model.onnx", bytes: ONNX_BYTES }, { name: "onnx_inputs.json", bytes: enc("{") }];
    expect(onnxFromBundle(broken)).toBeNull();
  });
});

describe("isExportPayload", () => {
  it("accepts a bundle with and without ONNX", () => {
    expect(isExportPayload(okPayload())).toBe(true);
    expect(isExportPayload({ modelId: "gboost", files: BASE, onnx: { ok: false, reason: "parity failed" }, ms: 10 })).toBe(true);
  });

  it("rejects missing required files, stray or missing ONNX files, and bad fields", () => {
    const p = okPayload;
    expect(isExportPayload({ ...p(), files: WITH_ONNX.filter((f) => f.name !== "score.py") })).toBe(false);
    expect(isExportPayload({ ...p(), files: WITH_ONNX.filter((f) => f.name !== "onnx_inputs.json") })).toBe(false);
    expect(isExportPayload({ ...p(), onnx: { ok: false, reason: "no" } })).toBe(false); // ONNX files without ok
    expect(isExportPayload({ ...p(), files: BASE })).toBe(false); // ok without the files
    expect(isExportPayload({ ...p(), onnx: { ...p().onnx, sizeBytes: 999 } })).toBe(false);
    expect(isExportPayload({ ...p(), onnx: { ok: false, reason: "" }, files: BASE })).toBe(false);
    expect(isExportPayload({ ...p(), files: [...WITH_ONNX, WITH_ONNX[0]] })).toBe(false); // duplicate name
    expect(isExportPayload({ ...p(), files: WITH_ONNX.map((f) => ({ name: f.name, bytes: Array.from(f.bytes) })) })).toBe(false);
    expect(isExportPayload({ ...p(), ms: -1 })).toBe(false);
    expect(isExportPayload({ ...p(), onnx: { ...p().onnx, maxProbaDiff: NaN } })).toBe(false);
    expect(isExportPayload({ ...p(), onnx: { ...p().onnx, tiedRowsSkipped: undefined } })).toBe(false);
    expect(isExportPayload({ ...p(), onnx: { ...p().onnx, tiedRowsSkipped: 201 } })).toBe(false);
    expect(isExportPayload(null)).toBe(false);
  });
});
