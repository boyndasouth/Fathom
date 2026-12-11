import { describe, expect, it } from "vitest";
import {
  buildSamplesSql,
  buildStatsSql,
  detectTask,
  duckTypeToColumnType,
  guessTarget,
  isIdLike,
  quoteIdent,
  toColumnProfiles,
  type ColumnProfile,
  type DatasetProfile,
  type SchemaColumn,
} from "../src/data/profile";

function col(name: string, over: Partial<ColumnProfile> = {}): ColumnProfile {
  return { name, type: "number", missingPct: 0, unique: 3, min: null, max: null, samples: [], ...over };
}
function ds(columns: ColumnProfile[], rows = 100): DatasetProfile {
  return { rows, columns, sampled: false, ms: 1 };
}

describe("duckTypeToColumnType", () => {
  it("maps DuckDB types to the four plain types", () => {
    for (const t of ["BIGINT", "INTEGER", "DOUBLE", "DECIMAL(10,2)", "FLOAT", "HUGEINT", "UBIGINT", "SMALLINT"]) {
      expect(duckTypeToColumnType(t)).toBe("number");
    }
    expect(duckTypeToColumnType("BOOLEAN")).toBe("boolean");
    for (const t of ["DATE", "TIMESTAMP", "TIMESTAMP WITH TIME ZONE", "TIME"]) {
      expect(duckTypeToColumnType(t)).toBe("date");
    }
    for (const t of ["VARCHAR", "BLOB", "UUID", "VARCHAR[]"]) expect(duckTypeToColumnType(t)).toBe("text");
  });
});

describe("SQL builders", () => {
  const schema: SchemaColumn[] = [
    { name: "age", duckType: "DOUBLE" },
    { name: 'we"ird name', duckType: "VARCHAR" },
    { name: "when", duckType: "DATE" },
  ];
  it("quotes identifiers", () => {
    expect(quoteIdent('a"b')).toBe('"a""b"');
  });
  it("builds one aggregate query with min/max only for numbers and dates", () => {
    const sql = buildStatsSql("data", schema);
    expect(sql).toContain('count(DISTINCT "we""ird name")::DOUBLE AS u1');
    expect(sql).toContain('min("age")::DOUBLE AS lo0');
    expect(sql).toContain('max("when")::VARCHAR AS hi2');
    expect(sql).not.toContain("lo1");
    expect(sql.endsWith('FROM "data"')).toBe(true);
  });
  it("builds the sample query with positional aliases", () => {
    expect(buildSamplesSql("data", schema, 10)).toBe(
      'SELECT "age"::VARCHAR AS c0, "we""ird name"::VARCHAR AS c1, "when"::VARCHAR AS c2 FROM "data" LIMIT 10',
    );
  });
});

describe("toColumnProfiles", () => {
  const schema: SchemaColumn[] = [
    { name: "id", duckType: "BIGINT" },
    { name: "age", duckType: "DOUBLE" },
    { name: "sex", duckType: "VARCHAR" },
    { name: "when", duckType: "DATE" },
    { name: "flag", duckType: "BOOLEAN" },
  ];
  const stats = {
    n: 4n, // DuckDB may hand back BigInt
    m0: 0, u0: 4, lo0: 1, hi0: 4n,
    m1: 1, u1: 3, lo1: 0.5, hi1: 80,
    m2: 0, u2: 2,
    m3: 2, u3: 2, lo3: "2024-01-01", hi3: "2024-02-01",
    m4: 4, u4: 0,
  };
  const sampleRows = [
    { c0: "1", c1: "22.0", c2: "male", c3: null, c4: null },
    { c0: "2", c1: null, c2: "female", c3: "2024-01-01", c4: null },
    { c0: "3", c1: "22.0", c2: "male", c3: "2024-02-01", c4: null },
    { c0: "4", c1: "0.5", c2: "", c3: null, c4: null },
  ];
  const out = toColumnProfiles(schema, stats, sampleRows);

  it("counts rows and maps every column", () => {
    expect(out.rows).toBe(4);
    expect(out.columns.map((c) => c.type)).toEqual(["number", "number", "text", "date", "boolean"]);
  });
  it("computes missing %, distinct counts and min/max", () => {
    const [id, age, sex, when, flag] = out.columns;
    expect(id).toMatchObject({ missingPct: 0, unique: 4, min: 1, max: 4 });
    expect(age).toMatchObject({ missingPct: 25, unique: 3, min: 0.5, max: 80 });
    expect(sex).toMatchObject({ min: null, max: null, unique: 2 });
    expect(when).toMatchObject({ missingPct: 50, min: "2024-01-01", max: "2024-02-01" });
    expect(flag).toMatchObject({ missingPct: 100, unique: 0, samples: [] });
  });
  it("takes up to 3 distinct, non-empty example values", () => {
    expect(out.columns[0].samples).toEqual(["1", "2", "3"]);
    expect(out.columns[1].samples).toEqual(["22.0", "0.5"]);
    expect(out.columns[2].samples).toEqual(["male", "female"]);
  });
  it("handles an empty table", () => {
    const empty = toColumnProfiles(schema.slice(0, 1), { n: 0, m0: 0, u0: 0, lo0: null, hi0: null }, []);
    expect(empty.columns[0]).toMatchObject({ missingPct: 0, unique: 0, min: null, max: null, samples: [] });
  });
});

describe("guessTarget", () => {
  it("prefers conventional names, case-insensitively", () => {
    const p = ds([col("PassengerId", { unique: 100 }), col("Survived", { unique: 2 }), col("Embarked", { type: "text" })]);
    expect(guessTarget(p)).toBe("Survived");
    expect(guessTarget(ds([col("a"), col("LABEL"), col("b")]))).toBe("LABEL");
  });
  it("follows the preference order", () => {
    expect(guessTarget(ds([col("outcome"), col("class"), col("target")]))).toBe("target");
  });
  it("falls back to the last column", () => {
    expect(guessTarget(ds([col("a"), col("b"), col("c")]))).toBe("c");
  });
  it("never defaults to an ID-like column", () => {
    expect(guessTarget(ds([col("a"), col("b"), col("row_id", { unique: 100 })]))).toBe("b");
    // Even when the ID-like column has a target-like name.
    expect(guessTarget(ds([col("target", { unique: 100 }), col("x")]))).toBe("x");
  });
  it("skips entirely empty columns", () => {
    expect(guessTarget(ds([col("a"), col("b", { missingPct: 100, unique: 0 })]))).toBe("a");
  });
  it("still returns something when every column is ID-like, and empty string for no columns", () => {
    expect(guessTarget(ds([col("a", { unique: 100 }), col("b", { unique: 100 })]))).toBe("b");
    expect(guessTarget(ds([]))).toBe("");
  });
  it("isIdLike needs more than one row", () => {
    expect(isIdLike(col("a", { unique: 1 }), 1)).toBe(false);
    expect(isIdLike(col("a", { unique: 5 }), 5)).toBe(true);
  });
});

describe("detectTask", () => {
  it("text and boolean columns are classification", () => {
    expect(detectTask(col("s", { type: "text", unique: 500 }))).toBe("classification");
    expect(detectTask(col("b", { type: "boolean", unique: 2 }))).toBe("classification");
  });
  it("numbers with 20 or fewer distinct values are classification", () => {
    expect(detectTask(col("n", { unique: 2 }))).toBe("classification");
    expect(detectTask(col("n", { unique: 20 }))).toBe("classification");
  });
  it("numbers with more than 20 distinct values are regression", () => {
    expect(detectTask(col("n", { unique: 21 }))).toBe("regression");
  });
});
