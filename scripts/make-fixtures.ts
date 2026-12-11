// Seeded fixture generator. Run: npm run fixtures
//
// Writes:
//   tests/fixtures/titanic-style.csv              (committed; ~900 made-up rows, Titanic-like columns)
//   tests/fixtures/generated/large-400k.csv       (gitignored; size-guard test, ~33 MB)
//   tests/fixtures/generated/one-csv.zip          (gitignored; ZIP with exactly one CSV + junk)
//   tests/fixtures/generated/no-csv.zip           (gitignored)
//   tests/fixtures/generated/two-csv.zip          (gitignored)
// All data is synthetic; the same seed always gives the same bytes.
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { strToU8, zipSync } from "fflate";
import { makeSyntheticCsv, mulberry32 } from "../src/spikes/syntheticCsv.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "tests", "fixtures");
const gen = join(root, "generated");
mkdirSync(gen, { recursive: true });

const FIRST = ["Anna", "Bert", "Clara", "Dmitri", "Edith", "Felix", "Greta", "Hugo", "Ines", "Jonas", "Kaia", "Lars", "Mira", "Niko", "Olga", "Pavel", "Rosa", "Sven", "Thea", "Viktor"];
const LAST = ["Abernethy", "Brandt", "Castell", "Dorrance", "Ellery", "Faulk", "Garrow", "Hollis", "Ivers", "Jessop", "Kettle", "Lomax", "Marsh", "Norcott", "Orme", "Pruett", "Quill", "Rendle", "Stroud", "Tally"];

export function makeTitanicStyle(rows = 900, seed = 42): string {
  const rand = mulberry32(seed);
  const pick = <T,>(xs: T[]) => xs[Math.floor(rand() * xs.length)];
  const lines = ["PassengerId,Survived,Pclass,Name,Sex,Age,SibSp,Parch,Ticket,Fare,Cabin,Embarked"];
  for (let i = 1; i <= rows; i++) {
    const pclass = rand() < 0.25 ? 1 : rand() < 0.3 ? 2 : 3;
    const sex = rand() < 0.36 ? "female" : "male";
    const age = rand() < 0.2 ? "" : String(Math.max(0.5, Math.round((8 + rand() * 30 + rand() * 30) * 2) / 2));
    const sibsp = rand() < 0.7 ? 0 : Math.floor(rand() * 4) + 1;
    const parch = rand() < 0.75 ? 0 : Math.floor(rand() * 3) + 1;
    const fare = (pclass === 1 ? 30 + rand() * 200 : pclass === 2 ? 10 + rand() * 30 : 5 + rand() * 20).toFixed(4);
    const cabin = pclass === 1 && rand() < 0.8 ? `${pick(["A", "B", "C", "D", "E"])}${1 + Math.floor(rand() * 120)}` : rand() < 0.05 ? `F${1 + Math.floor(rand() * 40)}` : "";
    const embarked = rand() < 0.003 ? "" : rand() < 0.72 ? "S" : rand() < 0.65 ? "C" : "Q";
    const title = sex === "female" ? (rand() < 0.5 ? "Mrs." : "Miss") : "Mr.";
    const name = `"${pick(LAST)}, ${title} ${pick(FIRST)}"`;
    const ticket = rand() < 0.25 ? `PC ${10000 + Math.floor(rand() * 9000)}` : String(100000 + Math.floor(rand() * 900000));
    // Survival depends on sex and class, plus noise (like the real thing, but made up).
    const z = (sex === "female" ? 1.6 : -1.1) + (pclass === 1 ? 0.9 : pclass === 3 ? -0.8 : 0) + (rand() - 0.5);
    const survived = rand() < 1 / (1 + Math.exp(-z)) ? 1 : 0;
    lines.push([i, survived, pclass, name, sex, age, sibsp, parch, ticket, fare, cabin, embarked].join(","));
  }
  return lines.join("\n") + "\n";
}

const titanic = makeTitanicStyle();
writeFileSync(join(root, "titanic-style.csv"), titanic);
writeFileSync(join(gen, "large-400k.csv"), makeSyntheticCsv(400_000, 42));
const junk = { "__MACOSX/._titanic-style.csv": strToU8("x"), ".DS_Store": strToU8("x"), "readme.txt": strToU8("hi") };
writeFileSync(join(gen, "one-csv.zip"), zipSync({ ...junk, "data/titanic-style.csv": strToU8(titanic) }));
writeFileSync(join(gen, "no-csv.zip"), zipSync(junk));
writeFileSync(join(gen, "two-csv.zip"), zipSync({ "a.csv": strToU8("x\n1\n"), "b.csv": strToU8("y\n2\n") }));
console.log(`Fixtures written to ${root}`);
