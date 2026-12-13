// M8b: the README link checker (scripts/check-readme.mjs).
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { brokenTargets, relativeTargets } from "../scripts/check-readme.mjs";

describe("README link checker", () => {
  it("finds relative links and images, and skips web links, anchors and code", () => {
    const md = [
      "[spec](SPEC.md) and ![demo](docs/media/01.gif \"A title\") and [web](https://example.com)",
      "[anchor](#limitations) [mail](mailto:a@b.c) [section](docs/spikes.md#m8a)",
      '<img src="docs/media/02.gif" alt=""> <a href="http://x.y">x</a>',
      "`[not a link](inline-code.md)`",
      "```md",
      "[also not](fenced.md)",
      "```",
      "[spaced](docs/my%20file.md)",
    ].join("\n");
    expect(relativeTargets(md)).toEqual(["SPEC.md", "docs/media/01.gif", "docs/spikes.md", "docs/my file.md", "docs/media/02.gif"]);
  });

  it("reports a missing image", () => {
    const exists = (p: string) => !p.endsWith("missing.gif");
    expect(brokenTargets("![a](docs/media/missing.gif) [b](SPEC.md)", "/repo", exists)).toEqual(["docs/media/missing.gif"]);
  });

  it("passes on the real README", () => {
    const root = resolve(__dirname, "..");
    expect(brokenTargets(readFileSync(resolve(root, "README.md"), "utf8"), root)).toEqual([]);
  });
});
