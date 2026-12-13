// Fails if a relative link or image in README.md points at a file that doesn't exist (M8b).
// Web links (http, https, mailto) and in-page anchors are not checked. Run: node scripts/check-readme.mjs
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

/** Every relative target of a Markdown link/image or an HTML src/href, outside fenced code blocks. */
export function relativeTargets(markdown) {
  const text = markdown.replace(/^(```|~~~)[^\n]*\n[\s\S]*?^\1[^\n]*$/gm, "").replace(/`[^`\n]*`/g, "");
  const found = [];
  for (const m of text.matchAll(/!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)/g)) found.push(m[1]);
  for (const m of text.matchAll(/\b(?:src|href)\s*=\s*"([^"]+)"/g)) found.push(m[1]);
  return found
    .filter((t) => !/^(?:[a-z][a-z0-9+.-]*:|#|\/\/)/i.test(t))
    .map((t) => decodeURIComponent(t.split(/[?#]/)[0]))
    .filter((t) => t.length > 0);
}

/** The targets that don't exist, resolved against the README's folder. */
export function brokenTargets(markdown, baseDir, exists = existsSync) {
  return [...new Set(relativeTargets(markdown))].filter((t) => !exists(resolve(baseDir, t)));
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
  const readme = resolve(root, "README.md");
  const broken = brokenTargets(readFileSync(readme, "utf8"), root);
  if (broken.length) {
    console.error(`[check-readme] ${broken.length} broken link(s) in README.md:\n  ${broken.join("\n  ")}`);
    process.exit(1);
  }
  console.log(`[check-readme] README.md: ${relativeTargets(readFileSync(readme, "utf8")).length} relative links, all present.`);
}
