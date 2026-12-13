// Types for check-readme.mjs (so the TypeScript tests can import it).
export function relativeTargets(markdown: string): string[];
export function brokenTargets(markdown: string, baseDir: string, exists?: (path: string) => boolean): string[];
