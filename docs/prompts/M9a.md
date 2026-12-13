# M9a prompt: the dive (layout and tokens)

```
Context
You are working on Fathom, an offline, browser-based AutoML tool for tabular data (CSV, or a ZIP with one CSV). A beginner drops a CSV, runs pre-flight checks, trains models, and explores them in 3D. Milestones M0–M8b are done and deployed. This is M9a: a visual redesign that turns the page into one "dive" through the workflow. Stack: TypeScript + React + Vite; Python (scikit-learn) runs in Pyodide in a Web Worker; Three.js scenes. Hard constraints: browser-only (no user data leaves the device), free tier only (static hosting), no packages that need native compilation (builder is on Windows), Intel Iris Xe graphics (no heavy effects), reproducible, honest UI labels.

Goal
The app reads as one descent: each stage sits at a depth, a depth gauge shows progress and jumps between stages, the background darkens as you go down, and every panel uses one set of design tokens, without changing behaviour or the 3D scenes.

Prerequisites
M0–M8b pass. Panels in src/ui/ each render null until their stage is reached. Store: src/state/store.ts (file, targetColumn, preflight.kind, search.kind). The tour (src/ui/tourSteps.ts) finds panels by class name: .dropzone, .preflight, .leaderboard-panel, .explore-panel, .boundary-controls, .error-explorer, .export-panel. Do not rename these.

Tasks
1. Work on branch m9a-dive.
2. Create src/ui/depth.ts (pure): DEPTH_ZONES (id, fathoms, title, short plain-language line) for surface (0), checks (10), models (30), explore (60), export (100); reachedZones(progress) → which zones are open; lockedText(zone, progress) → what to do first (reuse the wording style in tourSteps.ts).
3. Create src/ui/DepthZone.tsx: a <section id="zone-…"> with a depth marker ("10 fathoms"), title and line; when locked it shows lockedText and nothing else.
4. Create src/ui/DepthGauge.tsx: a fixed left rail (<nav aria-label="Stages">) with a tick per zone; reached zones are buttons that scroll to the zone; the zone in view is marked aria-current (pure zoneIndexAt in depth.ts, measured on scroll at most once a frame); a live readout of the current depth. On narrow screens it becomes a top strip.
5. Edit src/App.tsx: group the existing panels into zones (surface: header, status, Dropzone, SizeWarning, TargetPicker, ColumnTable; checks: PreflightPanel; models: Leaderboard, TunePanel; explore: ExplorePanel; export: ExportPanel). OfflinePanel and the build stamp go in a footer.
6. Install @fontsource/instrument-serif (headings) and @fontsource-variable/jetbrains-mono (numbers), Latin subset only. Add woff2 to the service worker precache globPatterns in vite.config.ts so fonts work offline.
7. Rewrite src/index.css around tokens (:root custom properties for the depth palette, accent, surfaces, radii, fonts). Dark ocean theme with color-scheme: dark; the body gradient runs from a lit surface to the abyss across the page height (pure CSS, no scroll JS). Panels become translucent cards; one primary-button style for the main action of each stage (Check my data, Train models, Explore your data, Download model). Keep every existing class name working. Keep severity colours distinguishable and text contrast at WCAG AA or better.
8. Respect prefers-reduced-motion (no smooth scroll, no transitions).
9. Unit tests in tests/depth.test.ts for reachedZones and lockedText.

Interfaces
type ZoneId = "surface" | "checks" | "models" | "explore" | "export";
interface DepthProgress { data: boolean; target: boolean; checks: boolean; models: boolean }
export const DEPTH_ZONES: readonly { id: ZoneId; fathoms: number; title: string; line: string }[];
export function reachedZones(p: DepthProgress): ZoneId[];
export function lockedText(id: ZoneId, p: DepthProgress): string | null;
export function zoneIndexAt(tops: readonly number[], viewportHeight: number): number;

Acceptance criteria
- [ ] Full flow works on both sample datasets, exactly as before.
- [ ] Gauge shows five zones; locked zones say what to do first; clicking a reached zone scrolls to it.
- [ ] Tour finds every panel (run it with a sample loaded and models trained).
- [ ] "UMAP view (display only)" and "PCA view (used for boundaries)" labels unchanged and visible.
- [ ] Fonts load offline after the first visit (DevTools → Network → Offline, reload).
- [ ] No 3D frame-rate change (FPS counter in the cloud view).
- [ ] tsc, lint, tests, and build all pass.

Out of scope
Changes to src/scenes/*, full-screen 3D, sonar ping, scene reactions, sound, command palette (all M9b or Future work). New features or new store fields. README GIFs.

Verification
npm test; npm run lint; npm run build; npm run dev, then load each sample, run checks, train, explore, export, take the tour. Check at 1280px and at 600px wide. Toggle reduced motion in DevTools → Rendering.

Report back
Files changed, anything you could not verify (especially offline fonts and contrast), and any deviation from SPEC.md.
```
