# M9b prompt: the dive (scenes)

```
Context
You are working on Fathom, an offline, browser-based AutoML tool for tabular data (CSV, or a ZIP with one CSV). M0–M9a are done: M9a turned the page into a "dive" (depth zones, depth gauge, ocean design tokens in src/index.css). This is M9b: make the 3D data cloud feel alive and give it room. Stack: TypeScript + React + Vite, Three.js via @react-three/fiber, Python (scikit-learn) in Pyodide in a Web Worker. Hard constraints: browser-only (no user data leaves the device), free tier only, no native-compiled packages (Windows), Intel Iris Xe graphics (under ~20k points, instanced, keep the 2D fallback), reproducible, honest UI labels.

Goal
The cloud reveals itself with a short sonar ping, pulses as each model finishes training, can be opened full-screen, and still costs nothing when idle.

Prerequisites
M9a passes. src/scenes/DataCloud.tsx: one InstancedMesh, <Canvas frameloop="demand"> (frames drawn only on change), dpr capped at 1.5, CANVAS_HEIGHT = 560, 2D fallback when WebGL is missing (?nowebgl=1), FPS counter (?fps=1), TourCamera. Store: search.kind and search.partials (src/state/store.ts). prefersReducedMotion() is in src/ui/tourState.ts. Design tokens: --sea-*, --accent, --card in src/index.css.

Tasks
1. Work on branch m9b-scenes, branched from m9a-dive.
2. Create src/data/sonar.ts (pure, no three.js) with the functions in Interfaces.
3. Create src/scenes/Sonar.tsx: (a) one thin, transparent, expanding ring mesh at the cloud centre; (b) a per-point reveal driven by one shader uniform (onBeforeCompile on the instanced material, using the per-instance distance from centre). Do not rewrite instance colours every frame. While an animation runs, call invalidate() each frame; when it ends, stop, so the scene is back to on-demand drawing.
4. In DataCloud.tsx, play the ping when the cloud first appears and when the view switches between PCA and UMAP. Play a pulse (brief brightness/scale swell of all points, under 600 ms) each time search.partials grows while the cloud is open.
5. Add a "Full-screen view" button to the cloud toolbar. It switches the stage to position: fixed over the whole window (canvas height 100vh). The legend, view toggle with its labels, tooltip, row panel and a Close button float on top. Esc closes. Opening the tour closes it. Lock page scroll while it is open. Hide the button in the 2D fallback.
6. Replace the hard-coded #20242c canvas background (DataCloud.tsx, Terrain.tsx, and the 2D fallback's fillStyle) with the theme's deep-sea colour.
7. With reduced motion on: no ping, no pulse, points appear at once.
8. Unit tests in tests/sonar.test.ts.

Interfaces
export const PING_MS = 1200;
export const PULSE_MS = 500;
/** Ring radius at a moment (0 → maxRadius over PING_MS, eased). */
export function pingFront(elapsedMs: number, maxRadius: number): number;
/** How visible a point is (0..1): 1 once the ring has passed it. */
export function revealAt(distance: number, elapsedMs: number, maxRadius: number): number;
/** Pulse strength: 0 → 1 → 0 over PULSE_MS, 0 outside it. */
export function pulseEnvelope(elapsedMs: number): number;
/** How long an animation runs: 0 when reduced motion is on. */
export function animationMs(kind: "ping" | "pulse", reducedMotion: boolean): number;

Acceptance criteria
- [ ] Ping plays once on first appearance and on PCA/UMAP switch, then stops. With ?fps=1 the counter drops back to 0 fps when idle.
- [ ] Pulse plays as each model finishes while the cloud is open (train again with the cloud open).
- [ ] Full-screen view: hover, click-a-row, legend toggles, boundaries and the test-row star all still work; Esc and Close exit; the page scroll position is kept.
- [ ] "PCA view (used for boundaries)" and "UMAP view (display only)" stay visible in both layouts.
- [ ] Reduced motion (DevTools → Rendering) gives no animation.
- [ ] ?nowebgl=1 still shows the 2D fallback with no full-screen button.
- [ ] On the builder's laptop (Iris Xe), the ping holds about 30 fps or better on the Breast Cancer sample.
- [ ] Tour runs end to end; tsc, lint, tests and build pass.

Out of scope
New store fields beyond what the pulse needs, sound, command palette, post-processing (bloom, depth of field), changes to Python or the worker protocol, the README GIFs (re-record after merging).

Verification
npm test; npm run lint; npm run build; npm run dev, then load each sample, run checks, open Explore, switch views, train again with the cloud open, try full-screen, take the tour. Repeat with ?fps=1, then ?nowebgl=1, then reduced motion on.

Report back
Files changed, measured fps during the ping (and on what machine), anything you could not verify, and any deviation from SPEC.md.
```
