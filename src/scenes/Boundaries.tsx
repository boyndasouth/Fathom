// M5: a trained model's decision regions inside the PCA view, plus glowing halos on the rows it
// gets wrong. The grid comes from python/fathom/boundary.py (an approximation: the model is asked
// about points of a 3D squeeze of the data), so the UI always says how faithful the picture is.
//
// Rendering budget (Iris Xe): one InstancedMesh of cubes that draws only the cells in use (boundary
// cells in "Boundary" mode, every cell of a 20³ grid in "Regions" mode), and one InstancedMesh of
// halos. Frames are drawn on demand; a model switch calls invalidate() only while it blends.
//
// M10b, regression: the same cells draw a prediction surface ("Bands": cells where the predicted band
// changes; "Regions": every cell coloured by its predicted value), built by boundary.ts regCellGrid, and
// the halos mark the largest errors instead of wrong rows.
import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import {
  agreementNote,
  APPROX_NOTE,
  CELL_FILL,
  cellAlphas,
  cellLayout,
  easeInOutCubic,
  lowAgreementNote,
  regAgreementNote,
  TRANSITION_MS,
  type BoundaryMode,
  type CellGrid,
  type CellLayout,
} from "../data/boundary";
import { gridFor, type BoundaryControlsState } from "./useBoundaries";
import Explainer from "../ui/Explainer";
import InfoTip from "../ui/InfoTip";

// ---------------------------------------------------------------- 3D: boundary cells

const CELL_VERTEX = /* glsl */ `
attribute vec3 aColor;
attribute float aAlpha;
varying vec3 vColor;
varying float vAlpha;
void main() {
  vColor = aColor;
  vAlpha = aAlpha;
  gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
}`;
const CELL_FRAGMENT = /* glsl */ `
varying vec3 vColor;
varying float vAlpha;
void main() {
  if (vAlpha <= 0.003) discard;
  gl_FragColor = vec4(vColor, vAlpha);
  #include <colorspace_fragment>
}`;

/**
 * GPU buffers for one grid size and the colour/alpha blend between two boundaries. A plain class:
 * it owns mutable per-frame state that React never needs to see.
 */
class CellBlender {
  readonly geometry = new THREE.BoxGeometry(1, 1, 1);
  readonly material = new THREE.ShaderMaterial({ vertexShader: CELL_VERTEX, fragmentShader: CELL_FRAGMENT, transparent: true, depthWrite: false });
  private readonly colorAttr: THREE.InstancedBufferAttribute;
  private readonly alphaAttr: THREE.InstancedBufferAttribute;
  /** What is on screen now, per cell (so a new target blends from it, even mid-blend). */
  private readonly cur: { color: Float32Array; alpha: Float32Array };
  private from: { color: Float32Array; alpha: Float32Array } = { color: new Float32Array(0), alpha: new Float32Array(0) };
  private to: { color: Float32Array; alpha: Float32Array } = { color: new Float32Array(0), alpha: new Float32Array(0) };
  /** Cell indices drawn now (in use before or after the blend). */
  private cells: Int32Array = new Int32Array(0);
  private start = 0;
  private running = false;
  private mesh: THREE.InstancedMesh | null = null;
  private layout: CellLayout | null = null;
  private fill = 1;
  readonly total: number;

  constructor(total: number) {
    this.total = total;
    this.colorAttr = new THREE.InstancedBufferAttribute(new Float32Array(total * 3), 3).setUsage(THREE.DynamicDrawUsage);
    this.alphaAttr = new THREE.InstancedBufferAttribute(new Float32Array(total), 1).setUsage(THREE.DynamicDrawUsage);
    this.geometry.setAttribute("aColor", this.colorAttr);
    this.geometry.setAttribute("aAlpha", this.alphaAttr);
    this.cur = { color: new Float32Array(total * 3), alpha: new Float32Array(total) };
  }

  /** Start blending to a new boundary (or mode) from what is on screen now. */
  retarget(mesh: THREE.InstancedMesh, payload: CellGrid, mode: BoundaryMode, colors: readonly string[], layout: CellLayout): void {
    const n = this.total;
    const toAlpha = cellAlphas(payload, mode);
    const palette = colors.map((hex) => new THREE.Color(hex)); // linear; the shader converts for output
    const toColor = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const c = palette[payload.cellClass[i]] ?? palette[0];
      toColor.set([c.r, c.g, c.b], i * 3);
      // A cell that was invisible takes its new colour at once and only fades in.
      if (this.cur.alpha[i] <= 0) this.cur.color.set([c.r, c.g, c.b], i * 3);
    }
    const used: number[] = [];
    for (let i = 0; i < n; i++) if (this.cur.alpha[i] > 0 || toAlpha[i] > 0) used.push(i);
    this.from = { color: this.cur.color.slice(), alpha: this.cur.alpha.slice() };
    this.to = { color: toColor, alpha: toAlpha };
    this.mesh = mesh;
    this.layout = layout;
    this.fill = CELL_FILL[mode];
    this.start = performance.now();
    this.running = true;
    this.place(Int32Array.from(used));
    this.write(0);
  }

  /** Advance the blend; true while it still needs frames. */
  step(now: number): boolean {
    if (!this.running) return false;
    const t = (now - this.start) / TRANSITION_MS;
    this.write(easeInOutCubic(t));
    if (t < 1) return true;
    // Done: keep drawing only the cells still in use.
    this.running = false;
    this.place(this.cells.filter((i) => this.to.alpha[i] > 0));
    this.write(1);
    return false;
  }

  dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }

  private place(cells: Int32Array): void {
    this.cells = cells;
    const mesh = this.mesh;
    const layout = this.layout;
    if (!mesh || !layout) return;
    const m = new THREE.Matrix4();
    const [sx, sy, sz] = layout.size.map((v) => v * this.fill);
    for (let j = 0; j < cells.length; j++) {
      const i = cells[j];
      m.makeScale(sx, sy, sz).setPosition(layout.centers[i * 3], layout.centers[i * 3 + 1], layout.centers[i * 3 + 2]);
      mesh.setMatrixAt(j, m);
    }
    mesh.count = cells.length;
    mesh.instanceMatrix.needsUpdate = true;
  }

  private write(e: number): void {
    const ca = this.colorAttr.array as Float32Array;
    const aa = this.alphaAttr.array as Float32Array;
    const { from, to, cur, cells } = this;
    for (let j = 0; j < cells.length; j++) {
      const i = cells[j];
      for (let k = 0; k < 3; k++) {
        const v = from.color[i * 3 + k] + (to.color[i * 3 + k] - from.color[i * 3 + k]) * e;
        cur.color[i * 3 + k] = v;
        ca[j * 3 + k] = v;
      }
      const a = from.alpha[i] + (to.alpha[i] - from.alpha[i]) * e;
      cur.alpha[i] = a;
      aa[j] = a;
    }
    this.colorAttr.needsUpdate = true;
    this.alphaAttr.needsUpdate = true;
  }
}

/**
 * Translucent cubes coloured by predicted class. Mount it with key={gridSize}: its buffers are sized
 * once; a new payload or mode blends colour and alpha over TRANSITION_MS from what is on screen.
 */
export function BoundaryCells({ payload, mode, classColors, center, scale }: {
  payload: CellGrid;
  mode: BoundaryMode;
  /** Colour of each payload class (same palette as the cloud). */
  classColors: string[];
  center: readonly number[];
  scale: number;
}) {
  const total = payload.gridSize ** 3;
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const [blender] = useState(() => new CellBlender(total));
  useEffect(() => () => blender.dispose(), [blender]);
  const layout = useMemo(() => cellLayout(payload, center, scale), [payload, center, scale]);

  useLayoutEffect(() => {
    if (!ref.current) return;
    blender.retarget(ref.current, payload, mode, classColors, layout);
    invalidate();
  }, [blender, payload, mode, classColors, layout, invalidate]);

  // Frames are requested only while a blend runs (on-demand rendering stays idle otherwise).
  useFrame(() => {
    if (blender.step(performance.now())) invalidate();
  });

  return <instancedMesh ref={ref} args={[blender.geometry, blender.material, blender.total]} frustumCulled={false} renderOrder={2} />;
}

// ---------------------------------------------------------------- 3D: halos on wrong rows

/** A soft additive shell around every drawn point the model gets wrong. */
export function MistakeHalos({ positions, wrong, radius }: { positions: Float32Array; wrong: Int32Array; radius: number }) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const capacity = Math.max(1, positions.length / 3);
  const geometry = useMemo(() => new THREE.IcosahedronGeometry(1, 1), []);
  const material = useMemo(
    () =>
      new THREE.MeshBasicMaterial({
        color: "#ffffff",
        transparent: true,
        opacity: 0.22,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    [],
  );
  useLayoutEffect(
    () => () => {
      geometry.dispose();
      material.dispose();
    },
    [geometry, material],
  );
  useLayoutEffect(() => {
    const mesh = ref.current;
    if (!mesh) return;
    const m = new THREE.Matrix4();
    const r = radius * 2.1;
    for (let j = 0; j < wrong.length; j++) {
      const i = wrong[j];
      m.makeScale(r, r, r).setPosition(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
      mesh.setMatrixAt(j, m);
    }
    mesh.count = wrong.length;
    mesh.instanceMatrix.needsUpdate = true;
    invalidate();
  }, [positions, wrong, radius, invalidate]);
  return <instancedMesh key={capacity} ref={ref} args={[geometry, material, capacity]} frustumCulled={false} renderOrder={1} />;
}

// ---------------------------------------------------------------- DOM: controls and notes

/** After SLOW_AFTER_MS, a progress line with the elapsed time (Python sends no progress for a boundary). */
const SLOW_AFTER_MS = 2000;
function SlowProgress({ label }: { label: string }) {
  const [t0] = useState(() => performance.now());
  const [now, setNow] = useState(t0);
  useEffect(() => {
    const id = setInterval(() => setNow(performance.now()), 250);
    return () => clearInterval(id);
  }, []);
  const ms = now - t0;
  if (ms < SLOW_AFTER_MS) return null;
  return (
    <p className="boundary-slow" role="status">
      <progress /> Still working: {(ms / 1000).toFixed(0)} s.{" "}
      {/nearest/i.test(label) ? "Nearest neighbours is slow in the browser on large data (about 20 s on 20,000 rows)." : "Large data takes longer."}
    </p>
  );
}

const fmt = (n: number) => n.toLocaleString("en-US");

/** The Model menu, shared by the "Model's boundaries" and "Mistakes" tabs. */
export function ModelPicker({ b }: { b: BoundaryControlsState }) {
  return (
    <label>
      Model{" "}
      <select value={b.modelId ?? ""} disabled={b.blocked !== null || b.models.length === 0} onChange={(e) => b.pick(e.target.value)}>
        {b.models.map((m, i) => (
          <option key={m.modelId} value={m.modelId}>
            {i + 1}. {m.label}
          </option>
        ))}
      </select>
    </label>
  );
}

/** How far the 3D picture agrees with the real model. Shown wherever the boundaries are drawn, full screen too. */
export function Agreement({ active }: { active: BoundaryControlsState["active"] }) {
  if (!active) return null;
  const low = lowAgreementNote(active.agreement);
  return (
    <>
      <p className="hint agreement">
        <strong>{active.task === "regression" ? regAgreementNote(active.agreement, active.meanAbsDiff) : agreementNote(active.agreement)}.</strong>
      </p>
      {low && <p className="hint low-agreement">{low}</p>}
    </>
  );
}

export function BoundaryProgress({ b }: { b: BoundaryControlsState }) {
  const g = gridFor(b.mode, b.fine);
  return (
    <>
      {b.loading && (
        <p className="busy" role="status">
          Asking {b.loading} about {fmt(g ** 3)} grid points…
        </p>
      )}
      {b.loading && <SlowProgress key={b.loading + g} label={b.loading} />}
      {b.error && <p className="error">Couldn't draw the boundary: {b.error}</p>}
    </>
  );
}

/** The Mistakes tab's side panel: which model, and its mistakes as glowing dots. */
export function MistakeControls({ b, unavailable, regression, wrongCount, points }: {
  b: BoundaryControlsState;
  unavailable: string | null;
  regression: boolean;
  wrongCount: number;
  points: number;
}) {
  const disabled = b.blocked !== null;
  return (
    <div className="mistake-controls">
      <ModelPicker b={b} />
      {b.blocked && <p className="hint">{b.blocked}</p>}
      {unavailable === null && (
        <>
          <label>
            <input type="checkbox" checked={b.on && !disabled} disabled={disabled} onChange={(e) => b.setOn(e.target.checked)} />{" "}
            {regression ? "Mark its largest errors in the 3D view" : "Mark its mistakes in the 3D view"}
          </label>
          <label>
            <input type="checkbox" checked={b.onlyMistakes} disabled={disabled || !b.active} onChange={(e) => b.setOnlyMistakes(e.target.checked)} />{" "}
            {regression ? "Show only the largest errors" : "Show only mistakes"}
          </label>
          {b.active && (
            <p className="hint">
              {fmt(wrongCount)} of {fmt(points)} shown rows glow. Click one to see why.
            </p>
          )}
          <BoundaryProgress b={b} />
        </>
      )}
    </div>
  );
}

export function BoundaryControls({ b, unavailable, wrongCount, points, regression = false }: {
  b: BoundaryControlsState;
  /** Why boundaries can't be drawn here, or null. */
  unavailable: string | null;
  wrongCount: number;
  points: number;
  /** M10b: a number target, so a prediction surface instead of decision boundaries. */
  regression?: boolean;
}) {
  const what = regression ? "Prediction surface" : "Decision boundaries";
  if (unavailable !== null) {
    return (
      <div className="boundary-controls">
        <p className="hint">
          <strong>{what}:</strong> {unavailable}
        </p>
      </div>
    );
  }
  const disabled = b.blocked !== null;
  const g = gridFor(b.mode, b.fine);
  const active = b.active;
  return (
    <div className="boundary-controls">
      <Explainer scene="boundaries" />
      <div className="boundary-row">
        <label>
          <input type="checkbox" checked={b.on && !disabled} disabled={disabled} onChange={(e) => b.setOn(e.target.checked)} />{" "}
          {regression ? "Show the prediction surface" : "Show decision boundaries"}
        </label>
        <ModelPicker b={b} />
        <span className="view-toggle" role="radiogroup" aria-label="Boundary style">
          {(
            [
              ["boundary", regression ? "Bands" : "Boundary"],
              ["regions", "Regions"],
            ] as const
          ).map(([m, label]) => (
            <button
              key={m}
              type="button"
              role="radio"
              aria-checked={b.mode === m}
              className={b.mode === m ? "view-on" : undefined}
              disabled={disabled}
              onClick={() => b.setMode(m)}
            >
              {label}
            </button>
          ))}
        </span>
        <label>
          <input type="checkbox" checked={b.fine && b.mode === "boundary"} disabled={disabled || b.mode === "regions"} onChange={(e) => b.setFine(e.target.checked)} />{" "}
          Finer grid (32 × 32 × 32)
        </label>
        <InfoTip label="About the finer grid">
          More, smaller cubes; slower to work out. Regions mode draws every cell, so it always uses the normal grid (20 × 20 × 20).
        </InfoTip>
        <label>
          <input type="checkbox" checked={b.onlyMistakes} disabled={disabled || !active} onChange={(e) => b.setOnlyMistakes(e.target.checked)} />{" "}
          {regression ? "Show only the largest errors" : "Show only mistakes"}
        </label>
      </div>
      {b.blocked && <p className="hint">{b.blocked}</p>}
      <p className="hint boundary-note">
        <strong>{APPROX_NOTE}.</strong>{" "}
        {!active && "Fathom asks the model about points on a grid in this view, then maps them back to your columns."}
      </p>
      <Agreement active={active} />
      {active && (
        <p className="hint">
          {active.task === "regression"
            ? b.mode === "boundary"
              ? "The model's predictions are cut into 6 bands at the training rows' sixths (each band holds a sixth of the training rows). Coloured cubes mark where the prediction moves from one band to the next, in the colour of the band's middle value."
              : "Each faint cube is coloured by the value the model would predict there, on the same colour scale as the dots."
            : b.mode === "boundary"
              ? "Coloured cubes mark where the model switches from one class to another; stronger colour means the model is surer."
              : "Each faint cube is coloured by the class the model would predict there."}{" "}
          {active.task === "regression"
            ? `Glowing dots are the shown rows with the largest errors (the worst 10%, using the whole row): ${fmt(wrongCount)} of ${fmt(points)}.`
            : `Glowing dots are rows it gets wrong: ${fmt(wrongCount)} of ${fmt(points)} shown rows.`}{" "}
          The grid has {fmt(g ** 3)} cells; it took {(active.ms / 1000).toFixed(1)} s.
        </p>
      )}
      <BoundaryProgress b={b} />
    </div>
  );
}
