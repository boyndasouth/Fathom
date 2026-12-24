// M4: the user's own rows as an explorable 3D point cloud.
// One InstancedMesh, rendered on demand (no frames unless the view changes), dpr capped at 1.5.
// Picking is done in screen space on pointer events only (throttled to ~30 Hz), never per frame.
// M9b: a sonar ping reveals the points, a pulse marks each finished model (Sonar.tsx), and the stage
// can open full-screen. Both animations are short and stop; then the scene draws only on change.
// M10b: a number target colours the points on a viridis scale (clipped at the 2nd–98th percentile), with a
// colour bar and a range filter instead of the class legend; the surface and the largest errors replace the
// decision boundaries and the wrong rows.
import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Component, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react";
import * as THREE from "three";
import {
  CLIP_NOTE,
  cloudCheckCode,
  colorBarGradient,
  colorScale,
  groupClasses,
  normalizeToUnitCube,
  pcAxisLabel,
  pickNearest,
  rangeMask,
  rangeNote,
  rowForInstance,
  samplingNote,
  throttle,
  umapCapNote,
  valueLabels,
  type ClassGroup,
} from "../data/cloud";
import { APPROX_NOTE, errorSentence, largestErrors, regCellGrid } from "../data/boundary";
import { fmtAmount } from "../data/leaderboard";
import { devNoWebgl, devShowFps } from "../data/devFlags";
import { joinText, NO_WEBGL } from "../ui/errorText";
import { mistakeList, neighbourPoints, pointFor, regMistakeList, rowIndexMap } from "../data/errors";
import { pythonBusy, useStore } from "../state/store";
import { maxDistance } from "../data/sonar";
import ErrorPanel, { RegErrorPanel } from "../ui/ErrorPanel";
import EngineNote from "../ui/EngineNote";
import Explainer from "../ui/Explainer";
import { cloudHint, shownTab, tabLabel, useExploreTab } from "../ui/exploreState";
import ExploreTabs from "../ui/ExploreTabs";
import InfoTip from "../ui/InfoTip";
import RunDetails from "../ui/RunDetails";
import { useTour } from "../ui/tourState";
import Sonar from "./Sonar";
import { createSonarUniforms, withSonar, type SonarUniforms } from "./sonarShader";
import TourCamera from "./TourCamera";
import type { AnyProjectPayload, CellValue, ErrorSummary, RegErrorSummary, RegProjectPayload } from "../worker/protocol";
import { Agreement, BoundaryCells, BoundaryControls, MistakeControls, MistakeHalos } from "./Boundaries";
import { NeighbourLinks } from "./ErrorExplorer";
import { TestRowStar } from "./TestRowStar";
import { useErrorExplorer } from "./useErrorExplorer";
import { useBoundaries } from "./useBoundaries";

export type CloudView = "pca" | "umap";

export type UmapState =
  | { kind: "idle" }
  | { kind: "running"; stage: string; pct: number }
  | { kind: "done"; coords: Float32Array; n: number; ms: number }
  | { kind: "error"; message: string };

export interface DataCloudProps {
  /** PCA projection: also the source of labels (or target values), splits, row ids and original values. */
  pca: AnyProjectPayload;
  umap: UmapState;
  view: CloudView;
  onView(view: CloudView): void;
  /** Why UMAP can't start right now (e.g. training is running), or null. */
  umapBlocked: string | null;
}

const VIEW_LABEL: Record<CloudView, string> = {
  pca: "PCA view (used for boundaries)",
  umap: "UMAP view (display only)",
};
const VIEW_INFO =
  "PCA view squeezes your columns down to the three directions in which the rows differ most, so its axes and " +
  "distances mean something, and later scenes draw model boundaries in this view. UMAP view arranges points so " +
  "that similar rows end up close together, which often shows groups more clearly, but its axes and the " +
  "distances between groups mean nothing.";
const CANVAS_HEIGHT = 560;
const HOVER_MS = 33; // ~30 Hz
const CLICK_SLOP_PX = 5;

function hasWebGL(): boolean {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") ?? c.getContext("webgl"));
  } catch {
    return false;
  }
}

/** Point radius in unit-cube space: smaller as the cloud gets denser. */
const pointRadius = (n: number) => Math.max(0.004, Math.min(0.015, 0.2 / Math.cbrt(Math.max(n, 1))));

interface Hover {
  index: number;
  x: number;
  y: number;
  /** The positions the point was picked on: a hover from another view or layout is stale. */
  source: Float32Array;
}

// ---------------------------------------------------------------- 3D parts (inside <Canvas>)

function Points({ positions, count, colors, visible, radius, sonar }: {
  positions: Float32Array;
  count: number;
  colors: THREE.Color[];
  visible: Uint8Array;
  radius: number;
  sonar: SonarUniforms;
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const geometry = useMemo(() => new THREE.IcosahedronGeometry(1, 0), []);
  useEffect(() => () => geometry.dispose(), [geometry]);
  const material = useMemo(() => withSonar(new THREE.MeshLambertMaterial(), sonar), [sonar]);
  useEffect(() => () => material.dispose(), [material]);

  useLayoutEffect(() => {
    const mesh = ref.current;
    if (!mesh) return;
    const m = new THREE.Matrix4();
    for (let i = 0; i < count; i++) {
      const r = visible[i] ? radius : 0;
      m.makeScale(r, r, r).setPosition(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
      mesh.setMatrixAt(i, m);
    }
    mesh.instanceMatrix.needsUpdate = true;
    invalidate();
  }, [positions, count, visible, radius, invalidate]);

  useLayoutEffect(() => {
    const mesh = ref.current;
    if (!mesh) return;
    for (let i = 0; i < count; i++) mesh.setColorAt(i, colors[i]);
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    invalidate();
  }, [colors, count, invalidate]);

  return (
    <instancedMesh ref={ref} args={[geometry, material, count]} frustumCulled={false} />
  );
}

function Marker({ positions, index, radius, color }: { positions: Float32Array; index: number | null; radius: number; color: string }) {
  if (index === null) return null;
  return (
    <mesh position={[positions[index * 3], positions[index * 3 + 1], positions[index * 3 + 2]]} scale={radius * 2.4}>
      <icosahedronGeometry args={[1, 1]} />
      <meshBasicMaterial color={color} wireframe />
    </mesh>
  );
}

const AXIS_ENDS = [new THREE.Vector3(0.62, 0, 0), new THREE.Vector3(0, 0.62, 0), new THREE.Vector3(0, 0, 0.62)];

/**
 * Axis lines through the centre. The labels are plain DOM elements (outside the canvas) moved to
 * the projected axis ends on each drawn frame; nothing runs while the view is still.
 */
function Axes({ labelRefs }: { labelRefs: RefObject<(HTMLSpanElement | null)[]> }) {
  const geometry = useMemo(() => {
    const L = 0.55;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute([-L, 0, 0, L, 0, 0, 0, -L, 0, 0, L, 0, 0, 0, -L, 0, 0, L], 3));
    return g;
  }, []);
  useEffect(() => () => geometry.dispose(), [geometry]);
  const v = useMemo(() => new THREE.Vector3(), []);
  useFrame(({ camera, size }) => {
    AXIS_ENDS.forEach((end, i) => {
      const el = labelRefs.current[i];
      if (!el) return;
      v.copy(end).project(camera);
      const behind = v.z > 1;
      el.style.display = behind ? "none" : "";
      el.style.transform = `translate(-50%, -50%) translate(${((v.x + 1) / 2) * size.width}px, ${((1 - v.y) / 2) * size.height}px)`;
    });
  });
  return (
    <lineSegments geometry={geometry}>
      <lineBasicMaterial color="#7a8394" />
    </lineSegments>
  );
}

/** Screen-space picking on pointer events. Hover is throttled; a click that didn't drag pins. */
function Picker({ positions, visible, onHover, onPick }: {
  positions: Float32Array;
  visible: Uint8Array;
  onHover(h: Hover | null): void;
  onPick(index: number | null): void;
}) {
  const camera = useThree((s) => s.camera);
  const gl = useThree((s) => s.gl);
  useEffect(() => {
    const el = gl.domElement;
    const vp = new THREE.Matrix4();
    const pick = (ev: PointerEvent): Hover => {
      const rect = el.getBoundingClientRect();
      vp.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const index = pickNearest(positions, (i) => visible[i] === 1, vp.elements, rect.width, rect.height, x, y);
      return { index, x, y, source: positions };
    };
    const move = throttle((ev: PointerEvent) => {
      if (ev.buttons !== 0) return onHover(null); // orbiting: no tooltip
      const h = pick(ev);
      onHover(h.index < 0 ? null : h);
    }, HOVER_MS);
    let down: { x: number; y: number } | null = null;
    const onDown = (ev: PointerEvent) => (down = { x: ev.clientX, y: ev.clientY });
    const onUp = (ev: PointerEvent) => {
      if (!down) return;
      const moved = Math.hypot(ev.clientX - down.x, ev.clientY - down.y);
      down = null;
      if (moved > CLICK_SLOP_PX) return;
      const h = pick(ev);
      onPick(h.index < 0 ? null : h.index);
    };
    const onLeave = () => {
      move.cancel();
      onHover(null);
    };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerdown", onDown);
    el.addEventListener("pointerup", onUp);
    el.addEventListener("pointerleave", onLeave);
    return () => {
      move.cancel();
      el.removeEventListener("pointermove", move);
      el.removeEventListener("pointerdown", onDown);
      el.removeEventListener("pointerup", onUp);
      el.removeEventListener("pointerleave", onLeave);
    };
  }, [camera, gl, positions, visible, onHover, onPick]);
  return null;
}

/** Dev-only (?fps=1): frames actually drawn per second. 0 while idle is expected (on-demand rendering). */
function FpsCounter({ target }: { target: RefObject<HTMLSpanElement | null> }) {
  const frames = useRef(0);
  useFrame(() => {
    frames.current++;
  });
  useEffect(() => {
    let last = performance.now();
    const t = setInterval(() => {
      const now = performance.now();
      const fps = (frames.current * 1000) / (now - last);
      frames.current = 0;
      last = now;
      if (target.current) target.current.textContent = `${fps.toFixed(0)} fps`;
    }, 500);
    return () => clearInterval(t);
  }, [target]);
  return null;
}

// ---------------------------------------------------------------- 2D fallback (no WebGL)

function FlatScatter({ positions, count, colors, visible, onHover, onPick, hover, pinned }: {
  positions: Float32Array;
  count: number;
  colors: string[];
  visible: Uint8Array;
  onHover(h: Hover | null): void;
  onPick(index: number | null): void;
  hover: number | null;
  pinned: number | null;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(800);
  const height = CANVAS_HEIGHT;

  useEffect(() => {
    const el = ref.current?.parentElement;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  // Uniform scale (PC1 and PC2 keep their true relative spread), centred, with a margin.
  const toScreen = useMemo(() => {
    const k = Math.min(width, height) * 0.8;
    return (i: number): [number, number] => [width / 2 + positions[i * 3] * k, height / 2 - positions[i * 3 + 1] * k];
  }, [positions, width, height]);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height); // the stage's own background (index.css) shows through
    ctx.strokeStyle = "#7a8394";
    ctx.beginPath();
    ctx.moveTo(20, height / 2);
    ctx.lineTo(width - 20, height / 2);
    ctx.moveTo(width / 2, 20);
    ctx.lineTo(width / 2, height - 20);
    ctx.stroke();
    for (let i = 0; i < count; i++) {
      if (!visible[i]) continue;
      const [x, y] = toScreen(i);
      ctx.fillStyle = colors[i];
      ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
    }
    for (const [idx, color] of [[hover, "#ffffff"], [pinned, "#ffffff"]] as const) {
      if (idx === null) continue;
      const [x, y] = toScreen(idx);
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, 6, 0, Math.PI * 2);
      ctx.stroke();
    }
  }, [count, colors, visible, toScreen, width, height, hover, pinned]);

  const nearest = useCallback(
    (x: number, y: number): number => {
      let best = -1;
      let bestD = 8 * 8;
      for (let i = 0; i < count; i++) {
        if (!visible[i]) continue;
        const [sx, sy] = toScreen(i);
        const d = (sx - x) ** 2 + (sy - y) ** 2;
        if (d < bestD) {
          best = i;
          bestD = d;
        }
      }
      return best;
    },
    [count, visible, toScreen],
  );

  const move = useMemo(
    () =>
      throttle((x: number, y: number) => {
        const i = nearest(x, y);
        onHover(i < 0 ? null : { index: i, x, y, source: positions });
      }, HOVER_MS),
    [nearest, onHover, positions],
  );
  useEffect(() => () => move.cancel(), [move]);

  const local = (e: React.PointerEvent | React.MouseEvent) => {
    const r = e.currentTarget.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top] as const;
  };
  return (
    <canvas
      ref={ref}
      style={{ width: "100%", height }}
      onPointerMove={(e) => move(...local(e))}
      onPointerLeave={() => {
        move.cancel();
        onHover(null);
      }}
      onClick={(e) => {
        const i = nearest(...local(e));
        onPick(i < 0 ? null : i);
      }}
    />
  );
}

class SceneBoundary extends Component<{ fallback: (message: string) => ReactNode; children: ReactNode }, { error: string | null }> {
  state = { error: null as string | null };
  static getDerivedStateFromError(err: unknown) {
    return { error: err instanceof Error ? err.message : String(err) };
  }
  render() {
    return this.state.error === null ? this.props.children : this.props.fallback(this.state.error);
  }
}

// ---------------------------------------------------------------- overlays

function Legend({ groups, hidden, onToggle, total, shown, yourRow }: {
  groups: ClassGroup[];
  hidden: Set<string>;
  onToggle(name: string): void;
  total: number;
  /** Points drawn now (fewer than total when classes are hidden or only mistakes are shown). */
  shown: number;
  /** M7a: the test-a-row star, when there is one. */
  yourRow: { color: string; predicted: string; where: string } | null;
}) {
  return (
    <div className="cloud-legend" aria-label="Classes">
      <ul>
        {groups.map((g) => {
          const off = hidden.has(g.name);
          return (
            <li key={g.name}>
              <button
                type="button"
                className={off ? "legend-off" : undefined}
                aria-pressed={!off}
                title={(off ? "Show" : "Hide") + (g.members.length > 1 ? ` ${g.members.length} smaller classes` : ` “${g.name}”`)}
                onClick={() => onToggle(g.name)}
              >
                <span className="swatch" style={{ background: g.color }} />
                <span className="legend-name">{g.name}</span>
                <span className="legend-count">{g.count.toLocaleString("en-US")}</span>
              </button>
            </li>
          );
        })}
        {yourRow && (
          <li className="legend-star">
            <span className="star-swatch" style={{ color: yourRow.color }} aria-hidden="true">
              ★
            </span>
            <span className="legend-name">Your row</span>
            <span className="legend-count">predicted {yourRow.predicted}</span>
            <InfoTip label="About your row">The row you entered in “Test a row” ({yourRow.where}).</InfoTip>
          </li>
        )}
      </ul>
      <div className="legend-total">
        {shown < total ? `${shown.toLocaleString("en-US")} of ${total.toLocaleString("en-US")} points shown` : `${total.toLocaleString("en-US")} points`} · click a
        class to hide or show it
      </div>
    </div>
  );
}

/** M10b: the regression legend: a colour bar in target units, the clipping note and a range filter. */
function ColorBar({ reg, range, onRange, total, shown, yourRow }: {
  reg: RegProjectPayload;
  /** [from, to] in target units, or null for every value. */
  range: [number, number] | null;
  onRange(r: [number, number] | null): void;
  total: number;
  shown: number;
  yourRow: { color: string; predicted: string; where: string } | null;
}) {
  const st = reg.targetStats;
  const span = st.max - st.min;
  const step = span > 0 ? span / 200 : 1;
  const [from, to] = range ?? [st.min, st.max];
  const set = (f: number, t: number) => onRange(f <= st.min && t >= st.max ? null : [Math.min(f, t), Math.max(f, t)]);
  return (
    <div className="cloud-legend cloud-colorbar" aria-label={`Colour scale for ${reg.targetName}`}>
      <div className="colorbar-title">
        {reg.targetName} <span className="hint">(colour)</span>
      </div>
      <div className="colorbar" style={{ background: colorBarGradient() }} role="img" aria-label={`Low ${reg.targetName} values are dark blue, high values are yellow`} />
      <div className="colorbar-ticks">
        <span>min {fmtAmount(st.min)}</span>
        <span>median {fmtAmount(st.median)}</span>
        <span>max {fmtAmount(st.max)}</span>
      </div>
      <p className="hint colorbar-clip">
        {CLIP_NOTE} ({fmtAmount(st.p2)} to {fmtAmount(st.p98)}): rows beyond those take the end colours.
      </p>
      <fieldset className="range-filter" disabled={span <= 0}>
        <legend>
          Show values from <strong>{fmtAmount(from)}</strong> to <strong>{fmtAmount(to)}</strong>
        </legend>
        <label>
          <span className="hint">from</span>
          <input type="range" min={st.min} max={st.max} step={step} value={from} aria-label={`Lowest ${reg.targetName} shown`} onChange={(e) => set(Number(e.target.value), to)} />
        </label>
        <label>
          <span className="hint">to</span>
          <input type="range" min={st.min} max={st.max} step={step} value={to} aria-label={`Highest ${reg.targetName} shown`} onChange={(e) => set(from, Number(e.target.value))} />
        </label>
        {range && (
          <button type="button" className="link" onClick={() => onRange(null)}>
            Show all values
          </button>
        )}
      </fieldset>
      {yourRow && (
        <p className="legend-star">
          <span className="star-swatch" style={{ color: yourRow.color }} aria-hidden="true">
            ★
          </span>{" "}
          Your row: predicted {yourRow.predicted}{" "}
          <InfoTip label="About your row">The row you entered in “Test a row” ({yourRow.where}).</InfoTip>
        </p>
      )}
      <div className="legend-total">{rangeNote(shown, total)}</div>
    </div>
  );
}

function RowPanel({ pca, index, color, label, prediction, onClose }: {
  pca: AnyProjectPayload;
  index: number;
  color: string;
  /** The row's class, or for regression "target = value". */
  label: string;
  prediction: { line: string; wrong: boolean; model: string } | null;
  onClose(): void;
}) {
  const target = useStore((s) => s.targetColumn);
  const appSampled = useStore((s) => s.sampled);
  const holdout = pca.split[index] === "holdout";
  return (
    <aside className="cloud-row" aria-label="Selected row">
      <header>
        <strong>Row {pca.rowIds[index].toLocaleString("en-US")}</strong>
        <button type="button" className="close" onClick={onClose} aria-label="Close">
          ×
        </button>
      </header>
      <p className="hint">
        Data row {pca.rowIds[index].toLocaleString("en-US")} of the {appSampled ? "sample Fathom loaded" : "CSV"},
        counting from 1 (the header row is not counted).
      </p>
      <p>
        <span className="swatch" style={{ background: color }} /> {label}
      </p>
      {prediction && (
        <p className={prediction.wrong ? "row-pred row-pred-wrong" : "row-pred"}>
          <strong>{prediction.line}</strong>
          <span className="hint"> · {prediction.model}, using the whole row (not the 3D squeeze)</span>
        </p>
      )}
      <p className={holdout ? "split split-holdout" : "split"}>
        {holdout ? (
          <>
            Test rows, kept aside. <strong>Not used for training.</strong>
          </>
        ) : (
          <>Training rows (models learn from these).</>
        )}
      </p>
      <table className="columns">
        <tbody>
          {Object.entries(pca.rows).map(([col, values]) => {
            const v = values[index];
            return (
              <tr key={col} className={col === target ? "is-target" : undefined}>
                <th scope="row">{col}</th>
                <td>{v === null ? <span className="hint">(missing)</span> : String(v)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </aside>
  );
}

// ---------------------------------------------------------------- the scene

export default function DataCloud({ pca, umap, view: pickedView, onView, umapBlocked }: DataCloudProps) {
  const seed = useStore((s) => s.seed);
  const file = useStore((s) => s.file);
  const appSampled = useStore((s) => s.sampled);
  const [webgl] = useState(() => !devNoWebgl() && hasWebGL());
  const [showFps] = useState(devShowFps);
  const fpsRef = useRef<HTMLSpanElement>(null);
  const axisLabelRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const [hidden, setHidden] = useState<Set<string>>(() => new Set());
  const [hover, setHover] = useState<Hover | null>(null);
  const [pinned, setPinned] = useState<number | null>(null);
  const [full, setFull] = useState(false);
  const fullBtnRef = useRef<HTMLButtonElement>(null);
  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const sonar = useMemo(() => createSonarUniforms(), []);

  // M13b: three tabs around one canvas. The model tabs always use the PCA view (UMAP can't be reversed), and
  // the canvas stays mounted: only its layers and the panel beside it change.
  const b = useBoundaries(pca);
  const training = useStore(pythonBusy);
  const tabState = { trained: b.models.length > 0, training };
  const chosenTab = useExploreTab((s) => s.tab);
  const setTab = useExploreTab((s) => s.setTab);
  const tab = shownTab(chosenTab, tabState);
  const view: CloudView = tab === "data" ? pickedView : "pca";

  const active: CloudView = webgl && view === "umap" && umap.kind === "done" ? "umap" : "pca";
  const count = active === "umap" && umap.kind === "done" ? umap.n : pca.n;
  const raw = active === "umap" && umap.kind === "done" ? umap.coords : pca.values;
  const { positions, center, scale } = useMemo(() => normalizeToUnitCube(raw, count), [raw, count]);

  // M10b: a regression cloud (number target) or a classification one.
  const reg = pca.task === "regression" ? pca : null;
  const cls = pca.task === "regression" ? null : pca;
  const labels = useMemo(() => (pca.task === "regression" ? valueLabels(pca.target, pca.n) : pca.labels), [pca]);
  const valueScale = useMemo(() => (reg ? colorScale(reg.targetStats) : null), [reg]);
  const [range, setRange] = useState<[number, number] | null>(null);

  const { groups, groupOf } = useMemo(() => groupClasses(cls ? cls.labels.slice(0, count) : []), [cls, count]);
  const hexColors = useMemo(
    () => (reg && valueScale ? Array.from(reg.target.subarray(0, count), (v) => valueScale.color(v)) : Array.from(groupOf, (g) => groups[g].color)),
    [reg, valueScale, count, groups, groupOf],
  );
  const colors = useMemo(() => {
    const cache = new Map<string, THREE.Color>();
    return hexColors.map((h) => {
      let c = cache.get(h);
      if (!c) cache.set(h, (c = new THREE.Color(h)));
      return c;
    });
  }, [hexColors]);

  // Decision boundaries (M5) or the regression surface (M10b): only in the 3D PCA view.
  const boundaryOff = !webgl ? `${reg ? "The prediction surface needs" : "Boundaries need"} 3D drawing (WebGL), which isn't available here.` : null;
  // "Your data" shows the rows alone; the other tabs add what the model says about them.
  const shownSurface = boundaryOff === null && tab !== "data" ? b.active : null;
  const pred = shownSurface && shownSurface.task !== "regression" ? shownSurface : null;
  const regPred = shownSurface && shownSurface.task === "regression" ? shownSurface : null;
  const onlyMistakes = shownSurface !== null && b.onlyMistakes;
  // Regression: the range filter decides what is shown; the largest errors are picked among those rows.
  const inRange = useMemo(
    () => (reg ? (range ? rangeMask(reg.target, range[0], range[1], count) : new Uint8Array(count).fill(1)) : null),
    [reg, range, count],
  );
  const largest = useMemo(() => (regPred && inRange ? largestErrors(regPred.pointError.subarray(0, count), inRange) : new Int32Array(0)), [regPred, inRange, count]);
  const largestSet = useMemo(() => new Set(largest), [largest]);
  const visible = useMemo(() => {
    if (inRange) {
      if (!onlyMistakes) return inRange;
      const v = new Uint8Array(count);
      largest.forEach((i) => (v[i] = 1));
      return v;
    }
    return Uint8Array.from(groupOf, (g, i) => (hidden.has(groups[g].name) || (onlyMistakes && pred!.pointCorrect[i] === 1) ? 0 : 1));
  }, [inRange, onlyMistakes, largest, count, groups, groupOf, hidden, pred]);
  const wrong = useMemo(() => {
    if (regPred) return largest;
    if (!pred) return new Int32Array(0);
    const out: number[] = [];
    for (let i = 0; i < count; i++) if (visible[i] && pred.pointCorrect[i] === 0) out.push(i);
    return Int32Array.from(out);
  }, [regPred, largest, pred, visible, count]);
  const regGrid = useMemo(() => (regPred && valueScale ? regCellGrid(regPred, b.mode, valueScale) : null), [regPred, b.mode, valueScale]);
  const classColors = useMemo(() => {
    const byClass = new Map<string, string>();
    groups.forEach((g) => g.members.forEach((m) => byClass.set(m, g.color)));
    return pred ? pred.classes.map((c) => byClass.get(c) ?? "#BBBBBB") : [];
  }, [groups, pred]);
  const shownCount = useMemo(() => {
    let n = 0;
    for (let i = 0; i < count; i++) n += visible[i];
    return n;
  }, [visible, count]);
  const modelLabel = b.models.find((m) => m.modelId === shownSurface?.modelId)?.label ?? "";
  const radius = pointRadius(count);
  const cloudRadius = useMemo(() => maxDistance(positions, count), [positions, count]);

  // M9b: one pulse each time a model finishes training while the cloud is open.
  const finished = useStore((s) => (s.search.kind === "running" ? s.search.partials.length : -1));
  const [pulseKey, setPulseKey] = useState(0);
  const lastFinished = useRef(finished);
  useEffect(() => {
    if (finished > 0 && finished > lastFinished.current) setPulseKey((k) => k + 1);
    lastFinished.current = finished;
  }, [finished]);

  // M9b: full-screen view. Esc or Close exits; starting the tour exits; page scroll is locked meanwhile
  // (the page keeps its scroll position); focus moves to Close and back to the button afterwards.
  useEffect(() => {
    if (!full) return;
    const html = document.documentElement;
    const prevOverflow = html.style.overflow;
    html.style.overflow = "hidden";
    closeBtnRef.current?.focus({ preventScroll: true });
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFull(false);
    };
    window.addEventListener("keydown", onKey);
    const unsubscribe = useTour.subscribe((t) => {
      if (t.open) setFull(false);
    });
    return () => {
      html.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKey);
      unsubscribe();
    };
  }, [full]);
  // Back from full screen: focus the button that opened it (it is only on the page again now).
  const wasFull = useRef(false);
  useEffect(() => {
    if (wasFull.current && !full) fullBtnRef.current?.focus({ preventScroll: true });
    wasFull.current = full;
  }, [full]);

  const onHover = useCallback((h: Hover | null) => setHover(h), []);
  // Error explorer (M6a): a click on a glowing point (a row the boundary's model gets wrong) explains it.
  const ex = useErrorExplorer();
  const where = useMemo(() => rowIndexMap(pca.rowIds), [pca.rowIds]);
  const valuesOf = useCallback(
    (i: number): Record<string, CellValue> => Object.fromEntries(Object.entries(pca.rows).map(([c, col]) => [c, col[i]])),
    [pca.rows],
  );
  const exModel = b.models.find((m) => m.modelId === b.modelId);
  const exPoints = pred && pred.modelId === b.modelId ? pred : null;
  const exRegPoints = regPred && regPred.modelId === b.modelId ? regPred : null;
  const mistakes = useMemo(
    () => (cls ? mistakeList(exModel?.errors as ErrorSummary | undefined, cls, exPoints) : null),
    [cls, exModel, exPoints],
  );
  const regMistakes = useMemo(
    () => (reg ? regMistakeList(exModel?.errors as RegErrorSummary | undefined, reg, exRegPoints) : null),
    [reg, exModel, exRegPoints],
  );
  const exOpen = ex.open;
  const onPick = useCallback(
    (i: number | null) => {
      setPinned(i);
      if (i === null || !shownSurface) return;
      // A click on a glowing point explains it: a wrong row, or (regression) one of the largest errors.
      const glowing = pred ? pred.pointCorrect[i] === 0 : largestSet.has(i);
      if (!glowing) return;
      exOpen({ modelId: shownSurface.modelId, rowId: pca.rowIds[i], index: i, seen: pca.split[i] === "train" }, valuesOf(i));
      setTab("mistakes"); // the explanation is there
    },
    [shownSurface, pred, largestSet, pca.rowIds, pca.split, exOpen, valuesOf, setTab],
  );
  const openMistake = useCallback(
    (m: { rowId: number; index: number | null; seen: boolean }) => {
      if (!b.modelId) return;
      const drawn = m.index !== null && m.index < count ? m.index : null;
      setPinned(drawn);
      exOpen({ modelId: b.modelId, rowId: m.rowId, index: m.index, seen: m.seen }, m.index !== null ? valuesOf(m.index) : undefined);
    },
    [b.modelId, count, exOpen, valuesOf],
  );
  const links = useMemo(() => {
    if (ex.state.kind !== "done" || tab !== "mistakes") return null;
    const p = ex.state.payload;
    return {
      origin: pointFor(p.rowId, p.rowPca, where, positions, count, center, scale),
      targets: neighbourPoints(p.neighbours, where, positions, count, center, scale),
    };
  }, [ex.state, tab, where, positions, count, center, scale]);
  const labelOf = useCallback((id: string) => b.models.find((m) => m.modelId === id)?.label ?? id, [b.models]);
  const toggle = useCallback(
    (name: string) =>
      setHidden((prev) => {
        const next = new Set(prev);
        if (next.has(name)) next.delete(name);
        else next.add(name);
        return next;
      }),
    [],
  );
  // Instance id → row: one helper for the tooltip and the click. A hover picked on other positions
  // (the view changed under a still mouse) or on a point that is now hidden is dropped, not shown stale.
  const pinnedRow = pinned === null ? null : rowForInstance(pinned, pca.rowIds, count);
  const pinnedHere = pinnedRow === null ? null : pinned;
  // M7a: the pinned row prefills the test-a-row form.
  useEffect(() => {
    useStore.getState().setSelectedRow(pinnedHere === null ? null : valuesOf(pinnedHere));
  }, [pinnedHere, valuesOf]);
  useEffect(() => () => useStore.getState().setSelectedRow(null), []);
  const testRow = useStore((s) => s.testRow);
  const starColor = useMemo(() => {
    if (!testRow) return "#ffffff";
    if (valueScale) return testRow.value !== undefined ? valueScale.color(testRow.value) : "#BBBBBB";
    return groups.find((g) => g.members.includes(testRow.predicted))?.color ?? "#BBBBBB";
  }, [groups, valueScale, testRow]);
  const starXyz = useMemo(
    () => (testRow && active === "pca" ? (testRow.rowPca.map((v, a) => (v - center[a]) * scale) as [number, number, number]) : null),
    [testRow, active, center, scale],
  );
  const hoverRow = hover === null || hover.source !== positions ? null : rowForInstance(hover.index, pca.rowIds, count, visible);
  const hoverHere = hoverRow === null ? null : hover;

  const axisLabels = useMemo(() => (pca.explainedVariance ?? [0, 0, 0]).map((s, i) => pcAxisLabel(i, s)), [pca.explainedVariance]);
  const kept = (pca.explainedVariance ?? []).reduce((a, b) => a + b, 0);
  const sampleNote = samplingNote(pca.n, pca.totalRows, seed);
  const checkCode = useMemo(() => cloudCheckCode(raw, count, labels), [raw, count, labels]);
  const capNote = umap.kind === "done" ? umapCapNote(umap.n, pca.n) : null;

  const yourRow = testRow && { color: starColor, predicted: testRow.predicted, where: active === "pca" && webgl ? "star in the PCA view" : "shown in the 3D PCA view only" };
  const shownLabel = (i: number) => (reg ? `${reg.targetName} = ${fmtAmount(reg.target[i])}` : cls!.labels[i]);
  const rowPrediction = (i: number) => {
    if (pred) {
      const p = pred.classes[pred.pointPred[i]];
      const ok = pred.pointCorrect[i] === 1;
      return { line: `Predicted: ${p}, actual: ${cls!.labels[i]} (${ok ? "correct" : "wrong"})`, wrong: !ok, model: modelLabel };
    }
    if (regPred && reg) return { line: errorSentence(regPred.pointPred[i], reg.target[i]), wrong: largestSet.has(i), model: modelLabel };
    return null;
  };

  const rowPanel = pinnedHere !== null && (
    <RowPanel
      pca={pca}
      index={pinnedHere}
      color={hexColors[pinnedHere]}
      label={shownLabel(pinnedHere)}
      prediction={rowPrediction(pinnedHere)}
      onClose={() => setPinned(null)}
    />
  );
  const tabs = <ExploreTabs tab={tab} onTab={setTab} task={reg ? "regression" : "classification"} {...tabState} />;

  const overlays = (
    <>
      {reg ? (
        <ColorBar reg={reg} range={range} onRange={setRange} total={count} shown={shownCount} yourRow={yourRow} />
      ) : (
        <Legend groups={groups} hidden={hidden} onToggle={toggle} total={count} shown={shownCount} yourRow={yourRow} />
      )}
      {hoverHere && (
        <div className="cloud-tooltip" style={{ left: hoverHere.x + 12, top: hoverHere.y + 12 }}>
          <span className="swatch" style={{ background: hexColors[hoverHere.index] }} /> {reg ? fmtAmount(reg.target[hoverHere.index]) : cls!.labels[hoverHere.index]} · row{" "}
          {hoverRow!.toLocaleString("en-US")}
        </div>
      )}
      {/* Beside the view, or on it in full screen. */}
      {full && rowPanel}
      {showFps && webgl && (
        <span className="cloud-fps" ref={fpsRef}>
          – fps
        </span>
      )}
    </>
  );

  const viewToggle = (
    <div className="view-toggle" role="radiogroup" aria-label="Projection">
      {(["pca", "umap"] as const).map((v) => (
        <button
          key={v}
          type="button"
          role="radio"
          aria-checked={view === v}
          className={view === v ? "view-on" : undefined}
          disabled={!webgl && v === "umap"}
          onClick={() => onView(v)}
        >
          {VIEW_LABEL[v]}
        </button>
      ))}
      <InfoTip label="What is the difference between the two views?">{VIEW_INFO}</InfoTip>
    </div>
  );

  const flat = (reason: string) => (
    <>
      <p className="notice notice-warn">{reason} Showing a flat chart of the first two PCA directions instead, with the same colours.</p>
      <div className="cloud-stage">
        <FlatScatter
          positions={positions}
          count={count}
          colors={hexColors}
          visible={visible}
          onHover={onHover}
          onPick={onPick}
          hover={hoverHere?.index ?? null}
          pinned={pinnedHere}
        />
        <span className="flat-axis flat-axis-x">{axisLabels[0]}</span>
        <span className="flat-axis flat-axis-y">{axisLabels[1]}</span>
        {overlays}
      </div>
    </>
  );

  const rowsFrom = (
    <>
      {sampleNote}
      {sampleNote && appSampled && ". "}
      {appSampled && file && `Fathom loaded a sample of this file (${file.rows.toLocaleString("en-US")} rows in total).`}
    </>
  );
  const caption =
    tab === "model" ? (
      boundaryOff ? (
        "The Mistakes tab works without 3D."
      ) : !shownSurface ? (
        `Tick “${reg ? "Show the prediction surface" : "Show decision boundaries"}” to see what this model would predict across the view.`
      ) : (
        `Glowing dots are the ${reg ? "rows with the largest errors" : "rows this model gets wrong"}. Click one to see why.`
      )
    ) : tab === "mistakes" ? (
      ex.state.kind === "done"
        ? "White lines join the explained row to its 5 most similar training rows; faint outlines mark rows that aren't among the drawn points. Similar in all columns; they may look far apart in this 3D squeeze."
        : "Pick a mistake below to see it here, with the training rows most like it."
    ) : active === "pca" ? (
      <>
        Each axis is a direction in your data; the % says how much of the spread between rows it captures. Together they keep{" "}
        {Math.round(kept * 100)}% of the spread.
      </>
    ) : (
      <>
        The axes have no meaning, and neither do distances between groups: only which points sit close together does.{" "}
        {capNote && <strong>{capNote} (to keep layout time under 30 s).</strong>}
      </>
    );

  return (
    <div className="cloud">
      {/* True on every tab, so above them. */}
      <div className="cloud-above">
        <p>
          <strong>{VIEW_LABEL[active]}</strong>
          {(sampleNote || appSampled) && <span className="hint sample-note"> · {rowsFrom}</span>}
        </p>
        <EngineNote modelId={b.modelId} />
      </div>
      {/* Hidden (not removed) while full-screen, so the page under it keeps its layout. */}
      <div style={full ? { visibility: "hidden" } : undefined}>{tabs}</div>
      <div role="tabpanel" aria-label={tabLabel(tab, reg ? "regression" : "classification")}>
        <div className="cloud-grid">
          <div className="cloud-main">
            {!webgl ? (
              flat(devNoWebgl() ? `3D is switched off for testing (?nowebgl=1). ${joinText(NO_WEBGL)}` : joinText(NO_WEBGL))
            ) : (
              <SceneBoundary fallback={(msg) => flat(`3D drawing failed to start (${msg}).`)}>
                <div
                  className={full ? "cloud-stage cloud-full" : "cloud-stage"}
                  role={full ? "dialog" : undefined}
                  aria-modal={full ? true : undefined}
                  aria-label={full ? "3D view of your rows, full screen" : undefined}
                >
                  <Canvas
                    frameloop="demand"
                    dpr={[1, 1.5]}
                    camera={{ position: [1.1, 0.75, 1.25], fov: 45, near: 0.01, far: 20 }}
                    style={{ height: full ? "100%" : CANVAS_HEIGHT, background: "transparent" }}
                    gl={{ antialias: true, powerPreference: "default" }}
                  >
                    <ambientLight intensity={1.4} />
                    <directionalLight position={[2, 3, 4]} intensity={1.6} />
                    <Points key={active} positions={positions} count={count} colors={colors} visible={visible} radius={radius} sonar={sonar} />
                    <Sonar uniforms={sonar} pingKey={active} pulseKey={pulseKey} maxRadius={cloudRadius} />
                    <Marker positions={positions} index={hoverHere?.index ?? null} radius={radius} color="#ffffff" />
                    <Marker positions={positions} index={pinnedHere} radius={radius * 1.3} color="#ffffff" />
                    {active === "pca" && <Axes labelRefs={axisLabelRefs} />}
                    {tab === "model" && pred && <BoundaryCells key={pred.gridSize} payload={pred} mode={b.mode} classColors={classColors} center={center} scale={scale} />}
                    {tab === "model" && regGrid && <BoundaryCells key={regGrid.grid.gridSize} payload={regGrid.grid} mode={b.mode} classColors={regGrid.colors} center={center} scale={scale} />}
                    {shownSurface && <MistakeHalos positions={positions} wrong={wrong} radius={radius} />}
                    {links && <NeighbourLinks origin={links.origin} targets={links.targets} radius={radius} />}
                    {starXyz && <TestRowStar xyz={starXyz} color={starColor} radius={radius} />}
                    <Picker positions={positions} visible={visible} onHover={onHover} onPick={onPick} />
                    <OrbitControls makeDefault enableDamping={false} />
                    <TourCamera />
                    {showFps && <FpsCounter target={fpsRef} />}
                  </Canvas>
                  {active === "pca" &&
                    axisLabels.map((label, i) => (
                      <span key={i} className="axis-label" ref={(el) => void (axisLabelRefs.current[i] = el)}>
                        {label}
                      </span>
                    ))}
                  {overlays}
                  {full ? (
                    <div className="cloud-fullbar">
                      {tabs}
                      {tab === "data" ? viewToggle : <span className="hint">{VIEW_LABEL.pca}</span>}
                      {tab === "model" && shownSurface && <span className="hint">{APPROX_NOTE}.</span>}
                {tab === "model" && <Agreement active={shownSurface} />}
                      {view === "umap" && umap.kind === "running" && (
                        <span className="hint" role="status">
                          Laying out the UMAP view: {umap.pct.toFixed(0)}%
                        </span>
                      )}
                      <button type="button" ref={closeBtnRef} onClick={() => setFull(false)}>
                        Close full screen (Esc)
                      </button>
                    </div>
                  ) : (
                    <button type="button" ref={fullBtnRef} className="cloud-expand" onClick={() => setFull(true)}>
                      Full-screen view
                    </button>
                  )}
                </div>
              </SceneBoundary>
            )}
            <p className="hint cloud-caption">{caption}</p>
          </div>
          <div className="cloud-side">
              {!full && rowPanel}
              {tab === "data" && (
                <>
                  <div style={full ? { visibility: "hidden" } : undefined}>{viewToggle}</div>
                  {view === "umap" && webgl && umap.kind === "running" && (
                    <div className="preflight-progress" role="status" aria-live="polite">
                      <progress max={100} value={umap.pct} /> Laying out the UMAP view: {umap.stage}… (showing the PCA view meanwhile)
                    </div>
                  )}
                  {view === "umap" && webgl && umap.kind === "idle" && umapBlocked && <p className="hint">{umapBlocked} Showing the PCA view meanwhile.</p>}
                  {view === "umap" && umap.kind === "error" && <p className="error">The UMAP view failed: {umap.message}</p>}
                  <p className="hint">{cloudHint(reg !== null)}</p>
                  <Explainer scene="cloud" />
                </>
              )}
              {tab === "model" && <BoundaryControls b={b} unavailable={boundaryOff} wrongCount={wrong.length} points={count} regression={reg !== null} />}
              {tab === "mistakes" && <MistakeControls b={b} unavailable={boundaryOff} wrongCount={wrong.length} points={count} regression={reg !== null} />}
          </div>
        </div>
        {tab === "mistakes" && mistakes && (
          <ErrorPanel
            explorer={ex}
            list={mistakes}
            errors={exModel?.errors as ErrorSummary | undefined}
            modelId={b.modelId}
            labelOf={labelOf}
            boundaryOn={exPoints !== null}
            onOpen={openMistake}
          />
        )}
        {tab === "mistakes" && regMistakes && reg && (
          <RegErrorPanel
            explorer={ex}
            list={regMistakes}
            errors={exModel?.errors as RegErrorSummary | undefined}
            modelId={b.modelId}
            labelOf={labelOf}
            surfaceOn={exRegPoints !== null}
            targetName={reg.targetName}
            onOpen={openMistake}
          />
        )}
      </div>
      <RunDetails>
        {count.toLocaleString("en-US")} points · seed {seed} · cloud check code {checkCode} (the same data and seed
        always give the same code)
      </RunDetails>
    </div>
  );
}
