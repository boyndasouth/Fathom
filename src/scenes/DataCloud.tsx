// M4: the user's own rows as an explorable 3D point cloud.
// One InstancedMesh, rendered on demand (no frames unless the view changes), dpr capped at 1.5.
// Picking is done in screen space on pointer events only (throttled to ~30 Hz), never per frame.
// M9b: a sonar ping reveals the points, a pulse marks each finished model (Sonar.tsx), and the stage
// can open full-screen. Both animations are short and stop; then the scene draws only on change.
import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Component, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react";
import * as THREE from "three";
import {
  cloudCheckCode,
  groupClasses,
  normalizeToUnitCube,
  pcAxisLabel,
  pickNearest,
  rowForInstance,
  samplingNote,
  throttle,
  umapCapNote,
  type ClassGroup,
} from "../data/cloud";
import { devNoWebgl, devShowFps } from "../data/devFlags";
import { joinText, NO_WEBGL } from "../ui/errorText";
import { mistakeList, neighbourPoints, pointFor, rowIndexMap, type MistakeEntry } from "../data/errors";
import { useStore } from "../state/store";
import { maxDistance } from "../data/sonar";
import ErrorPanel from "../ui/ErrorPanel";
import { useTour } from "../ui/tourState";
import Sonar from "./Sonar";
import { createSonarUniforms, withSonar, type SonarUniforms } from "./sonarShader";
import TourCamera from "./TourCamera";
import type { CellValue, ProjectPayload } from "../worker/protocol";
import { BoundaryCells, BoundaryControls, MistakeHalos } from "./Boundaries";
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
  /** PCA projection: also the source of labels, splits, row ids and original values. */
  pca: ProjectPayload;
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
          <li className="legend-star" title={`The row you entered in "Test a row" (${yourRow.where})`}>
            <span className="star-swatch" style={{ color: yourRow.color }} aria-hidden="true">
              ★
            </span>
            <span className="legend-name">Your row</span>
            <span className="legend-count">predicted {yourRow.predicted}</span>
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

export interface RowPrediction {
  model: string;
  predicted: string;
  correct: boolean;
}

function RowPanel({ pca, index, group, prediction, onClose }: {
  pca: ProjectPayload;
  index: number;
  group: ClassGroup;
  prediction: RowPrediction | null;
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
        <span className="swatch" style={{ background: group.color }} /> {pca.labels[index]}
      </p>
      {prediction && (
        <p className={prediction.correct ? "row-pred" : "row-pred row-pred-wrong"}>
          Predicted: <strong>{prediction.predicted}</strong>, actual: <strong>{pca.labels[index]}</strong>
          {prediction.correct ? " (correct)" : " (wrong)"}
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

export default function DataCloud({ pca, umap, view, onView, umapBlocked }: DataCloudProps) {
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
  const [showInfo, setShowInfo] = useState(false);
  const [full, setFull] = useState(false);
  const fullBtnRef = useRef<HTMLButtonElement>(null);
  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const sonar = useMemo(() => createSonarUniforms(), []);

  const active: CloudView = webgl && view === "umap" && umap.kind === "done" ? "umap" : "pca";
  const count = active === "umap" && umap.kind === "done" ? umap.n : pca.n;
  const raw = active === "umap" && umap.kind === "done" ? umap.coords : pca.values;
  const { positions, center, scale } = useMemo(() => normalizeToUnitCube(raw, count), [raw, count]);

  const { groups, groupOf } = useMemo(() => groupClasses(pca.labels.slice(0, count)), [pca.labels, count]);
  const hexColors = useMemo(() => Array.from(groupOf, (g) => groups[g].color), [groups, groupOf]);
  const colors = useMemo(() => {
    const byGroup = groups.map((g) => new THREE.Color(g.color));
    return Array.from(groupOf, (g) => byGroup[g]);
  }, [groups, groupOf]);

  // Decision boundaries (M5): only in the 3D PCA view.
  const b = useBoundaries(pca);
  const boundaryOff = !webgl ? "Boundaries need 3D drawing (WebGL), which isn't available here." : view === "umap" ? "umap" : null;
  const pred = boundaryOff === null && active === "pca" ? b.active : null;
  const onlyMistakes = pred !== null && b.onlyMistakes;
  const visible = useMemo(
    () => Uint8Array.from(groupOf, (g, i) => (hidden.has(groups[g].name) || (onlyMistakes && pred!.pointCorrect[i] === 1) ? 0 : 1)),
    [groups, groupOf, hidden, onlyMistakes, pred],
  );
  const wrong = useMemo(() => {
    if (!pred) return new Int32Array(0);
    const out: number[] = [];
    for (let i = 0; i < count; i++) if (visible[i] && pred.pointCorrect[i] === 0) out.push(i);
    return Int32Array.from(out);
  }, [pred, visible, count]);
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
  const modelLabel = b.models.find((m) => m.modelId === pred?.modelId)?.label ?? "";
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
  const mistakes = useMemo(() => mistakeList(exModel?.errors, pca, exPoints), [exModel, pca, exPoints]);
  const exOpen = ex.open;
  const onPick = useCallback(
    (i: number | null) => {
      setPinned(i);
      if (i === null || !pred || pred.pointCorrect[i] !== 0) return;
      exOpen({ modelId: pred.modelId, rowId: pca.rowIds[i], index: i, seen: pca.split[i] === "train" }, valuesOf(i));
    },
    [pred, pca.rowIds, pca.split, exOpen, valuesOf],
  );
  const openMistake = useCallback(
    (m: MistakeEntry) => {
      if (!b.modelId) return;
      const drawn = m.index !== null && m.index < count ? m.index : null;
      setPinned(drawn);
      exOpen({ modelId: b.modelId, rowId: m.rowId, index: m.index, seen: m.seen }, m.index !== null ? valuesOf(m.index) : undefined);
    },
    [b.modelId, count, exOpen, valuesOf],
  );
  const links = useMemo(() => {
    if (ex.state.kind !== "done" || active !== "pca") return null;
    const p = ex.state.payload;
    return {
      origin: pointFor(p.rowId, p.rowPca, where, positions, count, center, scale),
      targets: neighbourPoints(p.neighbours, where, positions, count, center, scale),
    };
  }, [ex.state, active, where, positions, count, center, scale]);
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
    return groups.find((g) => g.members.includes(testRow.predicted))?.color ?? "#BBBBBB";
  }, [groups, testRow]);
  const starXyz = useMemo(
    () => (testRow && active === "pca" ? (testRow.rowPca.map((v, a) => (v - center[a]) * scale) as [number, number, number]) : null),
    [testRow, active, center, scale],
  );
  const hoverRow = hover === null || hover.source !== positions ? null : rowForInstance(hover.index, pca.rowIds, count, visible);
  const hoverHere = hoverRow === null ? null : hover;

  const axisLabels = useMemo(() => (pca.explainedVariance ?? [0, 0, 0]).map((s, i) => pcAxisLabel(i, s)), [pca.explainedVariance]);
  const kept = (pca.explainedVariance ?? []).reduce((a, b) => a + b, 0);
  const sampleNote = samplingNote(pca.n, pca.totalRows, seed);
  const checkCode = useMemo(() => cloudCheckCode(raw, count, pca.labels), [raw, count, pca.labels]);
  const capNote = umap.kind === "done" ? umapCapNote(umap.n, pca.n) : null;

  const overlays = (
    <>
      <Legend
        groups={groups}
        hidden={hidden}
        onToggle={toggle}
        total={count}
        shown={shownCount}
        yourRow={testRow && { color: starColor, predicted: testRow.predicted, where: active === "pca" && webgl ? "star in the PCA view" : "shown in the 3D PCA view only" }}
      />
      {hoverHere && (
        <div className="cloud-tooltip" style={{ left: hoverHere.x + 12, top: hoverHere.y + 12 }}>
          <span className="swatch" style={{ background: hexColors[hoverHere.index] }} /> {pca.labels[hoverHere.index]} · row{" "}
          {hoverRow!.toLocaleString("en-US")}
        </div>
      )}
      {pinnedHere !== null && (
        <RowPanel
          pca={pca}
          index={pinnedHere}
          group={groups[groupOf[pinnedHere]]}
          prediction={
            pred ? { model: modelLabel, predicted: pred.classes[pred.pointPred[pinnedHere]], correct: pred.pointCorrect[pinnedHere] === 1 } : null
          }
          onClose={() => setPinned(null)}
        />
      )}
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
      <button type="button" className="info" aria-expanded={showInfo} aria-label="What is the difference?" title={VIEW_INFO} onClick={() => setShowInfo((s) => !s)}>
        ⓘ
      </button>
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

  return (
    <div className="cloud">
      <div className="cloud-toolbar">
        {/* Hidden (not removed) while full-screen, so the page under it keeps its layout. */}
        <div style={full ? { visibility: "hidden" } : undefined}>{viewToggle}</div>
        {showInfo && <p className="hint view-info">{VIEW_INFO}</p>}
        {view === "pca" || !webgl ? (
          <p className="hint">
            <strong>{VIEW_LABEL.pca}.</strong> Each axis is a direction in your data; the % says how much of the spread
            between rows it captures. Together they keep {Math.round(kept * 100)}% of the spread.
          </p>
        ) : (
          <p className="hint">
            <strong>{VIEW_LABEL.umap}.</strong> The axes have no meaning, and neither do distances between groups:
            only which points sit close together does. {capNote && <strong>{capNote} (to keep layout time under 30 s).</strong>}
          </p>
        )}
        {view === "umap" && webgl && umap.kind === "running" && (
          <div className="preflight-progress" role="status" aria-live="polite">
            <progress max={100} value={umap.pct} /> Laying out the UMAP view: {umap.stage}… (showing the PCA view meanwhile)
          </div>
        )}
        {view === "umap" && webgl && umap.kind === "idle" && umapBlocked && <p className="hint">{umapBlocked} Showing the PCA view meanwhile.</p>}
        {view === "umap" && umap.kind === "error" && <p className="error">The UMAP view failed: {umap.message}</p>}
        <BoundaryControls b={b} unavailable={boundaryOff} wrongCount={wrong.length} points={count} />
        <p className="timing">
          {count.toLocaleString("en-US")} points · seed {seed} · cloud check code {checkCode} (the same data and seed
          always give the same code)
        </p>
        {(sampleNote || appSampled) && (
          <p className="hint sample-note">
            {sampleNote}
            {sampleNote && appSampled && ". "}
            {appSampled && file && `Fathom loaded a sample of this file (${file.rows.toLocaleString("en-US")} rows in total).`}
          </p>
        )}
      </div>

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
              {pred && <BoundaryCells key={pred.gridSize} payload={pred} mode={b.mode} classColors={classColors} center={center} scale={scale} />}
              {pred && <MistakeHalos positions={positions} wrong={wrong} radius={radius} />}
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
                {viewToggle}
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
      {ex.state.kind === "done" && (
        <p className="hint">
          {active === "pca"
            ? "White lines join the explained row to its 5 most similar training rows; faint outlines mark rows that aren't among the drawn points. Similar in all columns; they may look far apart in this 3D squeeze."
            : "Lines to the similar rows are drawn in the PCA view only."}
        </p>
      )}
      {b.models.length > 0 && (
        <ErrorPanel
          explorer={ex}
          list={mistakes}
          errors={exModel?.errors}
          modelId={b.modelId}
          labelOf={labelOf}
          boundaryOn={exPoints !== null}
          onOpen={openMistake}
        />
      )}
    </div>
  );
}
