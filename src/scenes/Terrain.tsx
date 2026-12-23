// M6b: the hyperparameter terrain. X and Z are the two hyperparameters (evenly spaced grid steps),
// height is cross-validated F1 rescaled to the observed range (the label says so). Only quads whose
// four corners have finished are drawn; missing trials are never interpolated. Each trial is a small
// sphere that pops in when it arrives; the best one gets a ring. Rendering is on demand: a new trial
// only rebuilds a few hundred floats and calls invalidate() while its pop-in runs (≈ 0.3 s).
import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type RefObject } from "react";
import * as THREE from "three";
import { pickNearest, throttle } from "../data/cloud";
import { devShowFps } from "../data/devFlags";
import { axisTitle, bestTrial, cellKey, finishedQuads, GAP_LEGEND, gapColor, gridPos, heightScale, settingsText, tickText, trialNums, type HeightScale } from "../data/terrain";
import type { AnyTrialResult, TerrainAxis } from "../worker/protocol";

const CANVAS_HEIGHT = 460;
const POP_MS = 300;
const SPHERE_R = 0.022;
/** The terrain is drawn this far down so it sits in the middle of the view. */
const DROP = -0.25;
const lower = (p: readonly number[]): [number, number, number] => [p[0], p[1] + DROP, p[2]];
/** gapColor gives sRGB values (like the CSS legend); three.js works in linear colour, so convert. */
const gapThree = (gap: number) => new THREE.Color().setRGB(...gapColor(gap), THREE.SRGBColorSpace);

export interface TerrainProps {
  x: TerrainAxis;
  y: TerrainAxis;
  trials: AnyTrialResult[];
  /** Total settings on the grid. */
  total: number;
  /** M10a: what the height is: CV F1, or CV R² for regression. */
  scoreLabel?: "F1" | "R²";
  /** M11: the family and task, so the SVM's multiplier axes are labelled "× default". */
  family?: string;
  task?: string;
}

interface Placed {
  trial: AnyTrialResult;
  pos: [number, number, number];
}

function place(trials: readonly AnyTrialResult[], x: TerrainAxis, y: TerrainAxis, hs: HeightScale): Placed[] {
  return trials.map((t) => ({ trial: t, pos: [gridPos(t.i, x.values.length), hs.height(trialNums(t).score), gridPos(t.j, y.values.length)] }));
}

/** Overfit gap of a trial: train score − CV score (F1, or R² for regression). */
const trialGap = (t: AnyTrialResult) => {
  const n = trialNums(t);
  return n.train - n.score;
};

// ---------------------------------------------------------------- 3D parts

function Surface({ placed, nx, ny }: { placed: Placed[]; nx: number; ny: number }) {
  const geometry = useMemo(() => {
    const byCell = new Map(placed.map((p) => [cellKey(p.trial.i, p.trial.j, nx), p]));
    const quads = finishedQuads(placed.map((p) => p.trial), nx, ny);
    const pos: number[] = [];
    const col: number[] = [];
    const corner = (i: number, j: number) => {
      const p = byCell.get(cellKey(i, j, nx))!;
      pos.push(...p.pos);
      const c = gapThree(trialGap(p.trial));
      col.push(c.r, c.g, c.b);
    };
    for (const [i, j] of quads) {
      // Two triangles per quad.
      for (const [ci, cj] of [[i, j], [i + 1, j], [i + 1, j + 1], [i, j], [i + 1, j + 1], [i, j + 1]]) corner(ci, cj);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    g.computeVertexNormals();
    return g;
  }, [placed, nx, ny]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  return (
    <mesh geometry={geometry}>
      <meshLambertMaterial vertexColors side={THREE.DoubleSide} transparent opacity={0.88} />
    </mesh>
  );
}

/** One sphere per finished trial; new ones grow from nothing over POP_MS. */
function TrialSpheres({ placed }: { placed: Placed[] }) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const geometry = useMemo(() => new THREE.IcosahedronGeometry(1, 1), []);
  useEffect(() => () => geometry.dispose(), [geometry]);
  const born = useRef(new Map<number, number>()); // trial cell → arrival time
  const m = useMemo(() => new THREE.Matrix4(), []);

  const write = useCallback((now: number): boolean => {
    const mesh = ref.current;
    if (!mesh) return false;
    let animating = false;
    placed.forEach((p, k) => {
      const key = p.trial.i * 1000 + p.trial.j;
      if (!born.current.has(key)) born.current.set(key, now);
      const t = Math.min(1, (now - born.current.get(key)!) / POP_MS);
      if (t < 1) animating = true;
      const r = SPHERE_R * (t < 1 ? 1.4 * Math.sin((t * Math.PI) / 2) : 1);
      m.makeScale(r, r, r).setPosition(...p.pos);
      mesh.setMatrixAt(k, m);
      mesh.setColorAt(k, gapThree(trialGap(p.trial)));
    });
    mesh.count = placed.length;
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    return animating;
  }, [placed, m]);
  useLayoutEffect(() => {
    write(performance.now());
    invalidate();
  }, [write, invalidate]);
  useFrame(() => {
    if (write(performance.now())) invalidate();
  });
  return (
    <instancedMesh ref={ref} args={[geometry, undefined, 64]} frustumCulled={false}>
      <meshBasicMaterial />
    </instancedMesh>
  );
}

function BestMarker({ pos }: { pos: [number, number, number] }) {
  return (
    <mesh position={pos} rotation={[Math.PI / 2, 0, 0]}>
      <torusGeometry args={[SPHERE_R * 2.2, SPHERE_R * 0.35, 8, 24]} />
      <meshBasicMaterial color="#ffffff" />
    </mesh>
  );
}

/** Floor grid at height 0 and a vertical height axis at the back-left corner. */
function Frame({ nx, ny }: { nx: number; ny: number }) {
  const geometry = useMemo(() => {
    const p: number[] = [];
    for (let i = 0; i < nx; i++) p.push(gridPos(i, nx), 0, -0.5, gridPos(i, nx), 0, 0.5);
    for (let j = 0; j < ny; j++) p.push(-0.5, 0, gridPos(j, ny), 0.5, 0, gridPos(j, ny));
    p.push(-0.5, 0, -0.5, -0.5, 0.6, -0.5);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(p, 3));
    return g;
  }, [nx, ny]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  return (
    <lineSegments geometry={geometry}>
      <lineBasicMaterial color="#5a6272" />
    </lineSegments>
  );
}

interface LabelSpec {
  text: string;
  at: [number, number, number];
  cls: string;
}

/** DOM labels moved to their projected 3D positions on each drawn frame (as the cloud's axis labels). */
function Labels({ specs, refs }: { specs: LabelSpec[]; refs: RefObject<(HTMLSpanElement | null)[]> }) {
  const v = useMemo(() => new THREE.Vector3(), []);
  useFrame(({ camera, size }) => {
    specs.forEach((s, k) => {
      const el = refs.current[k];
      if (!el) return;
      v.set(...s.at).project(camera);
      el.style.display = v.z > 1 ? "none" : "";
      el.style.transform = `translate(-50%, -50%) translate(${((v.x + 1) / 2) * size.width}px, ${((1 - v.y) / 2) * size.height}px)`;
    });
  });
  return null;
}

function Picker({ placed, onHover }: { placed: Placed[]; onHover(h: { k: number; x: number; y: number } | null): void }) {
  const camera = useThree((s) => s.camera);
  const gl = useThree((s) => s.gl);
  useEffect(() => {
    const el = gl.domElement;
    const vp = new THREE.Matrix4();
    const positions = Float32Array.from(placed.flatMap((p) => p.pos));
    const move = throttle((ev: PointerEvent) => {
      if (ev.buttons !== 0) return onHover(null);
      const rect = el.getBoundingClientRect();
      vp.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const k = pickNearest(positions, () => true, vp.elements, rect.width, rect.height, x, y, 12);
      onHover(k < 0 ? null : { k, x, y });
    }, 33);
    const leave = () => {
      move.cancel();
      onHover(null);
    };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerleave", leave);
    return () => {
      move.cancel();
      el.removeEventListener("pointermove", move);
      el.removeEventListener("pointerleave", leave);
    };
  }, [camera, gl, placed, onHover]);
  return null;
}

function FpsCounter({ target }: { target: RefObject<HTMLSpanElement | null> }) {
  const frames = useRef(0);
  useFrame(() => void frames.current++);
  useEffect(() => {
    let last = performance.now();
    const t = setInterval(() => {
      const now = performance.now();
      if (target.current) target.current.textContent = `${((frames.current * 1000) / (now - last)).toFixed(0)} fps`;
      frames.current = 0;
      last = now;
    }, 500);
    return () => clearInterval(t);
  }, [target]);
  return null;
}

// ---------------------------------------------------------------- the scene

export default function Terrain({ x, y, trials, total, scoreLabel = "F1", family, task }: TerrainProps) {
  const nx = x.values.length;
  const fmtParams = (p: Record<string, number>) => settingsText(p, family, task);
  const ny = y.values.length;
  const hs = useMemo(() => heightScale(trials.map((t) => trialNums(t).score), scoreLabel), [trials, scoreLabel]);
  const placed = useMemo(() => place(trials, x, y, hs), [trials, x, y, hs]);
  const best = useMemo(() => bestTrial(trials), [trials]);
  const bestPos = best ? placed.find((p) => p.trial === best)?.pos : undefined;
  const [hover, setHover] = useState<{ k: number; x: number; y: number } | null>(null);
  const [showFps] = useState(devShowFps);
  const fpsRef = useRef<HTMLSpanElement>(null);
  const labelRefs = useRef<(HTMLSpanElement | null)[]>([]);

  const labels = useMemo<LabelSpec[]>(() => {
    const out: LabelSpec[] = [];
    x.values.forEach((v, i) => out.push({ text: tickText(v), at: [gridPos(i, nx), 0, 0.58], cls: "terrain-tick" }));
    y.values.forEach((v, j) => out.push({ text: tickText(v), at: [0.58, 0, gridPos(j, ny)], cls: "terrain-tick" }));
    out.push({ text: axisTitle(x, family, task), at: [0, -0.02, 0.72], cls: "terrain-axis" });
    out.push({ text: axisTitle(y, family, task), at: [0.78, -0.02, 0], cls: "terrain-axis" });
    out.push({
      text: scoreLabel === "R²" ? "Height = R², higher is better" : "CV F1 (higher is better)",
      at: [-0.5, 0.66, -0.5],
      cls: "terrain-axis",
    });
    return out;
  }, [x, y, nx, ny, scoreLabel, family, task]);

  const shiftedLabels = useMemo(() => labels.map((l) => ({ ...l, at: lower(l.at) })), [labels]);
  const shiftedPlaced = useMemo(() => placed.map((p) => ({ ...p, pos: lower(p.pos) })), [placed]);
  const hovered = hover ? placed[hover.k]?.trial : undefined;
  return (
    <div className="terrain">
      <div className="terrain-legend">
        <span>{hs.label ?? "Waiting for the first setting…"}</span>
        <span className="gap-legend">
          <span className="gap-swatch" style={{ background: "linear-gradient(to right, #56B4E9, #d6261a)" }} /> {GAP_LEGEND}
        </span>
        <span>
          {trials.length} of {total} settings finished{best && ` · best so far: ${fmtParams(best.params)}, CV ${scoreLabel} ${trialNums(best).score.toFixed(3)}`}
        </span>
      </div>
      <div className="cloud-stage">
        <Canvas
          frameloop="demand"
          dpr={[1, 1.5]}
          camera={{ position: [1.3, 1.05, 1.45], fov: 45, near: 0.01, far: 20 }}
          style={{ height: CANVAS_HEIGHT, background: "transparent" }}
          gl={{ antialias: true, powerPreference: "default" }}
        >
          <ambientLight intensity={1.3} />
          <directionalLight position={[2, 4, 3]} intensity={1.4} />
          <group position={[0, DROP, 0]}>
            <Frame nx={nx} ny={ny} />
            <Surface placed={placed} nx={nx} ny={ny} />
            <TrialSpheres placed={placed} />
            {bestPos && <BestMarker pos={bestPos} />}
          </group>
          <Labels specs={shiftedLabels} refs={labelRefs} />
          <Picker placed={shiftedPlaced} onHover={setHover} />
          <OrbitControls makeDefault enableDamping={false} target={[0, 0, 0]} />
          {showFps && <FpsCounter target={fpsRef} />}
        </Canvas>
        {labels.map((l, k) => (
          <span key={k} className={`axis-label ${l.cls}`} ref={(el) => void (labelRefs.current[k] = el)}>
            {l.text}
          </span>
        ))}
        {hovered && hover && (
          <div className="cloud-tooltip terrain-tooltip" style={{ left: hover.x + 12, top: hover.y + 12 }}>
            <strong>{fmtParams(hovered.params)}</strong>
            <br />
            CV {scoreLabel} {trialNums(hovered).score.toFixed(3)} ± {trialNums(hovered).std.toFixed(3)} · train {scoreLabel}{" "}
            {trialNums(hovered).train.toFixed(3)}
            <br />
            {hovered.seconds.toFixed(1)} s{hovered === best && " · best so far"}
          </div>
        )}
        {showFps && (
          <span className="cloud-fps" ref={fpsRef}>
            – fps
          </span>
        )}
      </div>
    </div>
  );
}
