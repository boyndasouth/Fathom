// Guided tour camera (M8a), inside the cloud's <Canvas>: eases the camera and the orbit target to the
// view a tour step asks for. The orbit controls are switched off while it moves, so a drag can't fight
// the move; with prefers-reduced-motion the view jumps instead.
import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useRef } from "react";
import { prefersReducedMotion, useTour } from "../ui/tourState";
import { lerpVec, moveMs, type Vec3 } from "../ui/tourSteps";

interface OrbitLike {
  target: { x: number; y: number; z: number; set(x: number, y: number, z: number): void };
  enabled: boolean;
  update(): void;
}

interface Anim {
  from: Vec3;
  fromTarget: Vec3;
  to: Vec3;
  toTarget: Vec3;
  t0: number;
  ms: number;
}

export default function TourCamera() {
  const open = useTour((s) => s.open);
  const move = useTour((s) => s.camera);
  // Read the camera and controls when needed (they are three.js objects we move, not React state).
  const get = useThree((s) => s.get);
  const invalidate = useThree((s) => s.invalidate);
  const anim = useRef<Anim | null>(null);
  const done = useRef(-1);

  useEffect(() => {
    if (!open || !move || move.seq === done.current) return;
    done.current = move.seq;
    const { camera, controls: c } = get();
    const controls = c as unknown as OrbitLike | null;
    const t = controls?.target;
    anim.current = {
      from: [camera.position.x, camera.position.y, camera.position.z],
      fromTarget: t ? [t.x, t.y, t.z] : [0, 0, 0],
      to: move.position,
      toTarget: move.target,
      t0: performance.now(),
      ms: moveMs(prefersReducedMotion()),
    };
    if (controls) controls.enabled = false;
    invalidate();
  }, [open, move, get, invalidate]);

  useFrame(() => {
    const a = anim.current;
    if (!a) return;
    const { camera, controls: c } = get();
    const controls = c as unknown as OrbitLike | null;
    const t = a.ms === 0 ? 1 : (performance.now() - a.t0) / a.ms;
    const p = lerpVec(a.from, a.to, t);
    const q = lerpVec(a.fromTarget, a.toTarget, t);
    camera.position.set(p[0], p[1], p[2]);
    if (controls) {
      controls.target.set(q[0], q[1], q[2]);
      controls.update();
    } else {
      camera.lookAt(q[0], q[1], q[2]);
    }
    if (t >= 1) {
      anim.current = null;
      if (controls) controls.enabled = true;
    } else {
      invalidate();
    }
  });

  return null;
}
