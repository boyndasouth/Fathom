// M9b: runs the sonar ping and the training pulse. Draws frames only while an animation is running
// (the canvas renders on demand), then stops, so an idle cloud costs nothing. Reduced motion: none.
import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { animationMs, pingFront, PING_MS, PING_SOFT, pulseEnvelope, PULSE_MS } from "../data/sonar";
import { prefersReducedMotion } from "../ui/tourState";
import { setSonar, SONAR_IDLE_FRONT, type SonarUniforms } from "./sonarShader";

const RING_COLOR = "#5ec8e5";

export default function Sonar({
  uniforms,
  pingKey,
  pulseKey,
  maxRadius,
}: {
  uniforms: SonarUniforms;
  /** A new value plays the ping (first appearance, view switch). */
  pingKey: string;
  /** A new value (above 0) plays one pulse. */
  pulseKey: number;
  /** Distance of the farthest point from the centre. */
  maxRadius: number;
}) {
  const invalidate = useThree((s) => s.invalidate);
  const ring = useRef<THREE.Mesh>(null);
  const ringMat = useRef<THREE.MeshBasicMaterial>(null);
  const pingStart = useRef<number | null>(null);
  const pulseStart = useRef<number | null>(null);
  const geometry = useMemo(() => new THREE.RingGeometry(0.985, 1, 128), []);
  useEffect(() => () => geometry.dispose(), [geometry]);

  // Before the first paint of new points: hide them (ping) or show them all (reduced motion).
  useLayoutEffect(() => {
    const radius = Math.max(maxRadius, 1e-3);
    if (animationMs("ping", prefersReducedMotion()) === 0) {
      pingStart.current = null;
      setSonar(uniforms, { soft: PING_SOFT * radius, front: SONAR_IDLE_FRONT, sweeping: 0 });
    } else {
      pingStart.current = performance.now();
      setSonar(uniforms, { soft: PING_SOFT * radius, front: 0, sweeping: 1 });
    }
    invalidate();
  }, [pingKey, maxRadius, uniforms, invalidate]);

  useEffect(() => {
    if (pulseKey <= 0 || animationMs("pulse", prefersReducedMotion()) === 0) return;
    pulseStart.current = performance.now();
    invalidate();
  }, [pulseKey, invalidate]);

  // Runs only on frames that are drawn; asks for the next one while something is still moving.
  useFrame(() => {
    const now = performance.now();
    let running = false;
    const radius = Math.max(maxRadius, 1e-3);
    let front = SONAR_IDLE_FRONT;
    if (pingStart.current !== null) {
      const e = now - pingStart.current;
      if (e >= PING_MS) {
        pingStart.current = null;
        setSonar(uniforms, { front: SONAR_IDLE_FRONT, sweeping: 0 });
      } else {
        front = pingFront(e, radius);
        setSonar(uniforms, { front });
        running = true;
      }
    }
    if (ring.current && ringMat.current) {
      const sweeping = pingStart.current !== null;
      ring.current.visible = sweeping;
      if (sweeping) {
        const e = now - pingStart.current!;
        ring.current.scale.setScalar(Math.max(front, 1e-3));
        ringMat.current.opacity = 0.7 * (1 - e / PING_MS);
      }
    }
    if (pulseStart.current !== null) {
      const e = now - pulseStart.current;
      if (e >= PULSE_MS) {
        pulseStart.current = null;
        setSonar(uniforms, { pulse: 0 });
      } else {
        setSonar(uniforms, { pulse: pulseEnvelope(e) });
        running = true;
      }
    }
    if (running) invalidate();
  });

  return (
    <mesh ref={ring} geometry={geometry} rotation={[-Math.PI / 2, 0, 0]} visible={false} renderOrder={2}>
      <meshBasicMaterial
        ref={ringMat}
        color={RING_COLOR}
        transparent
        opacity={0}
        depthWrite={false}
        side={THREE.DoubleSide}
      />
    </mesh>
  );
}
