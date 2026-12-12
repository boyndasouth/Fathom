// M7a: the test-a-row result as a star in the PCA view, in the predicted class's colour. One small
// mesh (plus an outline), always facing the camera; nothing runs per frame.
import { Billboard } from "@react-three/drei";
import { useThree } from "@react-three/fiber";
import { useEffect, useMemo } from "react";
import * as THREE from "three";

function starShape(points = 5, inner = 0.45): THREE.Shape {
  const s = new THREE.Shape();
  for (let i = 0; i < points * 2; i++) {
    const r = i % 2 === 0 ? 1 : inner;
    const a = Math.PI / 2 + (i * Math.PI) / points;
    if (i === 0) s.moveTo(r * Math.cos(a), r * Math.sin(a));
    else s.lineTo(r * Math.cos(a), r * Math.sin(a));
  }
  s.closePath();
  return s;
}

export function TestRowStar({ xyz, color, radius }: { xyz: [number, number, number]; color: string; radius: number }) {
  const invalidate = useThree((s) => s.invalidate);
  const geometry = useMemo(() => new THREE.ShapeGeometry(starShape()), []);
  useEffect(() => () => geometry.dispose(), [geometry]);
  useEffect(() => {
    invalidate();
    return () => invalidate(); // redraw once more when the star goes away
  }, [xyz, color, invalidate]);
  const size = radius * 4.5;
  return (
    <Billboard position={xyz}>
      <mesh geometry={geometry} scale={size * 1.35} renderOrder={4} position={[0, 0, -0.0005]}>
        <meshBasicMaterial color="#ffffff" depthTest={false} transparent />
      </mesh>
      <mesh geometry={geometry} scale={size} renderOrder={5}>
        <meshBasicMaterial color={color} depthTest={false} transparent />
      </mesh>
    </Billboard>
  );
}
