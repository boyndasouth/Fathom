// M6a: the error explorer's 3D part (state and requests: useErrorExplorer.ts). The explanation comes from
// python/fathom/explain.py and uses ALL columns (never the 3D squeeze); the 3D part only draws thin
// lines from the explained row to its 5 most similar training rows, plus faint "ghost" points for
// rows that aren't among the drawn points (under 10 extra instances: Iris Xe budget is untouched).
import { useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { LinkPoint } from "../data/errors";

// ---------------------------------------------------------------- 3D: links to similar rows

const LINK_COLOR = "#ffffff";

/**
 * Thin lines from the explained row to each neighbour, and faint ghost points for any of them
 * (including the row itself) that aren't drawn. Positions are in the PCA view's unit cube.
 */
export function NeighbourLinks({ origin, targets, radius }: { origin: LinkPoint; targets: LinkPoint[]; radius: number }) {
  const invalidate = useThree((s) => s.invalidate);
  const lineGeometry = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const pos: number[] = [];
    for (const t of targets) pos.push(...origin.xyz, ...t.xyz);
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    return g;
  }, [origin, targets]);
  const ghosts = useMemo(() => [origin, ...targets].filter((p) => p.index === null), [origin, targets]);
  const ghostGeometry = useMemo(() => new THREE.IcosahedronGeometry(1, 1), []);
  const ghostRef = useRef<THREE.InstancedMesh>(null);
  useEffect(() => () => lineGeometry.dispose(), [lineGeometry]);
  useEffect(() => () => ghostGeometry.dispose(), [ghostGeometry]);

  useLayoutEffect(() => {
    const mesh = ghostRef.current;
    if (mesh) {
      const m = new THREE.Matrix4();
      ghosts.forEach((p, j) => {
        const r = radius * (p === origin ? 1.6 : 1.2);
        m.makeScale(r, r, r).setPosition(...p.xyz);
        mesh.setMatrixAt(j, m);
      });
      mesh.count = ghosts.length;
      mesh.instanceMatrix.needsUpdate = true;
    }
    invalidate();
  }, [ghosts, origin, radius, invalidate]);
  useEffect(() => () => invalidate(), [invalidate]); // redraw once more when the links go away

  return (
    <>
      <lineSegments geometry={lineGeometry} renderOrder={3}>
        <lineBasicMaterial color={LINK_COLOR} transparent opacity={0.75} depthTest={false} />
      </lineSegments>
      <instancedMesh ref={ghostRef} args={[ghostGeometry, undefined, 6]} frustumCulled={false} renderOrder={3}>
        <meshBasicMaterial color={LINK_COLOR} transparent opacity={0.3} wireframe />
      </instancedMesh>
    </>
  );
}
