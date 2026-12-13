// M9b: the sonar ping and training pulse, done in the points' shader so no per-instance data is
// rewritten during the animation. The reveal formula mirrors revealAt() in src/data/sonar.ts.
import * as THREE from "three";

export interface SonarUniforms {
  [name: string]: THREE.IUniform<number>;
  /** Ring radius (unit-cube space). Large when no ping is running, so every point shows. */
  uFront: THREE.IUniform<number>;
  /** Width of the soft edge behind the ring. */
  uSoft: THREE.IUniform<number>;
  /** 1 while the ring sweeps (bright band at the ring), else 0. */
  uSweeping: THREE.IUniform<number>;
  /** Training pulse strength, 0..1. */
  uPulse: THREE.IUniform<number>;
}

/** "No animation" values: every point at full size, no glow. */
export const SONAR_IDLE_FRONT = 1e3;

export function createSonarUniforms(): SonarUniforms {
  return {
    uFront: { value: SONAR_IDLE_FRONT },
    uSoft: { value: 0.1 },
    uSweeping: { value: 0 },
    uPulse: { value: 0 },
  };
}

/**
 * Write new values into the uniforms. They are shared, mutable GPU state by design (three.js reads
 * them on every drawn frame), so the animation updates them in place instead of re-rendering React.
 */
export function setSonar(
  uniforms: SonarUniforms,
  values: Partial<Record<"front" | "soft" | "sweeping" | "pulse", number>>,
): void {
  if (values.front !== undefined) uniforms.uFront.value = values.front;
  if (values.soft !== undefined) uniforms.uSoft.value = values.soft;
  if (values.sweeping !== undefined) uniforms.uSweeping.value = values.sweeping;
  if (values.pulse !== undefined) uniforms.uPulse.value = values.pulse;
}

const VERTEX_HEAD = /* glsl */ `
uniform float uFront;
uniform float uSoft;
uniform float uSweeping;
uniform float uPulse;
varying float vSonarGlow;
`;

const VERTEX_BODY = /* glsl */ `
#include <begin_vertex>
#ifdef USE_INSTANCING
  float sonarD = length(instanceMatrix[3].xyz);
#else
  float sonarD = 0.0;
#endif
float sonarT = clamp((uFront - (sonarD - uSoft)) / uSoft, 0.0, 1.0);
float sonarReveal = sonarT * sonarT * (3.0 - 2.0 * sonarT);
vSonarGlow = (1.0 - smoothstep(0.0, uSoft * 1.5, abs(uFront - sonarD))) * uSweeping + 0.6 * uPulse;
transformed *= sonarReveal * (1.0 + 0.45 * uPulse);
`;

const FRAGMENT_BODY = /* glsl */ `
outgoingLight = mix(outgoingLight, vec3(0.78, 0.96, 1.0), clamp(vSonarGlow, 0.0, 1.0) * 0.8);
#include <opaque_fragment>
`;

/** Patch a Lambert material (the points' material) to read the sonar uniforms. */
export function withSonar(material: THREE.MeshLambertMaterial, uniforms: SonarUniforms): THREE.MeshLambertMaterial {
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = VERTEX_HEAD + shader.vertexShader.replace("#include <begin_vertex>", VERTEX_BODY);
    shader.fragmentShader =
      "varying float vSonarGlow;\n" + shader.fragmentShader.replace("#include <opaque_fragment>", FRAGMENT_BODY);
  };
  material.customProgramCacheKey = () => "fathom-sonar";
  return material;
}
