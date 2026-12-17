import { useFrame } from "@react-three/fiber";
import { useMemo } from "react";
import { DoubleSide, ShaderMaterial } from "three";
import { getRenderSettings } from "../render/renderSettingsStore";

const floorVertex = /* glsl */ `
varying vec3 vPos;
void main() {
  vPos = (modelMatrix * vec4(position, 1.0)).xyz;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const floorFragment = /* glsl */ `
precision highp float;
uniform float uGridOpacity;
varying vec3 vPos;
void main() {
  vec2 p = vPos.xz;
  float grid = min(
    smoothstep(0.92, 1.0, abs(sin(p.x * 3.1415))),
    smoothstep(0.92, 1.0, abs(sin(p.y * 3.1415)))
  );
  float fade = exp(-length(p) * 0.045);
  float line = grid * fade * uGridOpacity;
  vec3 col = vec3(0.02, 0.05, 0.09) * (1.0 + fade * 0.4);
  col += vec3(0.08, 0.2, 0.35) * line;
  float streak = exp(-abs(p.x + p.y * 0.3) * 0.15) * 0.04;
  col += vec3(0.15, 0.35, 0.5) * streak * fade;
  gl_FragColor = vec4(col, 0.92);
}
`;

export function GlassFloor() {
  const mat = useMemo(
    () =>
      new ShaderMaterial({
        vertexShader: floorVertex,
        fragmentShader: floorFragment,
        transparent: true,
        depthWrite: true,
        side: DoubleSide,
        uniforms: { uGridOpacity: { value: 0.35 } },
      }),
    [],
  );

  useFrame(() => {
    const e = getRenderSettings().environment;
    mat.uniforms.uGridOpacity.value = e.gridVisible ? e.gridOpacity : 0;
  });

  const visible = getRenderSettings().environment.floorVisible;
  if (!visible) return null;

  const h = getRenderSettings().panels.height;
  return (
    <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -h * 0.55, 0]} material={mat}>
      <planeGeometry args={[28, 28, 1, 1]} />
    </mesh>
  );
}