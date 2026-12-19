import { useFrame, type ThreeEvent } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import {
  AdditiveBlending,
  Color,
  InstancedMesh,
  Matrix4,
  MeshBasicMaterial,
  Quaternion,
  SphereGeometry,
  Vector3,
} from "three";
import type { ComponentVisual } from "../visual/types";
import { DIM, LAYERS } from "../sensitivity";
import type { SceneSelection } from "./sceneTypes";
import { getRenderSettings } from "../render/renderSettingsStore";
import { MISSING_COLOR, rmsRgb, signedRgb } from "../inspection/scaleMap";

const _mat = new Matrix4();
const _color = new Color();
const _scale = new Vector3();
const _pos = new Vector3();
const _q = new Quaternion();

function colorFor(c: ComponentVisual, baseHex: string): Color {
  if (c.missing) return _color.setRGB(MISSING_COLOR.r, MISSING_COLOR.g, MISSING_COLOR.b);
  if (c.intensity != null) {
    const rgb = c.signed === false ? rmsRgb(c.intensity) : signedRgb(c.activation, c.intensity);
    _color.setRGB(rgb[0], rgb[1], rgb[2]);
    if (c.role === "selected") _color.offsetHSL(0, 0, 0.18);
    return _color;
  }
  if (c.role === "selected") return _color.set("#ffffff");
  if (c.role === "incoming") return _color.set("#2dd4bf");
  if (c.role === "outgoing") return _color.set("#fbbf24");
  if (c.layerTint === "cyan") return _color.setHSL(0.48, 0.85, 0.55);
  if (c.layerTint === "amber") return _color.setHSL(0.1, 0.9, 0.58);
  _color.set(baseHex);
  const mag = Math.min(1, Math.abs(c.activation) * 0.12);
  return _color.offsetHSL(0, 0, mag * 0.15);
}

function layoutKey(components: ComponentVisual[]): string {
  if (components.length === 0) return "0";
  const a = components[0];
  const b = components[components.length - 1];
  return `${components.length}:${a.layer}:${a.dim}:${a.position.join(",")}:${b.position.join(",")}`;
}

export function ComponentField({
  components,
  onSelect,
  renderOrder = 0,
  muted = false,
}: {
  components: ComponentVisual[];
  onSelect: (sel: SceneSelection) => void;
  renderOrder?: number;
  muted?: boolean;
}) {
  const coreRef = useRef<InstancedMesh>(null);
  const glowRef = useRef<InstancedMesh>(null);
  const layoutRef = useRef<string>("");
  const coreGeo = useMemo(() => new SphereGeometry(1, 10, 10), []);
  const glowGeo = useMemo(() => new SphereGeometry(1, 8, 8), []);
  const coreMat = useMemo(
    () => new MeshBasicMaterial({ transparent: true, depthWrite: true, toneMapped: false }),
    [],
  );
  const glowMat = useMemo(
    () =>
      new MeshBasicMaterial({
        transparent: true,
        depthWrite: false,
        blending: AdditiveBlending,
        toneMapped: false,
      }),
    [],
  );
  const capacity = LAYERS * DIM;

  useEffect(() => {
    const core = coreRef.current;
    const glow = glowRef.current;
    if (!core || !glow) return;
    core.count = components.length;
    glow.count = components.length;
    const n = getRenderSettings().nodes;
    const key = layoutKey(components);
    const rewriteLayout = layoutRef.current !== key;
    layoutRef.current = key;
    for (let k = 0; k < components.length; k++) {
      const c = components[k];
      const col = colorFor(c, n.baseColor);
      const inactive = c.role === "background";
      let r = n.radius;
      if (c.role === "selected") r = n.selectedSize;
      else if (c.role === "incoming" || c.role === "outgoing") r = n.radius * 1.25;
      const glowS = r * n.haloRadius;
      col.multiplyScalar(c.role === "selected" ? n.selectedBright : n.emissive);
      if (inactive) col.multiplyScalar(n.inactiveOpacity);
      if (muted) col.multiplyScalar(0.12);
      if (rewriteLayout) {
        _pos.set(c.position[0], c.position[1], c.position[2]);
        _scale.set(r, r, r);
        _mat.compose(_pos, _q, _scale);
        core.setMatrixAt(k, _mat);
        _scale.set(glowS, glowS, glowS);
        _mat.compose(_pos, _q, _scale);
        glow.setMatrixAt(k, _mat);
      }
      core.setColorAt(k, col);
      const gc = col.clone().multiplyScalar(n.haloIntensity);
      glow.setColorAt(k, gc);
    }
    if (rewriteLayout) {
      core.instanceMatrix.needsUpdate = true;
      glow.instanceMatrix.needsUpdate = true;
    }
    if (core.instanceColor) core.instanceColor.needsUpdate = true;
    if (glow.instanceColor) glow.instanceColor.needsUpdate = true;
  }, [components, muted]);

  useFrame(() => {
    const n = getRenderSettings().nodes;
    glowMat.opacity = n.haloIntensity;
  });

  const handleClick = (ev: ThreeEvent<MouseEvent>) => {
    ev.stopPropagation();
    const id = ev.instanceId;
    if (id === undefined || id < 0) return;
    const hit = components[id];
    if (!hit) return;
    onSelect({ layer: hit.layer, dim: hit.dim });
  };

  return (
    <group>
      <instancedMesh
        userData={{ navPoints: components }}
        ref={glowRef}
        args={[glowGeo, glowMat, capacity]}
        frustumCulled={false}
        renderOrder={renderOrder}
      />
      <instancedMesh
        userData={{ navPoints: components }}
        ref={coreRef}
        args={[coreGeo, coreMat, capacity]}
        onClick={handleClick}
        frustumCulled={false}
        renderOrder={renderOrder}
      />
    </group>
  );
}
