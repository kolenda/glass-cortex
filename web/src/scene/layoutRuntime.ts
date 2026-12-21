import { Quaternion, Vector3 } from "three";
import { gridPos } from "../sensitivity.ts";
import { getRenderSettings } from "../render/renderSettingsStore.ts";

const up = new Vector3(0, 1, 0);
export const LAYER_COUNT = 5;

export function panelOrigin(layer: number): Vector3 {
  const p = getRenderSettings().panels;
  const x = (layer - 2) * p.spacingX;
  const parallel = p.parallelLayers !== false;
  const z = parallel ? 0 : (2 - layer) * p.zDelta;
  return new Vector3(x, 0, z);
}

export function panelQuaternion(layer: number): Quaternion {
  const panels = getRenderSettings().panels;
  // Local +X maps to +Z. The broad faces of BoxGeometry start in XY.
  const yaw = panels.parallelLayers ? -90 : panels.rotationsDeg[layer];
  return new Quaternion().setFromAxisAngle(up, yaw * Math.PI / 180);
}

export function localToWorld(layer: number, local: Vector3): Vector3 {
  return local.clone().applyQuaternion(panelQuaternion(layer)).add(panelOrigin(layer));
}

export function dimWorld(layer: number, dim: number): Vector3 {
  const panels = getRenderSettings().panels;
  const { row, col } = gridPos(dim);
  const lx = (col - 3.5) * (panels.width / 8);
  const ly = (3.5 - row) * (panels.height / 8);
  return localToWorld(layer, new Vector3(lx, ly, 0));
}

export function sceneFocus(): Vector3 {
  const c = getRenderSettings().camera;
  return new Vector3(c.targetX, c.targetY, c.targetZ);
}

export function fiberControl(
  a: Vector3,
  b: Vector3,
  sourceLayer: number,
  targetLayer: number,
  sourceDim: number,
  targetDim: number,
): Vector3 {
  const f = getRenderSettings().fibers;
  const mid = a.clone().lerp(b, 0.5);
  const hop = targetLayer - sourceLayer;
  const fan = ((sourceDim * 17 + targetDim * 31) % 11) - 5;
  const curv = f.curvature;
  const bs = f.bundleStrength;
  const sp = f.bundleSpread;
  if (hop > 1) {
    mid.y += (0.85 + hop * 0.45) * curv * bs;
    mid.z += fan * 0.04 * sp;
  } else {
    mid.y += (0.15 + fan * 0.03) * curv * bs;
    mid.x += fan * 0.025 * sp;
  }
  return mid;
}

export function panelCornerPoints(layer: number): Vector3[] {
  const panels = getRenderSettings().panels;
  const o = panelOrigin(layer);
  const q = panelQuaternion(layer);
  const hw = panels.width / 2;
  const hh = panels.height / 2;
  const locals = [
    new Vector3(-hw, -hh, 0),
    new Vector3(hw, -hh, 0),
    new Vector3(hw, hh, 0),
    new Vector3(-hw, hh, 0),
    new Vector3(-hw, -hh - 0.35, 0),
    new Vector3(hw, hh + 0.35, 0),
  ];
  return locals.map((l) => l.clone().applyQuaternion(q).add(o));
}