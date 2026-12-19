import type { Camera, PerspectiveCamera } from "three";

export type CameraPose = {
  projection: "perspective" | "orthographic";
  position: [number, number, number];
  quaternion: [number, number, number, number];
  up: [number, number, number];
  target: [number, number, number] | null;
  pivot: [number, number, number] | null;
  distance: number | null;
  zoom: number;
  fov: number | null;
  aspect: number | null;
  near: number;
  far: number;
  controlsEnabled: boolean | null;
  dampingEnabled: boolean | null;
  dampingFactor: number | null;
};

export function captureCameraPose(
  camera: Camera,
  controls: {
    target?: { x: number; y: number; z: number };
    enabled?: boolean;
    enableDamping?: boolean;
    dampingFactor?: number;
  } | null,
): CameraPose {
  const persp = (camera as PerspectiveCamera).isPerspectiveCamera;
  const tgt = controls?.target;
  const target = tgt ? [tgt.x, tgt.y, tgt.z] as [number, number, number] : null;
  const pivot = target;
  const distance =
    target != null
      ? Math.hypot(camera.position.x - target[0], camera.position.y - target[1], camera.position.z - target[2])
      : null;
  return {
    projection: persp ? "perspective" : "orthographic",
    position: [camera.position.x, camera.position.y, camera.position.z],
    quaternion: [camera.quaternion.x, camera.quaternion.y, camera.quaternion.z, camera.quaternion.w],
    up: [camera.up.x, camera.up.y, camera.up.z],
    target,
    pivot,
    distance,
    zoom: (camera as PerspectiveCamera).zoom,
    fov: persp ? (camera as PerspectiveCamera).fov : null,
    aspect: persp ? (camera as PerspectiveCamera).aspect : null,
    near: (camera as PerspectiveCamera).near,
    far: (camera as PerspectiveCamera).far,
    controlsEnabled: controls?.enabled ?? null,
    dampingEnabled: controls?.enableDamping ?? null,
    dampingFactor: controls?.dampingFactor ?? null,
  };
}

export function poseSignature(p: CameraPose): string {
  return [
    p.projection,
    ...p.position.map((n) => n.toFixed(5)),
    ...p.quaternion.map((n) => n.toFixed(5)),
    ...(p.target ?? []).map((n) => n.toFixed(5)),
    p.fov?.toFixed(3),
    p.zoom.toFixed(4),
    p.near.toFixed(4),
    p.far.toFixed(2),
  ].join("|");
}