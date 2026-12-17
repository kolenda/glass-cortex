import { OrthographicCamera, PerspectiveCamera, Vector3 } from "three";
import { LAYER_COUNT, panelCornerPoints, sceneFocus } from "./layoutRuntime.ts";
import { getRenderSettings } from "../render/renderSettingsStore.ts";

export function diagnosticView(query: string) {
  const view = new URLSearchParams(query).get("ortho");
  return view === "top" || view === "side" || view === "x" ? view : null;
}

function corners() {
  return Array.from({ length: LAYER_COUNT }, (_, i) => panelCornerPoints(i)).flat();
}

export function frameOrtho(camera: OrthographicCamera, aspect: number,
  view: NonNullable<ReturnType<typeof diagnosticView>>) {
  camera.position.set(view === "x" ? 30 : 0, view === "top" ? 30 : 0, view === "side" ? 30 : 0);
  camera.up.set(0, view === "top" ? 0 : 1, view === "top" ? -1 : 0);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  const half = Math.max(...corners().map(p => {
    p.applyMatrix4(camera.matrixWorldInverse);
    return Math.max(Math.abs(p.x) / aspect, Math.abs(p.y));
  })) / 0.9;
  camera.left = -half * aspect;
  camera.right = half * aspect;
  camera.top = half;
  camera.bottom = -half;
  camera.updateProjectionMatrix();
}

export function framePerspectiveCamera(camera: PerspectiveCamera, aspect: number) {
  const c = getRenderSettings().camera;
  const target = sceneFocus();
  const yaw = c.yawDeg * Math.PI / 180;
  const pitch = c.pitchDeg * Math.PI / 180;
  const back = new Vector3().setFromSphericalCoords(1, Math.PI / 2 - pitch, yaw);
  const right = new Vector3().crossVectors(camera.up, back).normalize();
  const up = new Vector3().crossVectors(back, right);
  camera.aspect = aspect;
  camera.fov = c.fov;
  const slope = Math.tan(camera.getEffectiveFOV() * Math.PI / 360) * c.autoFitPadding;
  // Each corner must fit both half-frustum bounds at its own depth.
  const distance = c.useManual ? c.distance : Math.max(3, ...corners().map(p => {
    p.sub(target);
    return p.dot(back) + Math.max(Math.abs(p.dot(right)) / aspect, Math.abs(p.dot(up))) / slope;
  }));
  camera.position.copy(target).addScaledVector(back, distance);
  camera.lookAt(target);
  camera.near = 0.05;
  camera.far = Math.max(200, distance * 10);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
}

/** Same yaw/pitch as Fibers. `padding` < 1 keeps a margin inside the frustum. */
export function frameSubjectPerspective(
  camera: PerspectiveCamera,
  aspect: number,
  target: Vector3,
  subjectCorners: Vector3[],
  padding = 0.9,
): number {
  const c = getRenderSettings().camera;
  const yaw = c.yawDeg * Math.PI / 180;
  const pitch = c.pitchDeg * Math.PI / 180;
  const back = new Vector3().setFromSphericalCoords(1, Math.PI / 2 - pitch, yaw);
  camera.up.set(0, 1, 0);
  const right = new Vector3().crossVectors(camera.up, back).normalize();
  const up = new Vector3().crossVectors(back, right);
  camera.aspect = aspect;
  camera.fov = c.fov;
  camera.updateProjectionMatrix();
  const slope = Math.tan((camera.fov * Math.PI) / 360) * padding;
  let distance = 3.2;
  for (const corner of subjectCorners) {
    const rel = corner.clone().sub(target);
    const along = rel.dot(back);
    const ox = Math.abs(rel.dot(right)) / Math.max(aspect, 0.25);
    const oy = Math.abs(rel.dot(up));
    distance = Math.max(distance, along + Math.max(ox, oy) / Math.max(slope, 1e-3));
  }
  camera.position.copy(target).addScaledVector(back, distance);
  camera.near = 0.05;
  camera.far = Math.max(240, distance * 12);
  camera.lookAt(target);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  return distance;
}
