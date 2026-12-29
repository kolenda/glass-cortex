import {fittedFill} from "../scene/ioFraming.ts";
import { PerspectiveCamera, Vector3 } from "three";
import { vocabLocalPosition, vocabPanelCornerLocals } from "./vocabularyGridLayout.ts";

/** Nearly perpendicular to the XY vocabulary plane; a small perspective remains. */
export const VOCAB_YAW_DEG = 8;
export const VOCAB_PITCH_DEG = 12;
export const VOCAB_FOV_DEG = 24;

const _back = new Vector3();
const _right = new Vector3();
const _up = new Vector3();
const _look = new Vector3();
const _rel = new Vector3();
const _ndc = new Vector3();

export type ViewportInsets = {
  width: number;
  height: number;
  top: number;
  bottom: number;
  left: number;
  right: number;
};

export function vocabOverlayInsets(
  canvas: { width: number; height: number; top: number; left: number },
  chrome: { top: number; left: number; bottom: number; right: number } | null,
  margin = 16,
): ViewportInsets {
  const topFromChrome = chrome ? Math.max(0, chrome.bottom - canvas.top) + 10 : 0;
  const top = Math.min(Math.max(margin, topFromChrome), canvas.height * 0.45);
  return {
    width: canvas.width,
    height: canvas.height,
    top,
    bottom: margin,
    left: margin,
    right: margin,
  };
}

export function distOverlayInsets(
  canvas: { width: number; height: number; top: number; left: number },
  chrome: { top: number; left: number; bottom: number; right: number } | null,
): ViewportInsets {
  return vocabOverlayInsets(canvas, chrome, 8);
}

export function frameOrientedPerspective(
  camera: PerspectiveCamera,
  insets: ViewportInsets,
  target: Vector3,
  corners: Vector3[],
  yawDeg: number,
  pitchDeg: number,
  fovDeg: number,
  distanceScale = 1,
): { distance: number; look: Vector3 } {
  const aspect = insets.width / Math.max(insets.height, 1);
  const usableW = Math.max(64, insets.width - insets.left - insets.right);
  const usableH = Math.max(64, insets.height - insets.top - insets.bottom);
  const yaw = (yawDeg * Math.PI) / 180;
  const pitch = (pitchDeg * Math.PI) / 180;
  _back.setFromSphericalCoords(1, Math.PI / 2 - pitch, yaw);
  camera.up.set(0, 1, 0);
  _right.crossVectors(camera.up, _back).normalize();
  _up.crossVectors(_back, _right);
  camera.aspect = aspect;
  camera.fov = fovDeg;
  camera.updateProjectionMatrix();
  const vSlope = Math.tan((camera.fov * Math.PI) / 360);
  const hSlope = vSlope * aspect;
  const ndcLimitX = usableW / insets.width;
  const ndcLimitY = usableH / insets.height;
  let distance = 2.4;
  for (const corner of corners) {
    _rel.copy(corner).sub(target);
    const along = _rel.dot(_back);
    const ox = Math.abs(_rel.dot(_right));
    const oy = Math.abs(_rel.dot(_up));
    distance = Math.max(
      distance,
      along + ox / Math.max(hSlope * ndcLimitX, 1e-4),
      along + oy / Math.max(vSlope * ndcLimitY, 1e-4),
    );
  }
  const usableCx = insets.left + usableW / 2;
  const usableCy = insets.top + usableH / 2;
  const ndcX = (usableCx / insets.width) * 2 - 1;
  const ndcY = 1 - (usableCy / insets.height) * 2;
  distance *= distanceScale;
  const halfH = distance * vSlope;
  const halfW = halfH * aspect;
  _look.copy(target).addScaledVector(_right, -ndcX * halfW).addScaledVector(_up, -ndcY * halfH);
  camera.position.copy(_look).addScaledVector(_back, distance);
  camera.near = 0.08;
  camera.far = Math.max(240, distance * 12);
  camera.lookAt(_look);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const projected=corners.map(p=>p.clone().project(camera));
  const span=(axis:"x"|"y")=>{
    const values=projected.map(p=>p[axis]);
    return Math.max(...values)-Math.min(...values);
  };
  fittedFill.set(camera,Math.max(span("x")*insets.width/(2*usableW),span("y")*insets.height/(2*usableH)));
  return { distance, look: _look.clone() };
}

export function frameVocabularyPerspective(
  camera: PerspectiveCamera,
  insets: ViewportInsets,
  target = new Vector3(0, 0, 0),
  corners: Vector3[] = vocabPanelCornerLocals(),
): { distance: number; look: Vector3 } {
  return frameOrientedPerspective(camera, insets, target, corners, VOCAB_YAW_DEG, VOCAB_PITCH_DEG, VOCAB_FOV_DEG);
}

export function projectToCanvas(
  world: Vector3,
  camera: PerspectiveCamera,
  width: number,
  height: number,
): { x: number; y: number; ndcZ: number; visible: boolean } {
  _ndc.copy(world).project(camera);
  return {
    x: (_ndc.x * 0.5 + 0.5) * width,
    y: (-_ndc.y * 0.5 + 0.5) * height,
    ndcZ: _ndc.z,
    visible: Math.abs(_ndc.x) <= 1.12 && Math.abs(_ndc.y) <= 1.12 && _ndc.z <= 1 && _ndc.z >= -1,
  };
}

export function projectedCellSizePx(camera: PerspectiveCamera, width: number, height: number): number {
  const a = new Vector3(...vocabLocalPosition(0)).project(camera);
  const b = new Vector3(...vocabLocalPosition(1)).project(camera);
  const dx = ((b.x - a.x) * 0.5) * width;
  const dy = ((b.y - a.y) * 0.5) * height;
  return Math.hypot(dx, dy);
}

export const vocabUserOrbit = { active: false };
