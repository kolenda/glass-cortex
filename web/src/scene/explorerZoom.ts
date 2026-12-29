import {fittedFill} from "./ioFraming.ts";
import type {PerspectiveCamera,Vector3} from "three";
import type { ExplorerLod } from "./explorerLayout.ts";

/** User-zoom factor (fitted distance / current). Inside the band, LOD stays. */
export const ZOOM_IN = 1.28;
export const ZOOM_OUT = 0.78;

export const explorerCameraEpoch = { fit: 0, suppress: false };

export type ExplorerCamSnap = {
  fov:number;
  quaternion:[number,number,number,number];
  up:[number,number,number];
  zoom:number;near:number;far:number;qFit:number;
  minDistance:number;maxDistance:number;
  context:string;
  position: [number, number, number];
  target: [number, number, number];
};

type Controller={target:Vector3;update:()=>void;minDistance?:number;maxDistance?:number};
export function captureView(cam:PerspectiveCamera,ctl:Controller,context:string,qFit=fittedFill.get(cam)??1):ExplorerCamSnap{
  return {context,qFit,position:cam.position.toArray(),target:ctl.target.toArray(),up:cam.up.toArray(),
    quaternion:cam.quaternion.toArray(),zoom:cam.zoom,fov:cam.fov,near:cam.near,far:cam.far,
    minDistance:ctl.minDistance??.5,maxDistance:ctl.maxDistance??800};
}
export function restoreView(cam:PerspectiveCamera,ctl:Controller,p:ExplorerCamSnap){
  fittedFill.set(cam,p.qFit);
  cam.up.fromArray(p.up);cam.position.fromArray(p.position);ctl.target.fromArray(p.target);
  cam.fov=p.fov;cam.zoom=p.zoom;cam.near=p.near;cam.far=p.far;
  ctl.minDistance=p.minDistance;ctl.maxDistance=p.maxDistance;
  cam.updateProjectionMatrix();ctl.update();
  cam.quaternion.fromArray(p.quaternion);cam.updateMatrixWorld();
  explorerViewCamera.current=p;
}

/** Latest orbit pose, and a one-shot restore consumed by ExplorerCameraFit. */
export const explorerViewCamera: {
  focus?:string;
  skipEntrance?:boolean;
  current: ExplorerCamSnap | null;
  restore: ExplorerCamSnap | null;
  /** Explorer pose parked while Vocabulary 3D owns the shared camera. */
  suspended: ExplorerCamSnap | null;
} = { current: null, restore: null, suspended: null };

export function markExplorerCameraFit() {
  explorerCameraEpoch.fit += 1;
  explorerCameraEpoch.suppress = true;
}

export function releaseExplorerCameraFit() {
  explorerCameraEpoch.suppress = false;
}

/**
 * Semantic zoom relative to the last camera fit.
 * A fitted view is zoom=1 and must not change LOD.
 * An expanded block only moves between LOD1 and LOD2.
 */
export function nextLodFromZoom(
  prev: ExplorerLod,
  zoom: number,
  expandedLayer: number | null,
): ExplorerLod {
  const into = zoom >= ZOOM_IN;
  const out = zoom <= ZOOM_OUT;
  if (expandedLayer !== null) {
    if (prev < 2 && into) return 2;
    if (prev === 2 && out) return 1;
    return prev;
  }
  if (prev === 0 && into) return 1;
  if (prev === 1 && out) return 0;
  return prev;
}
