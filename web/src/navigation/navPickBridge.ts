import type { PerspectiveCamera } from "three";
import type { Scene } from "three";
import { pickNavHits, type NavPickResult } from "./navPick";

type PickFn = (clientX: number, clientY: number) => NavPickResult;

let pickImpl: PickFn | null = null;

export function registerNavPickBridge(
  camera: PerspectiveCamera,
  scene: Scene,
  canvas: HTMLCanvasElement,
): void {
  pickImpl = (x, y) => pickNavHits(camera, scene, canvas, x, y);
}

export function unregisterNavPickBridge(): void {
  pickImpl = null;
}

export function runNavPick(clientX: number, clientY: number): NavPickResult {
  if (!pickImpl) return { status: "not_performed", reason: "pick bridge not registered" };
  return pickImpl(clientX, clientY);
}