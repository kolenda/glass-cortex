import type { ExplorerLod } from "./explorerLayout.ts";

/** User-zoom factor (fitted distance / current). Inside the band, LOD stays. */
export const ZOOM_IN = 1.28;
export const ZOOM_OUT = 0.78;

export const explorerCameraEpoch = { fit: 0, suppress: false };

export type ExplorerCamSnap = {
  position: [number, number, number];
  target: [number, number, number];
};

/** Latest orbit pose, and a one-shot restore consumed by ExplorerCameraFit. */
export const explorerViewCamera: {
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
