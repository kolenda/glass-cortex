import { useEffect, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { type PerspectiveCamera, Vector3 } from "three";
import { sceneFocus } from "./layoutRuntime";
import type { ExplorerLod } from "./explorerLayout";
import type { ModelNode } from "../inspection/modelGraph";
import { explorerCameraEpoch, nextLodFromZoom } from "./explorerZoom";

/** GC.3 semantic zoom thresholds (logical distance, hysteresis). */
const LOD01_IN = 0.52;
const LOD01_OUT = 0.38;
const LOD12_IN = 0.95;
const LOD12_OUT = 0.7;
const DWELL_MS = 150;

export type ExplorerCameraSnap = {
  position: [number, number, number];
  target: [number, number, number];
};

export type ExplorerNavFrame = {
  lod: ExplorerLod;
  expandedBlock: number | null;
  selectedNodeId: string | null;
  attHead: number;
  camera: ExplorerCameraSnap | null;
};

const MAX_HISTORY = 32;

export function projectLodRatio(distance: number, viewportHeight: number): number {
  const vh = Math.max(1, viewportHeight);
  const refTile = 3.2;
  return (refTile / distance) * (vh / 720);
}

export function nextLodState(
  prev: ExplorerLod,
  ratio: number,
  expandedLayer: number | null,
): ExplorerLod {
  if (expandedLayer !== null) {
    if (prev === 2 && ratio <= LOD12_OUT) return 1;
    if (prev <= 1 && ratio >= LOD12_IN) return 2;
    return prev;
  }
  if (prev === 0 && ratio >= LOD01_IN) return 1;
  if (prev === 1 && ratio <= LOD01_OUT) return 0;
  return prev;
}

export function useExplorerSemanticZoom(
  enabled: boolean,
  expandedLayer: number | null,
  lod: ExplorerLod,
  onLodChange: (lod: ExplorerLod) => void,
  holdLod = false,
) {
  const { camera, gl, controls } = useThree();
  const dwellRef = useRef<{ since: number; candidate: ExplorerLod | null }>({ since: 0, candidate: null });
  const gestureAt = useRef(0);
  const anchor = useRef<number | null>(null);
  const seenFit = useRef(explorerCameraEpoch.fit);
  const hold = useRef(false);

  useEffect(() => {
    const el = gl.domElement;
    const mark = () => {
      if (explorerCameraEpoch.suppress) return;
      gestureAt.current = performance.now();
    };
    const onTouch = (e: TouchEvent) => {
      if (e.touches.length >= 2) mark();
    };
    el.addEventListener("wheel", mark, { passive: true });
    el.addEventListener("touchmove", onTouch, { passive: true });
    return () => {
      el.removeEventListener("wheel", mark);
      el.removeEventListener("touchmove", onTouch);
    };
  }, [gl]);

  useFrame(() => {
    if (!enabled || holdLod) return;
    const target =
      controls && "target" in controls
        ? (controls as { target: Vector3 }).target
        : sceneFocus();
    const dist = Math.max(0.5, camera.position.distanceTo(target));

    if (explorerCameraEpoch.suppress || hold.current) {
      if (!explorerCameraEpoch.suppress && hold.current && explorerCameraEpoch.fit !== seenFit.current) {
        hold.current = false;
        seenFit.current = explorerCameraEpoch.fit;
        anchor.current = dist;
        gestureAt.current = 0;
        dwellRef.current = { since: 0, candidate: null };
      }
      return;
    }
    if (explorerCameraEpoch.fit !== seenFit.current) {
      seenFit.current = explorerCameraEpoch.fit;
      anchor.current = dist;
      gestureAt.current = 0;
      dwellRef.current = { since: 0, candidate: null };
      return;
    }
    if (anchor.current == null) {
      anchor.current = dist;
      return;
    }
    if (performance.now() - gestureAt.current > 560) return;

    const zoom = anchor.current / dist;
    const candidate = nextLodFromZoom(lod, zoom, expandedLayer);
    if (candidate === lod) {
      dwellRef.current = { since: 0, candidate: null };
      return;
    }
    const now = performance.now();
    if (dwellRef.current.candidate !== candidate) {
      dwellRef.current = { since: now, candidate };
      return;
    }
    if (now - dwellRef.current.since >= DWELL_MS) {
      hold.current = true;
      gestureAt.current = 0;
      onLodChange(candidate);
      dwellRef.current = { since: 0, candidate: null };
    }
  });
}

export function useExplorerHistory() {
  const stackRef = useRef<ExplorerNavFrame[]>([]);

  const push = (frame: ExplorerNavFrame) => {
    const s = stackRef.current;
    s.push(frame);
    if (s.length > MAX_HISTORY) s.shift();
  };

  const pop = (): ExplorerNavFrame | null => {
    if (stackRef.current.length <= 1) return null;
    stackRef.current.pop();
    return stackRef.current[stackRef.current.length - 1] ?? null;
  };

  const breadcrumbs = (current: ExplorerNavFrame): string[] => {
    const parts = ["Model"];
    if (current.expandedBlock !== null) parts.push(`L${current.expandedBlock}`);
    if (current.selectedNodeId) parts.push(current.selectedNodeId.split("/").pop() ?? current.selectedNodeId);
    if (current.attHead >= 0) parts.push(`H${current.attHead}`);
    return parts;
  };

  return { push, pop, breadcrumbs };
}

export function captureExplorerCamera(
  camera: PerspectiveCamera,
  controls: { target: Vector3 } | null,
): ExplorerCameraSnap {
  return {
    position: [camera.position.x, camera.position.y, camera.position.z],
    target: controls ? [controls.target.x, controls.target.y, controls.target.z] : [0, 0, 0],
  };
}

export function applyExplorerCamera(
  camera: THREE.PerspectiveCamera,
  controls: { target: { set: (x: number, y: number, z: number) => void } } | null,
  snap: ExplorerCameraSnap,
) {
  camera.position.set(snap.position[0], snap.position[1], snap.position[2]);
  if (controls) controls.target.set(snap.target[0], snap.target[1], snap.target[2]);
  camera.lookAt(snap.target[0], snap.target[1], snap.target[2]);
}

/** Navigate to a graph node (expand block, LOD2 for internals). */
export function navExpandNode(node: ModelNode, currentLod: ExplorerLod): {
  lod: ExplorerLod;
  expandedBlock: number | null;
} {
  if (node.kind === "group" && node.layer !== undefined) {
    return { lod: 2, expandedBlock: node.layer };
  }
  if (node.layer !== undefined) {
    return { lod: 2, expandedBlock: node.layer };
  }
  return { lod: currentLod, expandedBlock: null };
}