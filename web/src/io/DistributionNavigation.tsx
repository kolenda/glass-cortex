import {ioBounds} from "../scene/ioFraming";
import { useEffect, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { Box3, PerspectiveCamera, Vector3 } from "three";
import { captureView, restoreView, explorerViewCamera } from "../scene/explorerZoom";
import { distOverlayInsets, frameOrientedPerspective, vocabUserOrbit } from "./vocabularyCamera";
import {
  DIST_VIEWS,
  distributionFitCornersFromRange,
  type DistView,
} from "./distributionField";
import { vocabLocalPosition } from "./vocabularyGridLayout";

function boxCorners(box: Box3): Vector3[] {
  const { min, max } = box;
  return [
    new Vector3(min.x, min.y, min.z),
    new Vector3(max.x, min.y, min.z),
    new Vector3(max.x, max.y, min.z),
    new Vector3(min.x, max.y, min.z),
    new Vector3(min.x, min.y, max.z),
    new Vector3(max.x, min.y, max.z),
    new Vector3(max.x, max.y, max.z),
    new Vector3(min.x, max.y, max.z),
  ];
}

function measureInsets(gl: { domElement: HTMLElement }) {
  const canvas = gl.domElement.getBoundingClientRect();
  const chrome = document.querySelector("[data-testid='distribution-chrome']")?.getBoundingClientRect() ?? null;
  return distOverlayInsets(canvas, chrome);
}

type Props = {
  enabled: boolean;
  fitToken: number;
  view: DistView;
  heights: Float32Array | null;
  fitMinZ: number;
  fitMaxZ: number;
  visualScaleKey: string;
  focusId: number | null;
  selected: number | null;
  onFocusDone?: () => void;
};

export function DistributionNavigation({
  enabled,
  fitToken,
  view,
  heights,
  fitMinZ,
  fitMaxZ,
  visualScaleKey,
  focusId,
  selected,
  onFocusDone,
}: Props) {
  const { camera, controls, gl, size } = useThree();
  const cam = camera as PerspectiveCamera;
  const ctl = controls as { target: Vector3; update: () => void } | null;
  const painted = useRef(false);
  const lastFit = useRef(-1);
  const lastView = useRef<DistView | null>(null);
  const lastScale = useRef<string | null>(null);
  const lastFocus = useRef<number | null>(null);
  const lastSize = useRef(`${size.width}x${size.height}`);

  useEffect(()=>{if(enabled)ioBounds(cam,distributionFitCornersFromRange(fitMinZ,fitMaxZ),()=>measureInsets(gl))},[cam,gl,enabled,fitMinZ,fitMaxZ]);
  function applyPose(look: Vector3) {
    if (!ctl) return;
    ctl.target.copy(look);
    ctl.update?.();
    explorerViewCamera.current=captureView(cam,ctl,"DistributionNavigation");
  }

  function fitAll() {
    if (!ctl) return;
    const insets = measureInsets(gl);
    const ori = DIST_VIEWS[view];
    const corners = distributionFitCornersFromRange(fitMinZ, fitMaxZ);
    const target = new Vector3(0, 0, (fitMinZ + fitMaxZ) * 0.5);
    const { look } = frameOrientedPerspective(cam, insets, target, corners, ori.yaw, ori.pitch, ori.fov, 0.94);
    vocabUserOrbit.active = false;
    applyPose(look);
    const w = window as Window & {
      __gcDistCamera?: { position: number[]; target: number[]; view: DistView };
    };
    w.__gcDistCamera = {
      position: cam.position.toArray(),
      target: ctl.target.toArray(),
      view,
    };
  }

  function focusToken(id: number) {
    if (!ctl) return;
    const [x, y] = vocabLocalPosition(id);
    const z = heights?.[id] ?? 0;
    const target = new Vector3(x, y, z);
    const half = 0.32;
    const box = new Box3(
      new Vector3(x - half, y - half, Math.min(0, z) - 0.2),
      new Vector3(x + half, y + half, Math.max(0, z) + 0.2),
    );
    const insets = measureInsets(gl);
    const ori = DIST_VIEWS[view];
    const { look } = frameOrientedPerspective(cam, insets, target, boxCorners(box), ori.yaw, ori.pitch, ori.fov, 0.94);
    vocabUserOrbit.active = false;
    applyPose(look);
  }

  useEffect(() => {
    if (!enabled) return;
    if (!explorerViewCamera.suspended && explorerViewCamera.current) {
      explorerViewCamera.suspended = explorerViewCamera.current;
    }
    return () => {

      explorerViewCamera.suspended = null;
      vocabUserOrbit.active = false;
    };
  }, [enabled]);

  useEffect(() => {
    if (!enabled || !ctl) return;
    const scaleChanged = lastScale.current !== visualScaleKey;
    const shouldFit =
      lastFit.current !== fitToken ||
      lastView.current !== view ||
      (scaleChanged && !vocabUserOrbit.active);
    lastFit.current = fitToken;
    lastView.current = view;
    lastScale.current = visualScaleKey;
    if (explorerViewCamera.restore) {
      const pose = explorerViewCamera.restore;
      explorerViewCamera.restore = null;
      restoreView(cam,ctl,pose);vocabUserOrbit.active=true;
      return;
    }
    if (shouldFit) {
      fitAll();
      const frame = requestAnimationFrame(fitAll);
      return () => cancelAnimationFrame(frame);
    }
  }, [enabled, fitToken, view, visualScaleKey, cam, ctl, fitMinZ, fitMaxZ]);

  useEffect(() => {
    if (!enabled || !ctl) return;
    const key = `${size.width}x${size.height}`;
    if (key === lastSize.current) return;
    lastSize.current = key;
    if (!vocabUserOrbit.active) fitAll();
  }, [enabled, size.width, size.height, ctl]);

  useEffect(() => {
    if (!enabled || focusId == null || focusId === lastFocus.current) return;
    lastFocus.current = focusId;
    focusToken(focusId);
    onFocusDone?.();
  }, [enabled, focusId, onFocusDone, heights]);

  useEffect(() => {
    if (!enabled || !ctl) return;
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.closest("input,textarea,select")) return;
      if ((e.key === "Enter" || e.key.toLowerCase() === "f") && selected != null) {
        e.preventDefault();
        focusToken(selected);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
    };
  }, [enabled, cam, ctl, gl, selected, heights]);

  useFrame(() => {
    if (!enabled || !ctl) return;
    painted.current = true;
    explorerViewCamera.current=captureView(cam,ctl,"DistributionNavigation");
    const w = window as Window & {
      __gcDistCamera?: { position: number[]; target: number[]; view: DistView };
    };
    w.__gcDistCamera = {
      position: cam.position.toArray(),
      target: ctl.target.toArray(),
      view,
    };
  });

  return null;
}
