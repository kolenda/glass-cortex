import { useEffect, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { PerspectiveCamera, Vector3 } from "three";
import { explorerViewCamera } from "../scene/explorerZoom";
import { frameOrientedPerspective, vocabOverlayInsets, vocabUserOrbit } from "./vocabularyCamera";
import {
  EMBED_FOV_DEG,
  EMBED_PITCH_DEG,
  EMBED_YAW_DEG,
  embeddingFitCorners,
  stationCenter,
  stationCorners,
  type EmbedStation,
  type MatrixViewMode,
} from "./embeddingLayout";

function measureInsets(gl: { domElement: HTMLElement }) {
  const canvas = gl.domElement.getBoundingClientRect();
  const chrome = document.querySelector("[data-testid='embedding-chrome']")?.getBoundingClientRect() ?? null;
  return vocabOverlayInsets(canvas, chrome, 10);
}

type Props = {
  enabled: boolean;
  fitToken: number;
  resetToken: number;
  focusStation: EmbedStation | null;
  matrixMode: MatrixViewMode;
  onFocusDone?: () => void;
};

export function EmbeddingNavigation({ enabled, fitToken, resetToken, focusStation, matrixMode, onFocusDone }: Props) {
  const { camera, controls, gl, size } = useThree();
  const cam = camera as PerspectiveCamera;
  const ctl = controls as { target: Vector3; update: () => void } | null;
  const lastFit = useRef(-1);
  const lastReset = useRef(-1);
  const lastFocus = useRef<EmbedStation | null>(null);
  const lastMode = useRef(matrixMode);
  const lastSize = useRef(`${size.width}x${size.height}`);

  function applyPose(look: Vector3) {
    if (!ctl) return;
    ctl.target.copy(look);
    ctl.update?.();
    explorerViewCamera.current = {
      position: cam.position.toArray() as [number, number, number],
      target: ctl.target.toArray() as [number, number, number],
    };
    (window as Window & { __gcEmbedCamera?: { position: number[]; target: number[] } }).__gcEmbedCamera = {
      position: cam.position.toArray(),
      target: ctl.target.toArray(),
    };
  }

  function fitAll() {
    if (!ctl) return;
    const insets = measureInsets(gl);
    const corners = embeddingFitCorners(matrixMode);
    const target = new Vector3(-0.4, 0.45, 0.1);
    const { look } = frameOrientedPerspective(cam, insets, target, corners, EMBED_YAW_DEG, EMBED_PITCH_DEG, EMBED_FOV_DEG, 0.96);
    vocabUserOrbit.active = false;
    applyPose(look);
  }

  function focus(station: EmbedStation) {
    if (!ctl) return;
    const insets = measureInsets(gl);
    const { look } = frameOrientedPerspective(
      cam,
      insets,
      stationCenter(station),
      stationCorners(station, matrixMode),
      EMBED_YAW_DEG,
      EMBED_PITCH_DEG,
      EMBED_FOV_DEG,
      0.92,
    );
    vocabUserOrbit.active = false;
    applyPose(look);
  }

  useEffect(() => {
    if (!enabled) return;
    if (!explorerViewCamera.suspended && explorerViewCamera.current) {
      explorerViewCamera.suspended = explorerViewCamera.current;
    }
    return () => {
      if (!explorerViewCamera.restore && explorerViewCamera.suspended) {
        explorerViewCamera.restore = explorerViewCamera.suspended;
      }
      explorerViewCamera.suspended = null;
      vocabUserOrbit.active = false;
    };
  }, [enabled]);

  useEffect(() => {
    if (!enabled) return;
    const restore = explorerViewCamera.restore;
    if (restore && ctl) {
      explorerViewCamera.restore = null;
      cam.position.fromArray(restore.position);
      ctl.target.fromArray(restore.target);
      cam.updateProjectionMatrix();
      cam.updateMatrixWorld();
      ctl.update?.();
      lastFit.current = fitToken;
      lastReset.current = resetToken;
      return;
    }
    if (!ctl) return;
    if (lastFit.current !== fitToken || lastReset.current !== resetToken) {
      lastFit.current = fitToken;
      lastReset.current = resetToken;
      lastMode.current = matrixMode;
      fitAll();
      requestAnimationFrame(() => fitAll());
    } else if (lastMode.current !== matrixMode) {
      lastMode.current = matrixMode;
      if (!vocabUserOrbit.active) {
        fitAll();
        requestAnimationFrame(() => fitAll());
      }
    }
  }, [enabled, fitToken, resetToken, matrixMode, cam, ctl]);

  useEffect(() => {
    if (!enabled || !ctl) return;
    const key = `${size.width}x${size.height}`;
    if (key === lastSize.current) return;
    lastSize.current = key;
    if (!vocabUserOrbit.active) fitAll();
  }, [enabled, size.width, size.height, ctl]);

  useEffect(() => {
    if (!enabled || !focusStation || focusStation === lastFocus.current) return;
    lastFocus.current = focusStation;
    focus(focusStation);
    requestAnimationFrame(() => focus(focusStation));
    onFocusDone?.();
  }, [enabled, focusStation, onFocusDone]);

  useEffect(() => {
    if (!enabled || !ctl) return;
    const el = gl.domElement;
    const anchor = new Vector3();
    const onWheel = (ev: WheelEvent) => {
      ev.preventDefault();
      ev.stopPropagation();
      if (!ctl) return;
      const dy = ev.deltaY;
      if (!dy) return;
      const k = Math.pow(0.92, dy / 120);
      anchor.copy(ctl.target);
      cam.position.sub(anchor).multiplyScalar(k).add(anchor);
      cam.updateMatrixWorld();
      vocabUserOrbit.active = true;
      explorerViewCamera.current = {
        position: cam.position.toArray() as [number, number, number],
        target: ctl.target.toArray() as [number, number, number],
      };
    };
    el.addEventListener("wheel", onWheel, { capture: true, passive: false });
    return () => el.removeEventListener("wheel", onWheel, true);
  }, [enabled, cam, ctl, gl]);

  useEffect(() => {
    if (!enabled) return;
    (window as Window & { __gcEmbedNudge?: (yawDeg?: number, pitchDeg?: number) => void }).__gcEmbedNudge = (
      yawDeg = 16,
      pitchDeg = 8,
    ) => {
      if (!ctl) return;
      const offset = cam.position.clone().sub(ctl.target);
      const yaw = (yawDeg * Math.PI) / 180;
      const pitch = (pitchDeg * Math.PI) / 180;
      const cos = Math.cos(yaw);
      const sin = Math.sin(yaw);
      const x = offset.x * cos - offset.z * sin;
      const z = offset.x * sin + offset.z * cos;
      offset.x = x;
      offset.z = z;
      offset.y += Math.tan(pitch) * offset.length() * 0.15;
      cam.position.copy(ctl.target).add(offset);
      cam.lookAt(ctl.target);
      cam.updateMatrixWorld();
      ctl.update?.();
      vocabUserOrbit.active = true;
    };
    return () => {
      delete (window as Window & { __gcEmbedNudge?: unknown }).__gcEmbedNudge;
    };
  }, [enabled, cam, ctl]);

  useFrame(() => {
    if (!enabled || !ctl) return;
    explorerViewCamera.current = {
      position: cam.position.toArray() as [number, number, number],
      target: ctl.target.toArray() as [number, number, number],
    };
  });

  return null;
}
