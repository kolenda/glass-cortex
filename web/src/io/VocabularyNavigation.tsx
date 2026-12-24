import { useEffect, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { Box3, PerspectiveCamera, Vector3 } from "three";
import { explorerViewCamera } from "../scene/explorerZoom";
import { vocabLocalPosition } from "./vocabularyGridLayout";
import { frameVocabularyPerspective, vocabOverlayInsets, vocabUserOrbit } from "./vocabularyCamera";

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
  const chrome = document.querySelector("[data-testid='vocabulary-chrome']")?.getBoundingClientRect() ?? null;
  return vocabOverlayInsets(canvas, chrome);
}

type Props = {
  fitToken: number;
  focusId: number | null;
  selected: number | null;
  onFocusDone?: () => void;
  enabled: boolean;
};

export function VocabularyNavigation({ fitToken, focusId, selected, onFocusDone, enabled }: Props) {
  const { camera, controls, gl, size } = useThree();
  const cam = camera as PerspectiveCamera;
  const ctl = controls as { target: Vector3; update: () => void } | null;
  const lastFit = useRef(-1);
  const lastFocus = useRef<number | null>(null);
  const lastSize = useRef(`${size.width}x${size.height}`);

  function applyPose(look: Vector3) {
    if (!ctl) return;
    ctl.target.copy(look);
    ctl.update?.();
    explorerViewCamera.current = {
      position: cam.position.toArray() as [number, number, number],
      target: ctl.target.toArray() as [number, number, number],
    };
  }

  function fitAll() {
    if (!ctl) return;
    const insets = measureInsets(gl);
    const { look } = frameVocabularyPerspective(cam, insets);
    vocabUserOrbit.active = false;
    applyPose(look);
  }

  function focusToken(id: number) {
    if (!ctl) return;
    const [x, y, z] = vocabLocalPosition(id);
    const target = new Vector3(x, y, z);
    const half = 0.28;
    const box = new Box3(new Vector3(x - half, y - half, z - 0.2), new Vector3(x + half, y + half, z + 0.2));
    const insets = measureInsets(gl);
    const { look } = frameVocabularyPerspective(cam, insets, target, boxCorners(box));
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
      return;
    }
    if (!ctl) return;
    if (lastFit.current !== fitToken) {
      lastFit.current = fitToken;
      fitAll();
      requestAnimationFrame(() => fitAll());
    }
  }, [enabled, fitToken, cam, ctl]);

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
  }, [enabled, focusId, onFocusDone]);

  useEffect(() => {
    if (!enabled || !ctl) return;
    const el = gl.domElement;
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.closest("input,textarea,select")) return;
      if (e.key === "Enter" && selected != null) {
        e.preventDefault();
        focusToken(selected);
      }
      if (e.key.toLowerCase() === "f" && !e.ctrlKey && !e.altKey && selected != null) {
        focusToken(selected);
      }
    };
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
    window.addEventListener("keydown", onKey);
    el.addEventListener("wheel", onWheel, { capture: true, passive: false });
    return () => {
      window.removeEventListener("keydown", onKey);
      el.removeEventListener("wheel", onWheel, true);
    };
  }, [enabled, cam, ctl, gl, selected]);

  useFrame(() => {
    if (!enabled || !ctl) return;
    explorerViewCamera.current = {
      position: cam.position.toArray() as [number, number, number],
      target: ctl.target.toArray() as [number, number, number],
    };
  });

  return null;
}
