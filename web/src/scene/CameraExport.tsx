import { useThree } from "@react-three/fiber";
import { useEffect } from "react";
import { PerspectiveCamera, Vector3 } from "three";
import { sceneFocus } from "./layoutRuntime";

const _t = new Vector3();
const _dir = new Vector3();

export function CameraExportBridge() {
  const { camera, controls } = useThree();

  useEffect(() => {
    (
      window as unknown as {
        __gcCameraExport?: () => {
          fov: number;
          distance: number;
          yawDeg: number;
          pitchDeg: number;
          targetX: number;
          targetY: number;
          targetZ: number;
        };
      }
    ).__gcCameraExport = () => {
      if (!(camera instanceof PerspectiveCamera)) {
        return { fov: 19, distance: 14, yawDeg: 0, pitchDeg: 12, targetX: 0, targetY: 0, targetZ: 0 };
      }
      const target = (controls as {target?:Vector3}|null)?.target ?? sceneFocus();
      _dir.copy(camera.position).sub(target);
      const distance = _dir.length();
      const pitchDeg = (Math.asin(_dir.y / Math.max(distance, 1e-6)) * 180) / Math.PI;
      const yawDeg = (Math.atan2(_dir.x, _dir.z) * 180) / Math.PI;
      return {
        fov: camera.fov,
        distance,
        yawDeg,
        pitchDeg,
        targetX: target.x,
        targetY: target.y,
        targetZ: target.z,
      };
    };
    return () => {
      delete (window as unknown as { __gcCameraExport?: unknown }).__gcCameraExport;
    };
  }, [camera,controls]);

  return null;
}