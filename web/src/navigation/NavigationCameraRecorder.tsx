import { useEffect } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { navDiagnosticsStore } from "./navDiagnosticsStore";
import { captureCameraPose } from "./navCameraPose";

export function NavigationCameraRecorder() {
  const { camera, controls } = useThree();

  useFrame(() => {
    if (!navDiagnosticsStore.settings.recording) return;
    navDiagnosticsStore.sampleCameraIfRecording("useFrame");
  });

  useEffect(() => {
    navDiagnosticsStore.registerCameraPoseProvider(() => {
      const ctl = controls as {
        target?: { x: number; y: number; z: number };
        enabled?: boolean;
        enableDamping?: boolean;
        dampingFactor?: number;
      } | null;
      return captureCameraPose(camera, ctl);
    });
    return () => navDiagnosticsStore.registerCameraPoseProvider(() => null);
  }, [camera, controls]);

  return null;
}