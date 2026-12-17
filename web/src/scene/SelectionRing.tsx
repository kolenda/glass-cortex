import { Billboard } from "@react-three/drei";
import { useMemo } from "react";
import { DoubleSide, MeshBasicMaterial } from "three";
import { dimWorld } from "./layoutRuntime";
import { getRenderSettings } from "../render/renderSettingsStore";

export function SelectionRing({ layer, dim }: { layer: number; dim: number }) {
  const pos = dimWorld(layer, dim);
  const mat = useMemo(
    () =>
      new MeshBasicMaterial({
        color: "#ffffff",
        transparent: true,
        opacity: 0.85,
        depthWrite: false,
        side: DoubleSide,
        toneMapped: false,
      }),
    [],
  );
  const { ringInner, ringOuter } = getRenderSettings().nodes;
  return (
    <Billboard position={pos}>
      <mesh material={mat} renderOrder={50}>
        <ringGeometry args={[ringInner, ringOuter, 48]} />
      </mesh>
    </Billboard>
  );
}