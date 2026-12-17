import { Text } from "@react-three/drei";
import { anchorsForLod } from "./explorerLayout";
import type { ExplorerLod } from "./explorerLayout";

type Props = {
  lod: ExplorerLod;
  expandedLayer: number | null;
  spacingX?: number;
};

export function ExplorerMarkers({ lod, expandedLayer, spacingX }: Props) {
  const anchors = anchorsForLod(lod, expandedLayer, spacingX);
  return (
    <group>
      {anchors.map((a) => (
        <group key={a.id} position={[a.x, 0, 0]}>
          <mesh>
            <boxGeometry args={[0.35, 0.5, 0.35]} />
            <meshStandardMaterial color={a.layer !== undefined ? "#38bdf8" : "#94a3b8"} transparent opacity={0.55} />
          </mesh>
          <Text position={[0, 0.55, 0]} fontSize={0.14} color="#e2e8f0" anchorX="center">
            {a.label}
          </Text>
        </group>
      ))}
    </group>
  );
}