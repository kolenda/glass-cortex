import { useMemo } from "react";

export function PlateOutline({ width, height, opacity, z }: {
  width: number;
  height: number;
  opacity: number;
  z: number;
}) {
  const corners = useMemo(() => {
    const x = width / 2;
    const y = height / 2;
    return new Float32Array([-x, -y, 0, x, -y, 0, x, y, 0, -x, y, 0]);
  }, [width, height]);

  return (
    <lineLoop position={[0, 0, z]} renderOrder={-1} raycast={() => {}}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[corners, 3]} />
      </bufferGeometry>
      <lineBasicMaterial color="#88ccff" transparent opacity={opacity} depthWrite={false} toneMapped={false} />
    </lineLoop>
  );
}
