import { Line } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import { useRef } from "react";
import { Mesh, Vector3 } from "three";
import { navDiagnosticsStore } from "./navDiagnosticsStore";

/** World-space pivot marker only; screen boxes live on NavigationDiagnosticCanvas. */
export function NavigationDiagnosticGraphics() {
  const pivotMesh = useRef<Mesh>(null);
  const rayA = useRef(new Vector3());
  const rayB = useRef(new Vector3());
  const showPivot = useRef(false);
  const showRay = useRef(false);

  useFrame(() => {
    const s = navDiagnosticsStore.settings;
    showPivot.current = s.cameraPivot;
    showRay.current = s.raycastHit;
    const snap = navDiagnosticsStore.snapshot;
    if (showPivot.current && snap.pivot && pivotMesh.current) {
      pivotMesh.current.position.set(snap.pivot[0], snap.pivot[1], snap.pivot[2]);
      pivotMesh.current.visible = true;
    } else if (pivotMesh.current) {
      pivotMesh.current.visible = false;
    }
    if (showRay.current && snap.lastRaycast?.point && snap.camera?.position) {
      rayA.current.set(...snap.camera.position);
      rayB.current.set(...snap.lastRaycast.point);
    }
  });

  return (
    <group raycast={() => null}>
      <mesh ref={pivotMesh} visible={false} raycast={() => null} renderOrder={9999}>
        <sphereGeometry args={[0.06, 8, 8]} />
        <meshBasicMaterial color="#ff66aa" depthTest={false} />
      </mesh>
      {navDiagnosticsStore.settings.raycastHit ? (
        <Line
          points={[rayA.current, rayB.current]}
          color="#00ff88"
          lineWidth={1}
          depthTest={false}
          raycast={() => null}
        />
      ) : null}
    </group>
  );
}