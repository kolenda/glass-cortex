import { Billboard, Text } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo } from "react";
import { BoxGeometry, Color, DoubleSide, ShaderMaterial } from "three";
import { glassPanelFragment, glassPanelVertex } from "./shaders/glassPanel";
import {
  LAYER_COUNT,
  panelOrigin,
  panelQuaternion,
} from "./layoutRuntime";
import { getRenderSettings } from "../render/renderSettingsStore";

const REF_W = 2.24;
const REF_H = 3.32;
const REF_T = 0.07;

function makeGlassMat() {
  const tint = new Color("#1a2a3a");
  const edge = new Color("#88ccff");
  return new ShaderMaterial({
    vertexShader: glassPanelVertex,
    fragmentShader: glassPanelFragment,
    transparent: true,
    depthWrite: false,
    depthTest: true,
    side: DoubleSide,
    uniforms: {
      uTint: { value: tint },
      uOpacity: { value: 0.12 },
      uFresnelPower: { value: 2.8 },
      uFresnelIntensity: { value: 0.35 },
      uEdgeColor: { value: edge },
      uEdgeBrightness: { value: 0.55 },
      uEdgeWidth: { value: 0.08 },
      uReflection: { value: 0.25 },
      uActive: { value: 0 },
      uCornerRadius: { value: 0.1 },
    },
  });
}

export function GlassPanels({
  highlightLayer,
  selection,
  labels = true,
  xShiftForLayer,
  skipLayer = null,
  muted = false,
}: {
  labels?: boolean;
  highlightLayer: number | null;
  selection: { layer: number; dim: number } | null;
  /** Extra world X per layer (Explorer expand). */
  xShiftForLayer?: (layer: number) => number;
  /** Expanded block: its glass pane is replaced by the internal graph. */
  skipLayer?: number | null;
  /** Dim neighboring panes while a LOD3/LOD4 detail owns the frame. */
  muted?: boolean;
}) {
  const boxGeo = useMemo(() => new BoxGeometry(REF_W, REF_H, REF_T), []);
  const materials = useMemo(() => Array.from({ length: LAYER_COUNT }, () => makeGlassMat()), []);
  useEffect(() => () => {
    boxGeo.dispose();
    materials.forEach(material => material.dispose());
  }, [boxGeo, materials]);

  useFrame(() => {
    const g = getRenderSettings().glass;
    const tint = new Color(g.baseColor);
    const edge = new Color(g.edgeColor);
    for (let L = 0; L < LAYER_COUNT; L++) {
      const m = materials[L];
      let cyan = 0;
      let amber = 0;
      if (selection) {
        if (L < selection.layer) cyan = 0.85;
        if (L > selection.layer) amber = 0.85;
      } else {
        if (L <= 1) cyan = 0.35;
        if (L >= 3) amber = 0.35;
      }
      const active = L === highlightLayer ? 1 : 0;
      m.uniforms.uTint.value.copy(tint);
      const mute = muted ? 0.12 : 1;
      m.uniforms.uOpacity.value = g.opacity * mute;
      m.uniforms.uFresnelPower.value = g.fresnelPower;
      m.uniforms.uFresnelIntensity.value = g.fresnelIntensity;
      m.uniforms.uEdgeColor.value.copy(edge);
      m.uniforms.uEdgeBrightness.value = g.edgeBrightness * (muted ? 0.4 : 1);
      m.uniforms.uEdgeWidth.value = g.edgeWidth;
      m.uniforms.uReflection.value = g.reflectionIntensity;
      m.uniforms.uActive.value = active + cyan * 0.15 + amber * 0.12;
      m.uniforms.uCornerRadius.value = getRenderSettings().panels.cornerRadius;
      m.depthWrite = g.depthWrite;
      m.depthTest = g.depthTest;
    }
  });

  const panels = getRenderSettings().panels;

  return (
    <group>
      {Array.from({ length: LAYER_COUNT }, (_, L) => {
        if (skipLayer === L) return null;
        const origin = panelOrigin(L);
        if (xShiftForLayer) origin.x += xShiftForLayer(L);
        const q = panelQuaternion(L);
        return (
          <group key={L} userData={{navPart:"panel/"+L,restX:origin.x}} position={origin} quaternion={q}>
            <mesh
              material={materials[L]}
              geometry={boxGeo}
              userData={{ gcNav: { kind: "panel", id: `panel/${L}`, layer: L } }}
              scale={[
                panels.width / REF_W,
                panels.height / REF_H,
                panels.thickness / REF_T,
              ]}
            />
            {labels && <Billboard position={[0, panels.height / 2 + 0.2, 0]}>
            <Text
              fontSize={0.22}
              color="#b8cde0"
              anchorX="center"
              anchorY="middle"
              outlineWidth={0.01}
              outlineColor="#030508"
              material-side={DoubleSide}
            >
              {`L${L}`}
            </Text>
            </Billboard>}
          </group>
        );
      })}
    </group>
  );
}