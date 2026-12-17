import { Billboard, Text } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { useMemo } from "react";
import type { ThreeEvent } from "@react-three/fiber";
import { Quaternion, Vector3 } from "three";
import { buildModelGraph, nodeById, type ModelNode } from "../inspection/modelGraph";
import type { DataSide } from "./sceneTypes";
import type { RunResult } from "../worker/types";
import type { ComponentVisual } from "../visual/types";
import type { ExplorerLod } from "./explorerLayout";
import {
  SOLID_HALF,
  buildExplorerLayout,
  shiftedPanelX,
  type ExplorerLayout,
} from "./explorerLayout3d";
import { GlassPanels } from "./GlassPanels";
import { ComponentField } from "./ComponentField";
import { getRenderSettings } from "../render/renderSettingsStore";
import { dimWorld } from "./layoutRuntime";
import type { ExplorerDetailPath } from "./explorerNavTypes";
import type { PositionSnapshot } from "../inspection/types";
import type { OperationTrace } from "../inspection/operationTrace";
import { TensorField } from "./TensorField";
import { OperationField } from "./OperationField";
import { detailViewProbe } from "./detailProbe";
import { activationSlice } from "../inspection/tensorResolver";

const ROLE_COLOR: Record<string, string> = {
  tensor: "#67e8f9",
  residual: "#4ade80",
  branch: "#fb923c",
};

const RESIDUAL_SPINE = new Set([0, 1, 11, 12, 17]);

function stageOf(id: string): number | null {
  const m = /^block\/\d+\/(\d+)$/.exec(id);
  return m ? Number(m[1]) : null;
}

function routeColor(route: { from: string; to: string; role: string }): string {
  const a = stageOf(route.from);
  const b = stageOf(route.to);
  if (a !== null && b !== null && RESIDUAL_SPINE.has(a) && RESIDUAL_SPINE.has(b)) return ROLE_COLOR.residual;
  return ROLE_COLOR[route.role] ?? ROLE_COLOR.tensor;
}

const STAGE_SHORT: Record<number, string> = {
  0: "In",
  1: "RMS",
  2: "Q",
  3: "K",
  4: "V",
  5: "Q·RoPE",
  6: "K·RoPE",
  7: "Scores",
  8: "Probs",
  9: "Heads",
  10: "Wo",
  11: "Res+",
  12: "FFN",
  13: "Gate",
  14: "Up",
  15: "SwiGLU",
  16: "Down",
  17: "Out",
};

type Props = {
  lod: ExplorerLod;
  expandedLayer: number | null;
  selectedNodeId: string | null;
  onSelectNode: (node: ModelNode | null) => void;
  onExpandNode: (node: ModelNode) => void;
  highlightLayer: number | null;
  sideA: RunResult | null;
  sideB: RunResult | null;
  dataSide: DataSide;
  detail: ExplorerDetailPath | null;
  operationTrace: OperationTrace | null;
  snapA: PositionSnapshot | null;
  snapB: PositionSnapshot | null;
  inspectPositionA: number;
  inspectPositionB: number;
  matrixPickedFlat: number | null;
  onMatrixPick: (flatIndex: number) => void;
  onPickTerm?: (index: number) => void;
  matrixWeightA: Float32Array | null;
  matrixWeightB: Float32Array | null;
  matrixWeightShape: { rows: number; cols: number } | null;
};

function tensorViewForNode(
  snap: PositionSnapshot | null,
  layer: number | undefined,
  stage: number | undefined,
  head: number,
  position: number,
): { values: Float32Array; rows: number; cols: number } | null {
  if (!snap || layer === undefined || stage === undefined) return null;
  const w = position + 1;
  const d = snap.descriptors.find((x) => x.stage === stage && x.layer === layer);
  if (!d) return null;
  if (stage === 8 || stage === 7) {
    const cols = w;
    const n = head >= 0 ? w : d.rows * w;
    const values =
      head >= 0
        ? snap.values.subarray(d.offsetFloats + head * w, d.offsetFloats + head * w + w)
        : snap.values.subarray(d.offsetFloats, d.offsetFloats + n);
    return { values, rows: head >= 0 ? 1 : d.rows, cols };
  }
  const n = d.rows * d.cols;
  return { values: snap.values.subarray(d.offsetFloats, d.offsetFloats + n), rows: d.rows, cols: d.cols };
}

export type ExplorerProbePick = {
  id: string;
  halfH: number;
  sx: number;
  sy: number;
  inFrame: boolean;
};

export type ExplorerProbeSnapshot = {
  lod: ExplorerLod;
  expandedLayer: number | null;
  activations: number;
  picks: ExplorerProbePick[];
  focusSpanX: number;
  focusSpanY: number;
  dotPx: number;
  viewW: number;
  viewH: number;
  detail?: {
    mode: string;
    rows: number;
    cols: number;
    spanPx: number;
    cellPx: number;
    tiles: number;
    pickFlat: number;
    pickSx: number;
    pickSy: number;
    opBars: number;
    opSpanPx: number;
  };
};

function lod0Name(id: string): string {
  if (id === "input") return "Input";
  if (id === "embedding") return "Embed";
  if (id === "output") return "Output";
  const block = /^block\/(\d)$/.exec(id);
  if (block) return `L${block[1]}`;
  return id;
}

function solidColor(id: string, stage: number | undefined, selected: boolean): string {
  if (selected) return "#fde68a";
  if (stage !== undefined) {
    if (stage === 2 || stage === 5) return "#38bdf8";
    if (stage === 3 || stage === 6) return "#a5b4fc";
    if (stage === 4) return "#22d3ee";
    if (stage >= 7 && stage <= 10) return "#fbbf24";
    if (stage >= 12 && stage <= 16) return "#fb923c";
    return "#4ade80";
  }
  if (id === "input" || id.startsWith("input/")) return "#7dd3fc";
  if (id === "embedding" || id.startsWith("embedding/")) return "#c4b5fd";
  if (id === "output" || id.startsWith("output/")) return "#fbbf24";
  if (id.startsWith("block/")) return "#38bdf8";
  return "#cbd5e1";
}

function activationValue(
  sideA: RunResult | null,
  sideB: RunResult | null,
  dataSide: DataSide,
  index: number,
): number {
  const va = sideA?.blockOutputs?.[index] ?? 0;
  const vb = sideB?.blockOutputs?.[index] ?? va;
  if (dataSide === "B" && sideB) return vb;
  if (dataSide === "diff" && sideB) return vb - va;
  return va;
}

function explorerActivations(
  sideA: RunResult | null,
  sideB: RunResult | null,
  dataSide: DataSide,
  lod: ExplorerLod,
  expandedLayer: number | null,
): ComponentVisual[] {
  const dim = sideA?.dim || 64;
  const layers = sideA?.nLayers || 5;
  const sx = getRenderSettings().panels.spacingX;
  const nav = { lod, expandedLayer };
  const out: ComponentVisual[] = [];
  for (let L = 0; L < layers; L++) {
    if (lod >= 2 && expandedLayer === L) continue;
    const shift = shiftedPanelX(L, sx, nav) - (L - 2) * sx;
    for (let d = 0; d < dim; d++) {
      const p = dimWorld(L, d);
      p.x += shift;
      out.push({
        layer: L,
        dim: d,
        position: [p.x, p.y, p.z],
        activation: activationValue(sideA, sideB, dataSide, L * dim + d),
        role: "normal",
        layerTint: L <= 1 ? "cyan" : L >= 3 ? "amber" : "neutral",
      });
    }
  }
  return out;
}

function Tube({
  a,
  b,
  radius,
  color,
  muted = false,
}: {
  a: [number, number, number];
  b: [number, number, number];
  radius: number;
  color: string;
  muted?: boolean;
}) {
  const start = new Vector3(a[0], a[1], a[2]);
  const end = new Vector3(b[0], b[1], b[2]);
  const dir = end.clone().sub(start);
  const len = dir.length();
  if (len < 1e-4) return null;
  const mid = start.add(end).multiplyScalar(0.5);
  const q = new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), dir.multiplyScalar(1 / len));
  return (
    <mesh
      position={[mid.x, mid.y, mid.z]}
      quaternion={q}
      frustumCulled={false}
      renderOrder={0}
      raycast={() => {
        /* flow is not pickable */
      }}
    >
      <cylinderGeometry args={[radius, radius, len, 7]} />
      <meshBasicMaterial
        color={color}
        toneMapped={false}
        fog={false}
        transparent={muted}
        opacity={muted ? 0.06 : 1}
      />
    </mesh>
  );
}

function SolidLabel({ text, y, size }: { text: string; y: number; size: number }) {
  return (
    <Billboard position={[0, y, 0]}>
      <Text
        fontSize={size}
        color="#f8fafc"
        anchorX="center"
        anchorY="bottom"
        outlineWidth={size * 0.08}
        outlineColor="#020617"
        onSync={(mesh) => {
          const list = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const m of list) {
            if (m && "fog" in m) (m as { fog: boolean }).fog = false;
          }
        }}
      >
        {text}
      </Text>
    </Billboard>
  );
}

function ExplorerProbe({
  lod,
  expandedLayer,
  layout,
  activations,
  dotSample,
  dotRadius,
}: {
  lod: ExplorerLod;
  expandedLayer: number | null;
  layout: ExplorerLayout;
  activations: number;
  dotSample: [number, number, number] | null;
  dotRadius: number;
}) {
  const { camera, size } = useThree();
  useFrame(() => {
    const halfY = lod === 0 ? SOLID_HALF.lod0[1] : lod === 2 ? SOLID_HALF.lod2[1] : SOLID_HALF.lod1[1];
    const tmp = new Vector3();
    const top = new Vector3();
    const picks: ExplorerProbePick[] = layout.picks
      .filter((p) => p.pickable)
      .map((p) => {
        tmp.set(p.world[0], p.world[1], p.world[2]).project(camera);
        top.set(p.world[0], p.world[1] + halfY, p.world[2]).project(camera);
        return {
          id: p.id,
          halfH: Math.abs(top.y - tmp.y) * size.height * 0.5,
          sx: (tmp.x * 0.5 + 0.5) * size.width,
          sy: (1 - (tmp.y * 0.5 + 0.5)) * size.height,
          inFrame: tmp.z < 1 && Math.abs(tmp.x) < 1.08 && Math.abs(tmp.y) < 1.08,
        };
      });
    let dotPx = 0;
    if (dotSample) {
      tmp.set(dotSample[0], dotSample[1], dotSample[2]).project(camera);
      top.set(dotSample[0], dotSample[1] + dotRadius, dotSample[2]).project(camera);
      dotPx = Math.abs(top.y - tmp.y) * size.height * 0.5;
    }
    const snapshot: ExplorerProbeSnapshot = {
      lod,
      expandedLayer,
      activations,
      picks,
      focusSpanX: layout.sceneBounds.max.x - layout.sceneBounds.min.x,
      focusSpanY: layout.sceneBounds.max.y - layout.sceneBounds.min.y,
      dotPx,
      viewW: size.width,
      viewH: size.height,
      detail: {
        mode: detailViewProbe.mode,
        rows: detailViewProbe.rows,
        cols: detailViewProbe.cols,
        spanPx: detailViewProbe.spanPx,
        cellPx: detailViewProbe.cellPx,
        tiles: detailViewProbe.tiles,
        pickFlat: detailViewProbe.pickFlat,
        pickSx: detailViewProbe.pickSx,
        pickSy: detailViewProbe.pickSy,
        opBars: detailViewProbe.opBars,
        opSpanPx: detailViewProbe.opSpanPx,
      },
    };
    (window as Window & { __gcExplorer?: ExplorerProbeSnapshot }).__gcExplorer = snapshot;
  });
  return null;
}

export function ExplorerScene3D({
  lod,
  expandedLayer,
  selectedNodeId,
  onSelectNode,
  onExpandNode,
  highlightLayer,
  sideA,
  sideB,
  dataSide,
  detail,
  operationTrace,
  snapA,
  snapB,
  inspectPositionA,
  inspectPositionB,
  matrixPickedFlat,
  onMatrixPick,
  onPickTerm,
  matrixWeightA,
  matrixWeightB,
  matrixWeightShape,
}: Props) {
  if (!detail || detail.mode === "none") detailViewProbe.mode = "none";
  const graph = useMemo(() => buildModelGraph(), []);
  const layout = useMemo(
    () => buildExplorerLayout(graph, { lod, expandedLayer, detail, operationTrace }),
    [graph, lod, expandedLayer, detail, operationTrace],
  );
  const sideVectors = useMemo(() => {
    if (!detail || detail.mode !== "matrix" || !detail.tensor || !matrixWeightShape) return null;
    const { layer, stage } = detail.tensor;
    const inStage = ({ 2: 1, 3: 1, 4: 1, 10: 9, 13: 12, 14: 12, 16: 15 } as Record<number, number>)[stage];
    const take = (snap: typeof snapA, st: number, n: number) => {
      if (!snap || st === undefined) return null;
      const raw = activationSlice(snap, layer, st);
      if (!raw) return null;
      return raw.length === n ? raw : raw.subarray(0, n);
    };
    const mix = (a: Float32Array | null, b: Float32Array | null) => {
      if (dataSide === "B") return b;
      if (dataSide === "diff" && a && b && a.length === b.length) {
        const d = new Float32Array(a.length);
        for (let i = 0; i < d.length; i++) d[i] = b[i] - a[i];
        return d;
      }
      return a;
    };
    return {
      input: mix(take(snapA, inStage, matrixWeightShape.cols), take(snapB, inStage, matrixWeightShape.cols)),
      output: mix(take(snapA, stage, matrixWeightShape.rows), take(snapB, stage, matrixWeightShape.rows)),
    };
  }, [detail, snapA, snapB, dataSide, matrixWeightShape]);

  const matrixTensor = useMemo(() => {
    if (!detail || detail.mode !== "matrix" || !detail.tensor) return null;
    const { layer, stage } = detail.tensor;
    const head = detail.attHead ?? -1;
    if (detail.matrixSource === "weight" && matrixWeightShape && matrixWeightA) {
      const { rows, cols } = matrixWeightShape;
      if (matrixWeightA.length !== rows * cols) return null;
      return {
        viewA: { values: matrixWeightA, rows, cols },
        viewB: matrixWeightB && matrixWeightB.length === matrixWeightA.length ? { values: matrixWeightB, rows, cols } : null,
      };
    }
    const viewA = tensorViewForNode(snapA, layer, stage, head, inspectPositionA);
    const viewB = tensorViewForNode(snapB, layer, stage, head, inspectPositionB);
    return { viewA, viewB };
  }, [detail, snapA, snapB, inspectPositionA, inspectPositionB, matrixWeightA, matrixWeightB, matrixWeightShape]);
  const idToNode = useMemo(() => {
    const m = new Map<string, ModelNode>();
    for (const n of graph.nodes) m.set(n.id, n);
    return m;
  }, [graph]);

  const activations = useMemo(
    () => (lod >= 1 ? explorerActivations(sideA, sideB, dataSide, lod, expandedLayer) : []),
    [sideA, sideB, dataSide, lod, expandedLayer],
  );

  const dotSample = useMemo(() => {
    if (lod < 1) return null;
    const layer = expandedLayer === 2 ? 1 : 2;
    if (lod >= 2 && expandedLayer === layer) return null;
    const sx = getRenderSettings().panels.spacingX;
    const p = dimWorld(layer, 27);
    p.x += shiftedPanelX(layer, sx, { lod, expandedLayer }) - (layer - 2) * sx;
    return [p.x, p.y, p.z] as [number, number, number];
  }, [lod, expandedLayer]);

  const onPick = (id: string) => (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    const node = idToNode.get(id) ?? nodeById(graph, id);
    if (!node) return;
    const now = performance.now();
    const prev = pickClock.t && pickClock.id === id ? pickClock : null;
    if (prev && now - prev.t < 320) {
      onExpandNode(node);
      pickClock.id = "";
      pickClock.t = 0;
      return;
    }
    pickClock.id = id;
    pickClock.t = now;
    onSelectNode(node);
  };

  const half = lod === 0 ? SOLID_HALF.lod0 : lod === 2 ? SOLID_HALF.lod2 : SOLID_HALF.lod1;
  const labelSize = lod === 0 ? 0.2 : 0.12;

  return (
    <group>
      {lod >= 1 ? (
        <GlassPanels
          labels
          highlightLayer={highlightLayer}
          selection={null}
          skipLayer={lod >= 2 ? expandedLayer : null}
          muted={!!detail && detail.mode !== "none"}
          xShiftForLayer={(L) => {
            const sx = getRenderSettings().panels.spacingX;
            return shiftedPanelX(L, sx, { lod, expandedLayer }) - (L - 2) * sx;
          }}
        />
      ) : null}
      {lod >= 1 ? (
        <ComponentField
          components={activations}
          renderOrder={2}
          muted={!!detail && detail.mode !== "none"}
          onSelect={(sel) => {
            if (!sel) return;
            const node = idToNode.get(`block/${sel.layer}`);
            if (node) onSelectNode(node);
          }}
        />
      ) : null}
      {lod !== 1
        ? layout.routes.map((route) => {
            const color = routeColor(route);
            const radius = lod === 0 ? 0.046 : route.role === "branch" ? 0.016 : 0.024;
            const muted = !!detail && detail.mode !== "none";
            if (route.points.length < 2) return null;
            return route.points.slice(1).map((point, i) => (
              <Tube
                key={`${route.from}->${route.to}:${i}`}
                a={route.points[i]}
                b={point}
                radius={radius}
                color={color}
                muted={muted}
              />
            ));
          })
        : null}
      {lod !== 1
        ? layout.picks.map((pick) => {
        if (!pick.pickable) return null;
        const node = idToNode.get(pick.id);
        const stage = node?.stage;
        const sel = selectedNodeId === pick.id;
        const name =
          lod === 2 && stage !== undefined
            ? (STAGE_SHORT[stage] ?? node?.label ?? pick.id)
            : lod === 0
              ? lod0Name(pick.id)
              : (node?.label ?? pick.id);
        return (
          <group key={pick.id} position={pick.world} onClick={onPick(pick.id)}>
            <mesh
              scale={sel ? 1.12 : 1}
              frustumCulled={false}
              renderOrder={1}
              castShadow={false}
              raycast={detail && detail.mode !== "none" ? () => undefined : undefined}
            >
              <boxGeometry args={[half[0] * 2, half[1] * 2, half[2] * 2]} />
              <meshBasicMaterial
                color={solidColor(pick.id, stage, sel)}
                toneMapped={false}
                fog={false}
                transparent={!!detail && detail.mode !== "none"}
                opacity={detail && detail.mode !== "none" ? 0.07 : 1}
                depthWrite={!detail || detail.mode === "none"}
              />
            </mesh>
            <SolidLabel text={name} y={half[1] + 0.03} size={labelSize} />
          </group>
        );
      })
        : null}
      {detail?.mode === "matrix" && layout.detailAnchor && matrixTensor?.viewA ? (
        <TensorField
          position={layout.detailAnchor}
          values={matrixTensor.viewA.values}
          valuesB={matrixTensor.viewB?.values ?? null}
          mode={dataSide === "B" ? "B" : dataSide === "diff" ? "diff" : "A"}
          rows={matrixTensor.viewA.rows}
          cols={matrixTensor.viewA.cols}
          inputValues={sideVectors?.input ?? null}
          outputValues={sideVectors?.output ?? null}
          pickedFlat={matrixPickedFlat}
          onPickCell={(_r, _c, flat) => onMatrixPick(flat)}
        />
      ) : null}
      {detail?.mode === "operation" && layout.detailAnchor && operationTrace ? (
        <OperationField
          anchor={layout.detailAnchor}
          trace={operationTrace}
          termIndex={detail.termIndex}
          onPickTerm={onPickTerm}
        />
      ) : null}
      <ExplorerProbe
        lod={lod}
        expandedLayer={expandedLayer}
        layout={layout}
        activations={activations.length}
        dotSample={dotSample}
        dotRadius={getRenderSettings().nodes.radius}
      />
    </group>
  );
}

const pickClock = { id: "", t: 0 };

export function explorerCameraTarget(
  lod: ExplorerLod,
  expandedLayer: number | null,
  _selectedNodeId: string | null,
  detail: ExplorerDetailPath | null = null,
  operationTrace: OperationTrace | null = null,
): [number, number, number] {
  const layout = buildExplorerLayout(buildModelGraph(), { lod, expandedLayer, detail, operationTrace });
  const c = layout.focusCenter;
  return [c.x, c.y, c.z];
}

export function explorerSceneBounds(
  lod: ExplorerLod,
  expandedLayer: number | null,
  detail: ExplorerDetailPath | null = null,
  operationTrace: OperationTrace | null = null,
): { min: [number, number, number]; max: [number, number, number] } {
  const layout = buildExplorerLayout(buildModelGraph(), { lod, expandedLayer, detail, operationTrace });
  return {
    min: [layout.sceneBounds.min.x, layout.sceneBounds.min.y, layout.sceneBounds.min.z],
    max: [layout.sceneBounds.max.x, layout.sceneBounds.max.y, layout.sceneBounds.max.z],
  };
}
