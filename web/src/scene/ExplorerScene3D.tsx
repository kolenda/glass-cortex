import { globalStages } from "./navigationModel";
import { softmaxDistribution } from "../inspection/distribution";
import { Billboard, Text } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { useMemo, useRef } from "react";
import { InstancedMesh, Matrix4, MeshBasicMaterial, SphereGeometry, Color } from "three";

import { Quaternion, Vector3 } from "three";
import { buildModelGraph, type ModelNode } from "../inspection/modelGraph";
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
import { FiberInstancedRenderer } from "./FiberInstancedRenderer";
import { SelectionRing } from "./SelectionRing";
import { linearTerm } from "../inspection/fp32";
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
import {
  lod0NodeMeasure,
  residualRms,
  residualValue,
  stageMeasureSide,
} from "../inspection/liveMeasures";
import { exceedsScale, rmsRgb, scaleIntensity, signedRgb } from "../inspection/scaleMap";
import { scaleM } from "../inspection/scaleProfile";
import { buildResidualFibers, RESIDUAL_FIBER_CAPACITY } from "./residualFibers";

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
  operationTraceB?: OperationTrace | null;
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
  sensitivityFibers?: import("../visual/types").FiberVisual[];
  fiberAnimate?: boolean;
  onSelectResidual?: (sel: import("./sceneTypes").SceneSelection) => void;
  residualSelection?: import("./sceneTypes").SceneSelection;
  linkMode?: import("./matrixLinks").MatrixLinkMode;
  encoding?: "structure" | "activations" | "weights";
  attentionHead?: number;
  deltaAvailable?: boolean;
  frameId?: number | null;
  overlay?: "none" | "temporal";
  parentSnapA?: PositionSnapshot | null;
  parentSnapB?: PositionSnapshot | null;
  clock?: import("./liveGpu").LiveGpuClock;
};

function tensorViewForNode(
  snap: PositionSnapshot | null,
  layer: number | undefined,
  stage: number | undefined,
  head: number,
  position: number,
): { values: Float32Array; rows: number; cols: number } | null {
  if (!snap || snap.position!==position || layer === undefined || stage === undefined) return null;
  const w = position + 1;
  const d = snap.descriptors.find((x) => x.stage === stage && x.layer === layer);
  if (!d) return null;
  if (stage === 8 || stage === 7) {
    const cols = d.cols > 0 ? d.cols : w;
    const n = head >= 0 ? cols : d.rows * cols;
    const values =
      head >= 0
        ? snap.values.subarray(d.offsetFloats + head * cols, d.offsetFloats + head * cols + cols)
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

function rgbHex(rgb: [number, number, number]): string {
  const c = (v: number) => Math.max(0, Math.min(255, Math.round(v * 255))).toString(16).padStart(2, "0");
  return `#${c(rgb[0])}${c(rgb[1])}${c(rgb[2])}`;
}

function explorerActivations(
  snapA: PositionSnapshot | null,
  snapB: PositionSnapshot | null,
  dataSide: DataSide,
  lod: ExplorerLod,
  expandedLayer: number | null,
  encoding: "structure" | "activations" | "weights",
  deltaAvailable: boolean,
): ComponentVisual[] {
  const dim = 64;
  const layers = 5;
  const sx = getRenderSettings().panels.spacingX;
  const nav = { lod, expandedLayer };
  const M = scaleM("residualSigned").M;
  const out: ComponentVisual[] = [];
  for (let L = 0; L < layers; L++) {
    if (lod >= 2 && expandedLayer === L) continue;
    const shift = shiftedPanelX(L, sx, nav) - (L - 2) * sx;
    for (let d = 0; d < dim; d++) {
      const p = dimWorld(L, d);
      p.x += shift;
      const value = residualValue(snapA, snapB, L, d, dataSide, deltaAvailable);
      const missing = value == null;
      const activation = value ?? 0;
      out.push({
        layer: L,
        dim: d,
        position: [p.x, p.y, p.z],
        activation,
        role: "normal",
        layerTint: L <= 1 ? "cyan" : L >= 3 ? "amber" : "neutral",
        intensity: encoding === "activations" && !missing ? scaleIntensity(activation, M) : undefined,
        signed: true,
        missing: encoding === "activations" ? missing : false,
        overflow: encoding === "activations" && !missing ? exceedsScale(activation, M) : false,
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
      userData={{navRoute:{a,b,len}}} position={[mid.x, mid.y, mid.z]}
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

function Lod0RouteMarkers({
  snapA,
  snapB,
  dataSide,
  deltaAvailable,
  encoding,
}: {
  snapA: PositionSnapshot | null;
  snapB: PositionSnapshot | null;
  dataSide: DataSide;
  deltaAvailable: boolean;
  encoding: "structure" | "activations" | "weights";
}) {
  const ref = useRef<InstancedMesh>(null);
  const geo = useMemo(() => new SphereGeometry(1, 8, 8), []);
  const mat = useMemo(() => new MeshBasicMaterial({ toneMapped: false, fog: false }), []);
  const M = scaleM("residualRms").M;
  const laidOut = useRef(false);
  useFrame(() => {
    const mesh = ref.current;
    if (!mesh) return;
    const mat4 = new Matrix4();
    const col = new Color();
    mesh.count = 5;
    for (let L = 0; L < 5; L++) {
      const value = residualRms(snapA, snapB, L, dataSide, deltaAvailable);
      if (!laidOut.current) {
        const p = dimWorld(L, 0);
        mat4.makeTranslation(p.x, p.y + 0.72, p.z);
        mat4.scale(new Vector3(0.07, 0.07, 0.07));
        mesh.setMatrixAt(L, mat4);
      }
      if (encoding !== "activations" || value == null) col.set("#334155");
      else {
        const rgb = dataSide === "diff" ? signedRgb(value, scaleIntensity(value, M)) : rmsRgb(scaleIntensity(value, M));
        col.setRGB(rgb[0], rgb[1], rgb[2]);
      }
      mesh.setColorAt(L, col);
    }
    if (!laidOut.current) {
      mesh.instanceMatrix.needsUpdate = true;
      laidOut.current = true;
    }
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  });
  if (encoding !== "activations") return null;
  return <instancedMesh ref={ref} args={[geo, mat, 5]} frustumCulled={false} userData={{ navPart: "lod0-rms" }} />;
}

function ExplorerProbe({
  lod,
  expandedLayer,
  layout,
  activations,
  activationList,
  dotSample,
  dotRadius,
  live,
}: {
  lod: ExplorerLod;
  expandedLayer: number | null;
  layout: ExplorerLayout;
  activations: number;
  activationList: ComponentVisual[];
  dotSample: [number, number, number] | null;
  dotRadius: number;
  live: Record<string, unknown>;
}) {
  const { camera, size, gl } = useThree();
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
    const samples = activationList.map((c) => {
      tmp.set(c.position[0], c.position[1], c.position[2]).project(camera);
      return {
        layer: c.layer,
        dim: c.dim,
        value: c.activation,
        intensity: c.intensity ?? null,
        overflow: !!c.overflow,
        sx: (tmp.x * 0.5 + 0.5) * size.width,
        sy: (1 - (tmp.y * 0.5 + 0.5)) * size.height,
      };
    });
    const info = gl.info;
    (window as Window & { __gcLiveRender?: unknown }).__gcLiveRender = {
      ...live,
      lod,
      samples,
      geometries: info.memory.geometries,
      textures: info.memory.textures,
      programs: info.programs?.length ?? 0,
      calls: info.render.calls,
    };
    (window as Window & { __gcSamplePixel?: (sx: number, sy: number) => number[] }).__gcSamplePixel = (sx, sy) => {
      const canvas = gl.domElement;
      const dpr = gl.getPixelRatio();
      const x = Math.max(0, Math.min(canvas.width - 1, Math.round(sx * dpr)));
      const y = Math.max(0, Math.min(canvas.height - 1, Math.round(canvas.height - sy * dpr)));
      const buf = new Uint8Array(4);
      const ctx = gl.getContext();
      ctx.readPixels(x, y, 1, 1, ctx.RGBA, ctx.UNSIGNED_BYTE, buf);
      return [buf[0], buf[1], buf[2], buf[3]];
    };
  });
  return null;
}

export function ExplorerScene3D({
  lod,
  expandedLayer,
  selectedNodeId,
  onSelectNode,
  highlightLayer,
  dataSide,
  detail,
  operationTrace,
  operationTraceB = null,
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
  sensitivityFibers = [],
  fiberAnimate = false,
  onSelectResidual,
  residualSelection = null,
  linkMode = "selected",
  encoding = "structure",
  attentionHead = 2,
  deltaAvailable = false,
  frameId = null,
  overlay = "none",
  parentSnapA = null,
  parentSnapB = null,
  clock = { playback: "paused", rate: 2, k: null },
}: Props) {
  if (!detail || detail.mode === "none") detailViewProbe.mode = "none";
  const graph = useMemo(() => buildModelGraph(), []);
  const layout = useMemo(
    () => buildExplorerLayout(graph, { lod, expandedLayer, detail }),
    [graph, lod, expandedLayer, detail],
  );
  const sideVectors = useMemo(() => {
    if (!detail || detail.mode !== "matrix" || !detail.tensor) return null;
    const { layer, stage } = detail.tensor;
    const cols = matrixWeightShape?.cols ?? detail.cols ?? 64;
    const rows = matrixWeightShape?.rows ?? detail.rows ?? 64;
    const inStage = ({ 2: 1, 3: 1, 4: 1, 10: 9, 13: 12, 14: 12, 16: 15, 19: 18 } as Record<number, number>)[stage];
    const take = (snap: typeof snapA, st: number, n: number) => {
      if (!snap || st === undefined) return null;
      const raw = activationSlice(snap, layer, st);
      if (!raw) return null;
      return raw.length === n ? raw : raw.subarray(0, n);
    };
    return {
      inputA: take(snapA, inStage, cols),
      inputB: take(snapB, inStage, cols),
      outputA: take(snapA, stage, rows),
      outputB: take(snapB, stage, rows),
      parentInputA: take(parentSnapA, inStage, cols),
      parentOutputA: take(parentSnapA, stage, rows),
      parentInputB: take(parentSnapB, inStage, cols),
      parentOutputB: take(parentSnapB, stage, rows),
    };
  }, [detail, snapA, snapB, parentSnapA, parentSnapB, matrixWeightShape]);

  const matrixTensor = useMemo(() => {
    if (!detail || detail.mode !== "matrix" || !detail.tensor) return null;
    const { layer, stage } = detail.tensor;
    const head = detail.attHead ?? -1;
    if (detail.matrixSource === "weight") {
      if(!matrixWeightShape || !matrixWeightA || matrixWeightShape.rows!==detail.rows || matrixWeightShape.cols!==detail.cols) return null;
      const { rows, cols } = matrixWeightShape;
      if (matrixWeightA.length !== rows * cols) return null;
      return {
        viewA: { values: matrixWeightA, rows, cols },
        viewB: matrixWeightB && matrixWeightB.length === matrixWeightA.length ? { values: matrixWeightB, rows, cols } : null,
      };
    }
    const viewA = tensorViewForNode(snapA, layer, stage, head, inspectPositionA);
    const viewB = tensorViewForNode(snapB, layer, stage, head, inspectPositionB);
    const adapt = (v:typeof viewA) => {
      if(!v) return null;
      const probability = ["output/softmax","output/prediction"].includes(detail.ownerId);
      const values = probability ? Float32Array.from(softmaxDistribution(v.values).probs) : v.values;
      return {...v,values,rows:detail.rows ?? v.rows,cols:stage===7||stage===8?v.cols:detail.cols ?? v.cols};
    };
    const a=adapt(viewA), b=adapt(viewB);
    if(dataSide==="B")return {viewA:b,viewB:b};
    if(dataSide==="diff"&&a&&b&&a.cols!==b.cols){
      // Compare only matching (head, token) addresses.
      const cols=Math.min(a.cols,b.cols);
      const trim=(v:NonNullable<typeof a>)=>({...v,cols,values:Float32Array.from({length:cols*v.rows},(_,i)=>v.values[Math.floor(i/cols)*v.cols+i%cols])});
      return {viewA:trim(a),viewB:trim(b)};
    }
    return {viewA:a,viewB:b};
  }, [detail, dataSide, snapA, snapB, inspectPositionA, inspectPositionB, matrixWeightA, matrixWeightB, matrixWeightShape]);
  const idToNode = useMemo(() => {
    const m = new Map<string, ModelNode>();
    for (const n of graph.nodes) m.set(n.id, n);
    return m;
  }, [graph]);

  const fiberValues = useMemo(() => {
    if (dataSide === "A" || !operationTrace?.series?.w || !operationTrace.terms || !detail?.tensor) return null;
    const { layer, stage } = detail.tensor;
    const inStage = ({ 2: 1, 3: 1, 4: 1, 10: 9, 13: 12, 14: 12, 16: 15, 19: 18 } as Record<number, number>)[stage];
    if (inStage === undefined) return null;
    const xB = snapB && activationSlice(snapB, layer, inStage);
    const w = operationTrace.series.w;
    if (!xB) return null;
    const out = new Float32Array(operationTrace.terms.length);
    const n = Math.min(operationTrace.terms.length, w.length, xB.length);
    for (let i = 0; i < n; i++) {
      const cB = linearTerm(xB[i] ?? 0, w[i] ?? 0);
      out[i] = dataSide === "diff" ? cB - (operationTrace.terms[i] ?? 0) : cB;
    }
    return out;
  }, [dataSide, operationTrace, detail, snapB]);

  const fiberValuesB = useMemo(() => {
    if (!operationTraceB?.terms) return fiberValues;
    if (dataSide === "A") return null;
    if (dataSide === "B") return Float32Array.from(operationTraceB.terms);
    if (!operationTrace?.terms) return fiberValues;
    const n = Math.max(operationTrace.terms.length, operationTraceB.terms.length);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const a = operationTrace.terms[i];
      const b = operationTraceB.terms[i];
      out[i] = a == null || b == null ? 0 : b - a;
    }
    return out;
  }, [dataSide, fiberValues, operationTrace, operationTraceB]);

  const activations = useMemo(
    () => (lod >= 1 ? explorerActivations(snapA, snapB, dataSide, lod, expandedLayer, encoding, deltaAvailable) : []),
    [snapA, snapB, dataSide, lod, expandedLayer, encoding, deltaAvailable],
  );

  const residualFibers = useMemo(() => {
    if (lod !== 1 || (detail && detail.mode !== "none")) return [];
    if (!snapA && !snapB) return [];
    return buildResidualFibers({
      snapA,
      snapB,
      dataSide,
      deltaAvailable,
      selection: residualSelection,
      lod,
      expandedLayer,
      M: scaleM("residualSigned").M,
    });
  }, [lod, detail, snapA, snapB, dataSide, deltaAvailable, residualSelection, expandedLayer]);

  const dotSample = useMemo(() => {
    if (lod < 1) return null;
    const layer = expandedLayer === 2 ? 1 : 2;
    if (lod >= 2 && expandedLayer === layer) return null;
    const sx = getRenderSettings().panels.spacingX;
    const p = dimWorld(layer, 27);
    p.x += shiftedPanelX(layer, sx, { lod, expandedLayer }) - (layer - 2) * sx;
    return [p.x, p.y, p.z] as [number, number, number];
  }, [lod, expandedLayer]);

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
      {lod === 1 ? (
        <group userData={{ navPart: "residual" }}>
          <FiberInstancedRenderer
            fibers={residualFibers}
            animate={false}
            capacity={RESIDUAL_FIBER_CAPACITY}
            preMapped
            palette="residual"
          />
        </group>
      ) : null}
      {lod === 1 && sensitivityFibers.length > 0 ? (
        <group userData={{navPart:"sensitivity"}}><FiberInstancedRenderer fibers={sensitivityFibers} animate={fiberAnimate} /></group>
      ) : null}
      {lod === 1 && residualSelection ? (
        <SelectionRing layer={residualSelection.layer} dim={residualSelection.dim} />
      ) : null}
      {lod === 0 ? (
        <Lod0RouteMarkers
          snapA={snapA}
          snapB={snapB}
          dataSide={dataSide}
          deltaAvailable={deltaAvailable}
          encoding={encoding}
        />
      ) : null}
      {lod >= 1 ? (
        <ComponentField
          components={activations}
          renderOrder={2}
          muted={!!detail && detail.mode !== "none"}
          onSelect={(sel) => {
            if (!sel||detail) return;
            onSelectResidual?.(sel);
            const node = idToNode.get(`block/${sel.layer}`);
            if (node) onSelectNode(node);
          }}
        />
      ) : null}
      {lod !== 1
        ? layout.routes.map((route) => {
            let color = routeColor(route);
            if (encoding === "activations" && lod === 2) {
              const fromStage = stageOf(route.from);
              const layerMatch = /^block\/(\d+)\//.exec(route.from);
              if (fromStage != null && layerMatch) {
                const value = stageMeasureSide(
                  snapA,
                  snapB,
                  Number(layerMatch[1]),
                  fromStage,
                  attentionHead,
                  dataSide,
                  deltaAvailable,
                );
                if (value != null) {
                  const M = fromStage === 7 ? scaleM("scoresRowRms").M : fromStage === 8 ? scaleM("probsRowMax").M : scaleM("stageRms", fromStage).M;
                  const intensity = scaleIntensity(value, M);
                  color = rgbHex(dataSide === "diff" ? signedRgb(value, intensity) : rmsRgb(intensity));
                }
              }
            }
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
      {layout.picks.map((pick) => {
        if (!pick.pickable) return null;
        const node = idToNode.get(pick.id);
        const stage = node?.stage;
        const sel = selectedNodeId === pick.id;
        const weightStage = stage != null && [2, 3, 4, 10, 13, 14, 16].includes(stage);
        const encodingDim = (encoding === "weights" && !weightStage) || (encoding === "activations" && weightStage);
        const name =
          lod === 2 && stage !== undefined
            ? (STAGE_SHORT[stage] ?? node?.label ?? pick.id)
            : lod === 0
              ? lod0Name(pick.id)
              : (node?.label ?? pick.id);
        let nodeColor = solidColor(pick.id, stage, sel);
        let liveValue: number | null = null;
        if (encoding === "activations" && !sel) {
          if (lod === 0) {
            const m = lod0NodeMeasure(pick.id, snapA, snapB, dataSide, deltaAvailable);
            liveValue = m.value;
            if (liveValue != null) {
              const M =
                pick.id === "output"
                  ? scaleM(dataSide === "diff" ? "predictionDelta" : "predictionMax").M
                  : pick.id === "embedding" || pick.id === "input"
                    ? scaleM("embeddingRms").M
                    : scaleM("blockDeltaRms").M;
              const intensity = scaleIntensity(liveValue, M);
              nodeColor = rgbHex(m.kind === "rms" && dataSide !== "diff" ? rmsRgb(intensity) : signedRgb(liveValue, intensity));
            } else {
              nodeColor = "#6b7280";
            }
          } else if (lod === 2 && stage !== undefined && node?.layer != null) {
            liveValue = stageMeasureSide(snapA, snapB, node.layer, stage, attentionHead, dataSide, deltaAvailable);
            if (liveValue != null) {
              const M = stage === 7 ? scaleM("scoresRowRms").M : stage === 8 ? scaleM("probsRowMax").M : scaleM("stageRms", stage).M;
              const intensity = scaleIntensity(liveValue, M);
              nodeColor = rgbHex(dataSide === "diff" ? signedRgb(liveValue, intensity) : rmsRgb(intensity));
            } else {
              nodeColor = "#6b7280";
            }
          }
        }
        return (
          <group key={pick.id} position={pick.world} userData={{navPart:pick.id, liveValue}}>
            <mesh
              scale={sel ? 1.12 : 1}
              frustumCulled={false}
              renderOrder={1}
              castShadow={false}
              userData={{ gcNav: { kind: "node", id: pick.id, layer: node?.layer, stage: node?.stage ?? globalStages[pick.id] }, liveValue }}

            >
              <boxGeometry args={[half[0] * 2, half[1] * 2, half[2] * 2]} />
              <meshBasicMaterial
                color={nodeColor}
                toneMapped={false}
                fog={false}
                transparent={!!detail && detail.mode !== "none"}
                opacity={detail && detail.mode !== "none" ? 0.07 : encodingDim ? 0.18 : 1}
                depthWrite={!detail || detail.mode === "none"}
              />
            </mesh>
            <SolidLabel text={name} y={half[1] + 0.03} size={labelSize} />
          </group>
        );
      })}
      {detail?.mode === "matrix" && layout.detailAnchor ? (
        <group name="nav-tensor" userData={{owner:detail.ownerId,navPart:"tensor",navAnchor:layout.detailAnchor}}>{matrixTensor?.viewA && <TensorField
          position={layout.detailAnchor}
          values={matrixTensor.viewA.values}
          valuesB={matrixTensor.viewB?.values ?? null}
          mode={dataSide}
          rows={matrixTensor.viewA.rows}
          cols={matrixTensor.viewA.cols}
          inputValues={sideVectors?.inputA ?? null}
          outputValues={sideVectors?.outputA ?? null}
          inputB={sideVectors?.inputB ?? null}
          outputB={sideVectors?.outputB ?? null}
          parentInput={dataSide === "B" ? sideVectors?.parentInputB ?? null : sideVectors?.parentInputA ?? null}
          parentOutput={dataSide === "B" ? sideVectors?.parentOutputB ?? null : sideVectors?.parentOutputA ?? null}
          pickedFlat={matrixPickedFlat}
          linkMode={linkMode}
          ownerLayer={detail.tensor?.layer}
          ownerStage={detail.tensor?.stage}
          ownerId={detail.ownerId}
          onPickCell={(_r, _c, flat) => onMatrixPick(flat)}
          matrixSource={detail.matrixSource === "weight" ? "weight" : "activation"}
          visibleCols={
            detail.tensor?.stage === 7 || detail.tensor?.stage === 8
              ? dataSide === "B"
                ? (snapB?.position ?? 0) + 1
                : dataSide === "diff"
                  ? Math.min(snapA?.position ?? 0, snapB?.position ?? snapA?.position ?? 0) + 1
                  : (snapA?.position ?? snapB?.position ?? 0) + 1
              : matrixTensor.viewA.cols
          }
          frameId={frameId}
          clock={clock}
          overlay={overlay}
          temporalAvailable={!!(dataSide === "B" ? parentSnapB : parentSnapA)}
        />}</group>
      ) : null}
      {detail?.mode === "operation" && layout.detailAnchor ? (
        <group name="nav-operation" userData={{owner:detail.ownerId,navPart:"operation",navAnchor:layout.detailAnchor}}>{operationTrace && Number.isFinite(operationTrace.resultValue) && <OperationField
          anchor={layout.detailAnchor}
          trace={operationTrace}
          traceB={operationTraceB}
          termIndex={detail.termIndex}
          onPickTerm={onPickTerm}
          fiberValues={fiberValuesB}
          dataSide={dataSide}
          frameId={frameId}
          clock={clock}
          overlay={overlay}
          temporalAvailable={!!(dataSide === "B" ? parentSnapB : parentSnapA)}
          head={detail.tensor?.head}
          probability={["output/softmax", "output/prediction"].includes(detail.ownerId)}
          parentSnap={dataSide === "B" ? parentSnapB : parentSnapA}
          layer={detail.tensor?.layer ?? 2}
          inputStage={({ 2: 1, 3: 1, 4: 1, 10: 9, 13: 12, 14: 12, 16: 15, 19: 18 } as Record<number, number>)[detail.tensor?.stage ?? 10] ?? 9}
          outputStage={detail.tensor?.stage ?? 10}
          outputIndex={detail.outputIndex ?? 0}
        />}</group>
      ) : null}
      <ExplorerProbe
        lod={lod}
        expandedLayer={expandedLayer}
        layout={layout}
        activations={activations.length}
        activationList={activations}
        dotSample={dotSample}
        dotRadius={getRenderSettings().nodes.radius}
        live={{
          encoding,
          dataSide,
          residualFibers: residualFibers.length,
          scaleM: scaleM(lod <= 0 ? "blockDeltaRms" : lod === 1 ? "residualSigned" : "stageRms", 17).M,
          frameHint: snapA?.position ?? snapB?.position ?? null,
        }}
      />
    </group>
  );
}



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
