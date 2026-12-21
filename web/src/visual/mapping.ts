import { Vector3 } from "three";
import { dimWorld, fiberControl } from "../scene/layoutRuntime";
import type { RunResult } from "../worker/types";
import type { FiberEdge } from "../sensitivity";
import type { ComponentVisual, FiberVisual, VisualRole } from "./types";
import type { DataSide, SceneSelection } from "../scene/sceneTypes";
import type { PositionSnapshot } from "../inspection/types.ts";
import { activationFieldsForComponent } from "./componentEncoding.ts";

export type MapComponentsOptions = {
  encoding?: "structure" | "activations" | "weights";
  snapA?: PositionSnapshot | null;
  snapB?: PositionSnapshot | null;
  deltaAvailable?: boolean;
};

export function computeGlobalStrengthMax(
  a: Float32Array | null,
  b: Float32Array | null,
  diff: Float32Array | null,
): { global: number; ab: number } {
  let global = 1e-8;
  const scan = (arr: Float32Array | null) => {
    if (!arr) return;
    for (let i = 0; i < arr.length; i++) global = Math.max(global, Math.abs(arr[i]));
  };
  scan(a);
  scan(b);
  scan(diff);
  return { global, ab: global };
}

function roleForEdge(e: FiberEdge, selection: SceneSelection): VisualRole {
  if (!selection) return "normal";
  if (e.targetLayer === selection.layer && e.targetDim === selection.dim) return "incoming";
  if (e.sourceLayer === selection.layer && e.sourceDim === selection.dim) return "outgoing";
  return "background";
}

export function mapFibersToVisual(
  edges: FiberEdge[],
  selection: SceneSelection,
  strengthMax: number,
  dataSide: DataSide,
): FiberVisual[] {
  const cap = Math.max(strengthMax, 1e-8);
  return edges.map((edge) => {
    const a = dimWorld(edge.sourceLayer, edge.sourceDim);
    const b = dimWorld(edge.targetLayer, edge.targetDim);
    const c = fiberControl(
      a,
      b,
      edge.sourceLayer,
      edge.targetLayer,
      edge.sourceDim,
      edge.targetDim,
    );
    const role = roleForEdge(edge, selection);
    const mag = Math.abs(edge.strength);
    const vis = Math.min(1, mag / cap); // Profile mapping is applied once in the vertex shader.
    const sign =
      dataSide === "diff" ? Math.sign(edge.strength) || 1 : edge.strength >= 0 ? 1 : -1;
    return {
      edge,
      start: [a.x, a.y, a.z],
      control: [c.x, c.y, c.z],
      end: [b.x, b.y, b.z],
      role,
      visual: vis,
      sign,
    };
  });
}

function layerTint(layer: number, selection: SceneSelection): "cyan" | "amber" | "neutral" {
  if (!selection) return layer <= 1 ? "cyan" : layer >= 3 ? "amber" : "neutral";
  if (layer < selection.layer) return "cyan";
  if (layer > selection.layer) return "amber";
  return "neutral";
}

export function mapComponents(
  runA: RunResult | null,
  runB: RunResult | null,
  dataSide: DataSide,
  selection: SceneSelection,
  edges: FiberEdge[],
  options: MapComponentsOptions = {},
): ComponentVisual[] {
  if (!runA) return [];
  const encoding = options.encoding ?? "structure";
  const dim = runA.dim;
  const layers = runA.nLayers;
  const deltaAvailable = options.deltaAvailable ?? false;
  const inDims = new Set<string>();
  const outDims = new Set<string>();
  if (selection) {
    for (const e of edges) {
      if (e.targetLayer === selection.layer && e.targetDim === selection.dim) {
        inDims.add(`${e.sourceLayer}-${e.sourceDim}`);
      }
      if (e.sourceLayer === selection.layer && e.sourceDim === selection.dim) {
        outDims.add(`${e.targetLayer}-${e.targetDim}`);
      }
    }
  }
  const out: ComponentVisual[] = [];
  for (let L = 0; L < layers; L++) {
    for (let d = 0; d < dim; d++) {
      const p = dimWorld(L, d);
      const va = runA.blockOutputs[L * dim + d] ?? 0;
      const vb = runB?.blockOutputs[L * dim + d] ?? va;
      let value = va;
      if (dataSide === "B" && runB) value = vb;
      else if (dataSide === "diff" && runB) value = vb - va;

      let missing = false;
      let intensity: number | undefined;
      let overflow = false;
      if (encoding === "activations") {
        const fields = activationFieldsForComponent(
          L,
          d,
          dataSide,
          deltaAvailable,
          options.snapA ?? null,
          options.snapB ?? null,
          runA.blockOutputs,
          runB?.blockOutputs ?? null,
          dim,
        );
        missing = fields.missing;
        value = fields.activation;
        intensity = fields.intensity;
        overflow = fields.overflow;
      }

      let role: VisualRole = selection ? "background" : "normal";
      const key = `${L}-${d}`;
      if (selection?.layer === L && selection.dim === d) role = "selected";
      else if (inDims.has(key)) role = "incoming";
      else if (outDims.has(key)) role = "outgoing";
      else if (!selection) role = "normal";

      const row: ComponentVisual = {
        layer: L,
        dim: d,
        position: [p.x, p.y, p.z],
        activation: value,
        role,
        layerTint: encoding === "activations" ? layerTint(L, null) : layerTint(L, selection),
      };
      if (encoding === "activations") {
        row.signed = true;
        row.missing = missing;
        row.intensity = intensity;
        row.overflow = overflow;
      }
      out.push(row);
    }
  }
  return out;
}

export function syntheticFiberBench(count: number): FiberVisual[] {
  const edges: FiberEdge[] = [];
  for (let i = 0; i < count; i++) {
    edges.push({
      sourceLayer: i % 4,
      sourceDim: i % 64,
      targetLayer: (i % 4) + 1,
      targetDim: (i * 7) % 64,
      strength: Math.sin(i * 0.13) * 0.02,
      intermediate: false,
    });
  }
  return mapFibersToVisual(edges, null, 0.02, "A");
}