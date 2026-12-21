import { findDescriptor, logitsFromSnapshot } from "./tensorResolver.ts";
import { softmaxDistribution } from "./distribution.ts";
import { rmsOf } from "./scaleMap.ts";
import type { PositionSnapshot } from "./types.ts";
import type { DataSide } from "../scene/sceneTypes.ts";
import { GC_STAGE_BLOCK_OUTPUT } from "./stages.ts";

export type MeasureSide = "A" | "B" | "diff";

function mixScalar(a: number | null, b: number | null, side: MeasureSide, deltaAvailable: boolean): number | null {
  if (side === "B") return b;
  if (side === "diff") {
    if (!deltaAvailable || a == null || b == null) return null;
    return b - a;
  }
  return a;
}

function slice(snap: PositionSnapshot | null, layer: number, stage: number, head = -1): Float32Array | null {
  if (!snap) return null;
  const d = findDescriptor(snap, layer, stage, head);
  if (!d) return null;
  if (head >= 0 && (stage === 7 || stage === 8)) {
    const w = d.cols;
    const start = d.offset + head * w;
    return snap.values.subarray(start, start + w);
  }
  return snap.values.subarray(d.offset, d.offset + d.rows * d.cols);
}

export function residualValue(
  snapA: PositionSnapshot | null,
  snapB: PositionSnapshot | null,
  layer: number,
  dim: number,
  side: MeasureSide,
  deltaAvailable: boolean,
): number | null {
  const a = slice(snapA, layer, 17);
  const b = slice(snapB, layer, 17);
  const va = a && dim >= 0 && dim < a.length ? a[dim] : null;
  const vb = b && dim >= 0 && dim < b.length ? b[dim] : null;
  return mixScalar(va, vb, side, deltaAvailable);
}

/** Block-output (stage 17) activation for one component; snaps preferred over compare caches. */
export function componentActivationAt(
  snapA: PositionSnapshot | null,
  snapB: PositionSnapshot | null,
  layer: number,
  dim: number,
  dataSide: MeasureSide,
  deltaAvailable: boolean,
  blockOutputsA?: ArrayLike<number> | null,
  blockOutputsB?: ArrayLike<number> | null,
  stride = 64,
): { a: number | null; b: number | null; display: number | null } {
  const aSnap = residualValue(snapA, null, layer, dim, "A", false);
  const bSnap = residualValue(null, snapB, layer, dim, "B", false);
  const displaySnap = residualValue(snapA, snapB, layer, dim, dataSide, deltaAvailable);
  if (aSnap != null || bSnap != null || displaySnap != null) {
    return { a: aSnap, b: bSnap, display: displaySnap };
  }
  const idx = layer * stride + dim;
  const a = blockOutputsA != null && idx >= 0 && idx < blockOutputsA.length ? blockOutputsA[idx]! : null;
  const b = blockOutputsB != null && idx >= 0 && idx < blockOutputsB.length ? blockOutputsB[idx]! : null;
  const finite = (v: number | null) => (v != null && Number.isFinite(v) ? v : null);
  const fa = finite(a);
  const fb = finite(b);
  return { a: fa, b: fb, display: mixScalar(fa, fb, dataSide, deltaAvailable) };
}

export const LOD1_COMPONENT_STAGE = GC_STAGE_BLOCK_OUTPUT;

export function residualRms(
  snapA: PositionSnapshot | null,
  snapB: PositionSnapshot | null,
  layer: number,
  side: MeasureSide,
  deltaAvailable: boolean,
): number | null {
  const a = rmsOf(slice(snapA, layer, 17));
  const b = rmsOf(slice(snapB, layer, 17));
  return mixScalar(a, b, side, deltaAvailable);
}

export function blockDeltaRms(
  snapA: PositionSnapshot | null,
  snapB: PositionSnapshot | null,
  layer: number,
  side: MeasureSide,
  deltaAvailable: boolean,
): number | null {
  const measure = (snap: PositionSnapshot | null) => {
    const inn = slice(snap, layer, 0);
    const out = slice(snap, layer, 17);
    if (!inn || !out || inn.length !== out.length) return null;
    const diff = new Float32Array(out.length);
    for (let i = 0; i < out.length; i++) diff[i] = out[i] - inn[i];
    return rmsOf(diff);
  };
  return mixScalar(measure(snapA), measure(snapB), side, deltaAvailable);
}

export function embeddingRms(
  snapA: PositionSnapshot | null,
  snapB: PositionSnapshot | null,
  side: MeasureSide,
  deltaAvailable: boolean,
): number | null {
  return mixScalar(rmsOf(slice(snapA, 0, 0)), rmsOf(slice(snapB, 0, 0)), side, deltaAvailable);
}

export function finalRms(
  snapA: PositionSnapshot | null,
  snapB: PositionSnapshot | null,
  side: MeasureSide,
  deltaAvailable: boolean,
): number | null {
  const a = rmsOf(slice(snapA, -1, 18) ?? slice(snapA, 4, 17));
  const b = rmsOf(slice(snapB, -1, 18) ?? slice(snapB, 4, 17));
  return mixScalar(a, b, side, deltaAvailable);
}

export function predictionMax(
  snapA: PositionSnapshot | null,
  snapB: PositionSnapshot | null,
  side: MeasureSide,
  deltaAvailable: boolean,
): number | null {
  const maxP = (snap: PositionSnapshot | null) => {
    if (!snap) return null;
    const logits = logitsFromSnapshot(snap);
    if (!logits) return null;
    const dist = softmaxDistribution(logits);
    let m = 0;
    for (let i = 0; i < dist.probs.length; i++) m = Math.max(m, dist.probs[i]);
    return m;
  };
  return mixScalar(maxP(snapA), maxP(snapB), side, deltaAvailable);
}

export function stageMeasure(
  snap: PositionSnapshot | null,
  layer: number,
  stage: number,
  head: number,
): number | null {
  if (!snap) return null;
  if (stage === 7) return rmsOf(slice(snap, layer, 7, head));
  if (stage === 8) {
    const row = slice(snap, layer, 8, head);
    if (!row) return null;
    let m = 0;
    for (let i = 0; i < row.length; i++) m = Math.max(m, row[i]);
    return m;
  }
  return rmsOf(slice(snap, layer, stage));
}

export function stageMeasureSide(
  snapA: PositionSnapshot | null,
  snapB: PositionSnapshot | null,
  layer: number,
  stage: number,
  head: number,
  side: MeasureSide,
  deltaAvailable: boolean,
): number | null {
  return mixScalar(stageMeasure(snapA, layer, stage, head), stageMeasure(snapB, layer, stage, head), side, deltaAvailable);
}

export function lod0NodeMeasure(
  id: string,
  snapA: PositionSnapshot | null,
  snapB: PositionSnapshot | null,
  side: MeasureSide,
  deltaAvailable: boolean,
): { value: number | null; kind: "rms" | "signed" | "prob"; unit: string } {
  const block = /^block\/(\d)$/.exec(id);
  if (block) {
    return {
      value: blockDeltaRms(snapA, snapB, Number(block[1]), side, deltaAvailable),
      kind: "rms",
      unit: "RMS(stage17−stage0)",
    };
  }
  if (id === "embedding" || id === "input") {
    return { value: embeddingRms(snapA, snapB, side, deltaAvailable), kind: "rms", unit: "RMS" };
  }
  if (id === "output") {
    return { value: predictionMax(snapA, snapB, side, deltaAvailable), kind: "prob", unit: "probability" };
  }
  return { value: null, kind: "rms", unit: "RMS" };
}

export function asDataSide(side: DataSide): MeasureSide {
  return side;
}
