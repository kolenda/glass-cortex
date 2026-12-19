import type { GenCapture, GenTensorDesc } from "../generation/engineTypes.ts";
import {
  GC_INSPECTION_DESC_COUNT,
  GC_STAGE_ATTENTION_PROBS,
  GC_STAGE_ATTENTION_SCORES,
  INSPECTION_SCHEMA_VERSION,
} from "./stages.ts";
import { validateSnapshot } from "./validateSnapshot.ts";

export type TensorDescriptor = {
  stage: number;
  layer: number;
  head: number;
  offsetFloats: number;
  rows: number;
  cols: number;
  rank: number;
};

export type PositionSnapshot = {
  sessionId: number;
  position: number;
  schemaVersion: number;
  floatCount: number;
  values: Float32Array;
  descriptors: TensorDescriptor[];
  timingMs: number;
};

export type DescriptorIndex = Map<string, TensorDescriptor>;

export function descriptorKey(layer: number, stage: number, head: number): string {
  return `${layer}:${stage}:${head}`;
}

export function indexDescriptors(descriptors: readonly TensorDescriptor[]): DescriptorIndex {
  const index: DescriptorIndex = new Map();
  for (const d of descriptors) index.set(descriptorKey(d.layer, d.stage, d.head), d);
  return index;
}

function copyDescriptors(raw: readonly GenTensorDesc[] | readonly TensorDescriptor[]): TensorDescriptor[] {
  return raw.map((d) => ({
    stage: d.stage,
    layer: d.layer,
    head: d.head,
    offsetFloats: d.offsetFloats,
    rows: d.rows,
    cols: d.cols,
    rank: d.rank,
  }));
}

export function snapshotFromCapture(
  sessionId: number,
  capture: {
    position: number;
    schemaVersion: number;
    floatCount: number;
    values: Float32Array | ArrayLike<number>;
    descriptors: readonly GenTensorDesc[] | readonly TensorDescriptor[];
  },
  timingMs: number,
): PositionSnapshot | { error: string } {
  const values =
    capture.values instanceof Float32Array ? new Float32Array(capture.values) : Float32Array.from(capture.values);
  const snap: PositionSnapshot = {
    sessionId,
    position: capture.position,
    schemaVersion: capture.schemaVersion,
    floatCount: capture.floatCount,
    values,
    descriptors: copyDescriptors(capture.descriptors),
    timingMs,
  };
  const validation = validateSnapshot(snap);
  if (!validation.ok) return { error: validation.error };
  return snap;
}

export function snapshotFromGenCapture(
  sessionId: number,
  capture: GenCapture,
  timingMs: number,
): PositionSnapshot | { error: string } {
  return snapshotFromCapture(sessionId, capture, timingMs);
}

export function attentionShapeError(snap: PositionSnapshot): string | null {
  const w = snap.position + 1;
  for (const d of snap.descriptors) {
    if (d.stage !== GC_STAGE_ATTENTION_SCORES && d.stage !== GC_STAGE_ATTENTION_PROBS) continue;
    if (d.rows !== 8 || d.cols !== w) {
      return `attention [${d.rows},${d.cols}] != [8,${w}] at layer ${d.layer} stage ${d.stage}`;
    }
  }
  return null;
}

export function expectedCaptureMeta(): { schemaVersion: number; descCount: number } {
  return { schemaVersion: INSPECTION_SCHEMA_VERSION, descCount: GC_INSPECTION_DESC_COUNT };
}
