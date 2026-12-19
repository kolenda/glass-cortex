import { descriptorKey, indexDescriptors, type DescriptorIndex } from "./snapshotAdapter.ts";
import type { PositionSnapshot, SessionInfo } from "./types.ts";
import { validateSnapshot } from "./validateSnapshot.ts";

const descriptorIndexes = new WeakMap<PositionSnapshot, DescriptorIndex>();

export function descriptorsOf(snap: PositionSnapshot): DescriptorIndex {
  let index = descriptorIndexes.get(snap);
  if (!index) {
    index = indexDescriptors(snap.descriptors);
    descriptorIndexes.set(snap, index);
  }
  return index;
}

export type TensorRef = {
  layer: number;
  stage: number;
  head?: number;
  /** Flat index in stage buffer or row/col semantics per stage */
  index?: number;
  row?: number;
  col?: number;
  /** Historical token for K/V */
  t?: number;
};

export type EvalContext = {
  modelKey: string;
  sessionId: number;
  side: "A" | "B";
  p: number;
  queryPosition?: number;
  sourcePosition?: number;
};

export type KvSliceReader = (
  layer: number,
  kind: "K" | "V",
  kvHead: number,
  t0: number,
  t1: number,
  queryPosition: number,
) => Float32Array | { error: string };

export type WeightTileReader = (
  weightId: number,
  layer: number,
  r0: number,
  r1: number,
  c0: number,
  c1: number,
) => Float32Array | { error: string };

export function findDescriptor(
  snap: PositionSnapshot,
  layer: number,
  stage: number,
  head = -1,
): { offset: number; rows: number; cols: number } | null {
  const index = descriptorsOf(snap);
  const exact = index.get(descriptorKey(layer, stage, head));
  if (exact) return { offset: exact.offsetFloats, rows: exact.rows, cols: exact.cols };
  if (head >= 0) {
    const grouped = index.get(descriptorKey(layer, stage, -1));
    if (grouped) return { offset: grouped.offsetFloats, rows: grouped.rows, cols: grouped.cols };
  }
  for (const d of snap.descriptors) {
    if (d.stage !== stage) continue;
    if (d.layer !== layer) continue;
    if (head >= 0 && d.head >= 0 && d.head !== head) continue;
    return { offset: d.offsetFloats, rows: d.rows, cols: d.cols };
  }
  return null;
}

export function activationSlice(
  snap: PositionSnapshot,
  layer: number,
  stage: number,
  head = -1,
): Float32Array | null {
  const v = validateSnapshot(snap);
  if (!v.ok) return null;
  const d = findDescriptor(snap, layer, stage, head);
  if (!d) return null;
  return snap.values.subarray(d.offset, d.offset + d.rows * d.cols);
}

export function readScalar(
  snap: PositionSnapshot,
  layer: number,
  stage: number,
  flatIndex: number,
  head = -1,
): number | null {
  const buf = activationSlice(snap, layer, stage, head);
  if (!buf || flatIndex < 0 || flatIndex >= buf.length) return null;
  return buf[flatIndex];
}

export function headFromFlatIndex(i: number): { h: number; d: number } {
  const h = Math.floor(i / 8);
  const d = i % 8;
  return { h, d };
}

export function kvHeadForQueryHead(h: number): number {
  return Math.floor(h / 2);
}

export function logitsFromSnapshot(snap: PositionSnapshot, vocab = 512): Float32Array | null {
  const d = findDescriptor(snap, -1, 19, -1) ?? findDescriptor(snap, -1, 19);
  if (d) return snap.values.subarray(d.offset, d.offset + vocab);
  return null;
}

export function sessionTokenId(session: SessionInfo, p: number): number | null {
  if (p < 0 || p >= session.ids.length) return null;
  const id = session.ids[p];
  return Number.isInteger(id) ? id : null;
}