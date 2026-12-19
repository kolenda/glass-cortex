import type { PositionSnapshot } from "./types.ts";
import { GC_STAGE_ATTENTION_PROBS } from "./stages.ts";

export type AttentionRowModel = {
  t: number;
  probA: number | null;
  probB: number | null;
  deltaPp: number | null;
};

export function attentionStride(snap: PositionSnapshot | null, position: number): number {
  if (snap && Number.isInteger(snap.position) && snap.position >= 0) return snap.position + 1;
  return Math.max(0, position + 1);
}

export function attentionRowsFromSnapshots(
  snapA: PositionSnapshot | null,
  snapB: PositionSnapshot | null,
  positionA: number,
  positionB: number,
  layer: number,
  head: number,
): AttentionRowModel[] {
  const pA = snapA?.position ?? positionA;
  const pB = snapB?.position ?? positionB;
  const rowA = rowFor(snapA, pA, layer, head);
  const rowB = rowFor(snapB, pB, layer, head);
  const w = Math.max(rowA?.length ?? 0, rowB?.length ?? 0, attentionStride(snapA, pA), attentionStride(snapB, pB));
  return Array.from({ length: w }, (_, t) => {
    const a = rowA && t <= pA && t < rowA.length ? rowA[t] : null;
    const b = rowB && t <= pB && t < rowB.length ? rowB[t] : null;
    const deltaPp = a != null && b != null ? (b - a) * 100 : null;
    return { t, probA: a, probB: b, deltaPp };
  });
}

function rowFor(
  snap: PositionSnapshot | null,
  position: number,
  layer: number,
  head: number,
): Float32Array | null {
  if (!snap) return null;
  const w = attentionStride(snap, position);
  if (w <= 0) return null;
  const d = snap.descriptors.find((x) => x.stage === GC_STAGE_ATTENTION_PROBS && x.layer === layer);
  if (!d) return null;
  const stride = d.cols > 0 ? d.cols : w;
  const row = new Float32Array(w);
  const n = Math.min(w, stride);
  row.set(snap.values.subarray(d.offsetFloats + head * stride, d.offsetFloats + head * stride + n));
  return row;
}
