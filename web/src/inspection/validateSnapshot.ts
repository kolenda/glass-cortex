import {
  GC_INSPECTION_DESC_COUNT,
  GC_STAGE_ATTENTION_PROBS,
  GC_STAGE_ATTENTION_SCORES,
  INSPECTION_SCHEMA_VERSION,
} from "./stages.ts";
import type { PositionSnapshot, TensorDescriptor } from "./types.ts";

export type SnapshotValidation =
  | { ok: true }
  | { ok: false; error: string };

function stageKey(d: TensorDescriptor): string {
  return `${d.layer}:${d.stage}:${d.head}`;
}

export function validateSnapshot(snap: PositionSnapshot | null): SnapshotValidation {
  if (!snap) return { ok: false, error: "no snapshot" };
  if (snap.schemaVersion !== INSPECTION_SCHEMA_VERSION) {
    return { ok: false, error: `schema version ${snap.schemaVersion} != ${INSPECTION_SCHEMA_VERSION}` };
  }
  if (!Number.isInteger(snap.position) || snap.position < 0) {
    return { ok: false, error: `invalid position ${snap.position}` };
  }
  if (snap.values.length !== snap.floatCount) {
    return { ok: false, error: `buffer length ${snap.values.length} != floatCount ${snap.floatCount}` };
  }
  const desc = snap.descriptors;
  if (desc.length !== GC_INSPECTION_DESC_COUNT) {
    return { ok: false, error: `expected ${GC_INSPECTION_DESC_COUNT} descriptors, got ${desc.length}` };
  }
  const seen = new Set<string>();
  const width = snap.position + 1;
  for (let i = 0; i < desc.length; i++) {
    const d = desc[i];
    if (d.rows <= 0 || d.cols <= 0) return { ok: false, error: `descriptor ${i} empty shape` };
    if (d.offsetFloats < 0 || d.offsetFloats + d.rows * d.cols > snap.floatCount) {
      return { ok: false, error: `descriptor ${i} out of buffer` };
    }
    if (d.stage === GC_STAGE_ATTENTION_SCORES || d.stage === GC_STAGE_ATTENTION_PROBS) {
      if (d.rows !== 8 || d.cols !== width) {
        return { ok: false, error: `attention descriptor ${i} shape [${d.rows},${d.cols}] != [8,${width}]` };
      }
    }
    const k = stageKey(d);
    if (seen.has(k)) return { ok: false, error: `duplicate descriptor ${k}` };
    seen.add(k);
  }
  return { ok: true };
}
