import { GC_INSPECTION_DESC_COUNT, INSPECTION_SCHEMA_VERSION } from "./stages.ts";
import type { PositionSnapshot, TensorDescriptor } from "./types";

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
  const desc = snap.descriptors;
  if (desc.length !== GC_INSPECTION_DESC_COUNT) {
    return { ok: false, error: `expected ${GC_INSPECTION_DESC_COUNT} descriptors, got ${desc.length}` };
  }
  const seen = new Set<string>();
  for (let i = 0; i < desc.length; i++) {
    const d = desc[i];
    if (d.rows <= 0 || d.cols <= 0) return { ok: false, error: `descriptor ${i} empty shape` };
    if (d.offsetFloats < 0 || d.offsetFloats + d.rows * d.cols > snap.floatCount) {
      return { ok: false, error: `descriptor ${i} out of buffer` };
    }
    const k = stageKey(d);
    if (seen.has(k)) return { ok: false, error: `duplicate descriptor ${k}` };
    seen.add(k);
  }
  return { ok: true };
}