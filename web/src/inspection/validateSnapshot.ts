import {
  GC_INSPECTION_DESC_COUNT,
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
  if (!snap || !Array.isArray(snap.descriptors) || !(snap.values instanceof Float32Array)) return { ok: false, error: "no snapshot" };
  if (snap.schemaVersion !== INSPECTION_SCHEMA_VERSION) {
    return { ok: false, error: `schema version ${snap.schemaVersion} != ${INSPECTION_SCHEMA_VERSION}` };
  }
  if (!Number.isInteger(snap.position) || snap.position < 0 || snap.position >= 512) {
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
  const ranges: [number, number][] = [];
  for (let i = 0; i < desc.length; i++) {
    const d = desc[i];
    if (!d || !Number.isInteger(d.stage) || d.stage < 0 || d.stage > 19 || d.head !== -1 ||
        !Number.isInteger(d.layer) || (d.stage >= 18 ? d.layer !== -1 : d.layer < 0 || d.layer >= 5) ||
        !Number.isInteger(d.offsetFloats)) return { ok: false, error: "invalid descriptor address" };
    const matrix = d.stage >= 2 && d.stage <= 9;
    const rows = matrix ? ([3, 4, 6].includes(d.stage) ? 4 : 8)
      : d.stage === 19 ? 512 : [13, 14, 15].includes(d.stage) ? 172 : 64;
    const cols = matrix ? ([7, 8].includes(d.stage) ? width : 8) : 1;
    if (d.rows !== rows || d.cols !== cols || d.rank !== (cols === 1 ? 1 : 2))
      return { ok: false, error: "invalid descriptor shape" };
    ranges.push([d.offsetFloats, d.offsetFloats + rows * cols]);
    if (d.offsetFloats < 0 || d.offsetFloats + d.rows * d.cols > snap.floatCount) {
      return { ok: false, error: `descriptor ${i} out of buffer` };
    }
    const k = stageKey(d);
    if (seen.has(k)) return { ok: false, error: `duplicate descriptor ${k}` };
    seen.add(k);
  }
  ranges.sort((a, b) => a[0] - b[0]);
  if (ranges.some(([start], i) => start !== (i ? ranges[i - 1][1] : 0)) ||
      ranges[ranges.length - 1][1] !== snap.floatCount)
    return { ok: false, error: "overlap or gap in snapshot" };
  return { ok: true };
}
