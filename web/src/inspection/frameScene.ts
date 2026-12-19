import { logitsFromSnapshot } from "./tensorResolver.ts";
import { runResultFromSnapshot } from "./selectors.ts";
import type { InspectionFrame, SideFrame } from "./inspectionTypes.ts";
import type { PositionSnapshot, SessionInfo } from "./types.ts";
import type { RunResult } from "../worker/types.ts";
import { GC_STAGE_ATTENTION_PROBS } from "./stages.ts";

function attentionFromSnap(snap: PositionSnapshot, nHeads: number): Float32Array[] {
  const w = snap.position + 1;
  const desc = snap.descriptors.find((x) => x.stage === GC_STAGE_ATTENTION_PROBS && x.layer === 4);
  const out: Float32Array[] = [];
  for (let h = 0; h < nHeads; h++) {
    const row = new Float32Array(w);
    if (desc) row.set(snap.values.subarray(desc.offsetFloats + h * w, desc.offsetFloats + h * w + w));
    out.push(row);
  }
  return out;
}

export function runResultFromSide(side: SideFrame): RunResult | null {
  if (!side.snapshot) return null;
  const session: SessionInfo = side.session ?? {
    sessionId: side.snapshot.sessionId,
    schemaVersion: side.snapshot.schemaVersion,
    ids: side.prefixIds ?? [],
    tokenLabels: side.prefixLabels ?? [],
    nLayers: 5,
    dim: 64,
    nHeads: 8,
    seqLen: 512,
  };
  const logits = side.logits ?? logitsFromSnapshot(side.snapshot, 512) ?? new Float32Array(512);
  return runResultFromSnapshot(session, side.snapshot, logits, attentionFromSnap(side.snapshot, 8), side.top5 ?? []);
}

export function sceneFromFrame(frame: InspectionFrame | null): {
  snapA: PositionSnapshot | null;
  snapB: PositionSnapshot | null;
  sideA: RunResult | null;
  sideB: RunResult | null;
  positionA: number;
  positionB: number;
} {
  if (!frame) {
    return { snapA: null, snapB: null, sideA: null, sideB: null, positionA: 0, positionB: 0 };
  }
  return {
    snapA: frame.A.snapshot,
    snapB: frame.B.snapshot,
    sideA: runResultFromSide(frame.A),
    sideB: runResultFromSide(frame.B),
    positionA: frame.A.snapshot?.position ?? frame.A.source?.p ?? 0,
    positionB: frame.B.snapshot?.position ?? frame.B.source?.p ?? 0,
  };
}

export function englishLagLabel(displayedK: number | null, requestedK: number | null): string | null {
  if (displayedK == null || requestedK == null || displayedK === requestedK) return null;
  return `Displaying k=${displayedK} · waiting for k=${requestedK}`;
}
