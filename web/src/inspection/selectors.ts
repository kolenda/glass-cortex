import { GC_STAGE_BLOCK_OUTPUT, GC_STAGE_ATTENTION_PROBS } from "./stages";
import type { PositionSnapshot, SessionInfo } from "./types";
import type { RunResult } from "../worker/inference.worker";
import { SENS_FLOATS } from "../sensitivity";

function findDesc(
  snap: PositionSnapshot,
  stage: number,
  layer: number,
  head = -1,
): { offset: number; cols: number; rows: number } | null {
  for (const d of snap.descriptors) {
    if (d.stage !== stage) continue;
    if (d.layer !== layer) continue;
    if (head >= 0 && d.head >= 0 && d.head !== head) continue;
    return { offset: d.offsetFloats, cols: d.cols, rows: d.rows };
  }
  return null;
}

/** Build RunResult-compatible view from last-position capture (fibers need separate S). */
export function runResultFromSnapshot(
  session: SessionInfo,
  snap: PositionSnapshot,
  logits: Float32Array,
  attentionL4: Float32Array[],
  top5: RunResult["top5"],
): RunResult {
  const { nLayers, dim, nHeads } = session;
  const w = snap.position + 1;
  const blockOutputs = new Float32Array(nLayers * dim);
  for (let l = 0; l < nLayers; l++) {
    const d = findDesc(snap, GC_STAGE_BLOCK_OUTPUT, l);
    if (!d) continue;
    blockOutputs.set(snap.values.subarray(d.offset, d.offset + dim), l * dim);
  }
  const layerAttention: Float32Array[][] = [];
  for (let l = 0; l < nLayers; l++) {
    layerAttention[l] = [];
    const probs = findDesc(snap, GC_STAGE_ATTENTION_PROBS, l);
    for (let h = 0; h < nHeads; h++) {
      const row = new Float32Array(w);
      if (probs) {
        const off = probs.offset + h * w;
        row.set(snap.values.subarray(off, off + w));
      }
      layerAttention[l][h] = row;
    }
  }
  const emptySens = new Float32Array(SENS_FLOATS);
  return {
    ids: session.ids,
    tokenLabels: session.tokenLabels,
    logits,
    attention: attentionL4,
    top5,
    blockOutputs,
    layerAttention,
    sensitivity: emptySens,
    nLayers,
    dim,
  };
}