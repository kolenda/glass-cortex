import type { DetailOperator } from "../inspection/inspectionTypes";
import { GC_STAGE_BLOCK_OUTPUT, GC_STAGE_FINAL_RMSNORM, GC_STAGE_LOGITS } from "../inspection/stages";
import { logitTrace, rmsnormTrace } from "../inspection/operationTraceOps";
import { activationSlice } from "../inspection/tensorResolver";
import { GC_WEIGHT_RMS_FINAL, type PositionSnapshot } from "../inspection/types";
import type { TraceServices } from "../inspection/operationTrace";
import { EMBED_DIM, EMBED_VOCAB, EMBED_WEIGHT_ID, deltaVectors, type EmbedSide } from "./embedding";
import type { Ranking } from "./ranking";

// A stage and index alone cannot distinguish a probability from its logit.
export function traceOperator(owner:string,stage:number):DetailOperator {
  if(stage===GC_STAGE_FINAL_RMSNORM)return "finalRms";
  if(stage!==GC_STAGE_LOGITS)return "stage";
  if(owner==="output/projection")return "projection";
  return owner==="output/softmax" || owner==="output/prediction" ? "probability" : "logit";
}

export type OutputView = "overview" | "rms" | "matrix" | "dot" | "input";
export function outputSide(snap: PositionSnapshot | null, ranking: Ranking | null, matrix: Float32Array | null,
  scales: Float32Array | null, id: number, j: number) {
  if (!snap || !ranking || matrix?.length !== EMBED_DIM * EMBED_VOCAB || scales?.length !== EMBED_DIM ||
      !Number.isInteger(id) || id < 0 || id >= EMBED_VOCAB || !Number.isInteger(j) || j < 0 || j >= EMBED_DIM) return null;
  const h = activationSlice(snap, 4, GC_STAGE_BLOCK_OUTPUT);
  if (h?.length !== EMBED_DIM) return null;
  // Both readers are synchronous, read-only views over the current model's static tiles.
  const services: TraceServices = { readWeight(weight, layer, start, end, c0, c1) {
    if (layer === 0 && end === start+1 && c0 === 0) {
      if (weight === GC_WEIGHT_RMS_FINAL && c1 === 1) return scales.subarray(start,end);
      if (weight === EMBED_WEIGHT_ID && c1 === EMBED_DIM) return matrix.subarray(start*EMBED_DIM,end*EMBED_DIM);
    }
    return { error: "Unknown projection tile" };
  }};
  const norm = rmsnormTrace(snap,-1,GC_STAGE_FINAL_RMSNORM,j,GC_WEIGHT_RMS_FINAL,services);
  const dot = logitTrace(snap,id,services);
  if (!norm.rms || norm.captured == null || !dot.series || dot.series.x.length !== EMBED_DIM ||
      !dot.terms || !dot.prefixes || dot.captured == null) return null;
  return { position:snap.position, h:h.slice(), norm, rms:norm.rms, dot, x:dot.series.x,
    terms:Float32Array.from(dot.terms), prefixes:dot.prefixes, logit:dot.captured,
    probability:ranking.dist.probs[id]*100, rank:ranking.rankById[id] };
}
export type OutputSide = NonNullable<ReturnType<typeof outputSide>>;
export function outputData(a: OutputSide|null,b: OutputSide|null,side: EmbedSide,delta: boolean) {
  const active = side === "B" ? b : a;
  const difference = side === "diff";
  function value(x?: number,y?: number) {
    return difference ? delta && x != null && y != null ? y-x : undefined : side === "B" ? y : x;
  }
  function vector(key:"x"|"h"|"terms") {
    return difference ? delta && a && b ? deltaVectors(b[key],a[key]) : null : active?.[key] ?? null;
  }
  const terms = vector("terms");
  const contributions = terms && Array.from(terms, (v,j)=>({j,v:difference ? b!.terms[j]-a!.terms[j] : v}));
  const sorted = contributions?.slice().sort((x,y)=>y.v-x.v);
  const totals = (sign:number)=>contributions?.reduce((s,t)=>sign*t.v>0?s+t.v:s,0);
  return { a,b,side,delta,value,h:vector("h"),x:vector("x"),terms,sorted, positive:totals(1),negative:totals(-1),
    z:value(a?.logit,b?.logit),p:value(a?.probability,b?.probability),r:value(a?.rms.invRms,b?.rms.invRms),
    ms:value(a?.rms.meanSquare,b?.rms.meanSquare),sum:value(a?.dot.reconstructed,b?.dot.reconstructed) };
}
export type OutputData = ReturnType<typeof outputData>;
export const fmt = (v?:number, digits=5) => v == null ? "N/A" : v !== 0 && Math.abs(v)<0.0001 ? v.toExponential(2) : String(+v.toFixed(digits));

export function formatSignedTotal(value?: number): string {
  return value != null && value > 0 ? `+ ${fmt(value, 4)}` : fmt(value, 4);
}
