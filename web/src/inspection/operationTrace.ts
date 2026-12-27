import type { EvalContext, KvSliceReader, TensorRef, WeightTileReader } from "./tensorResolver";
import type { PositionSnapshot, SessionInfo } from "./types";
import { validateSnapshot } from "./validateSnapshot";
import { dispatchTrace } from "./operationTraceOps";

export type TraceProvenance = "Captured" | "Parameter" | "Derived" | "Worker";

export type TraceStep = {
  operator: string;
  label: string;
  value?: number;
  provenance: TraceProvenance;
  ref?: TensorRef;
};

export type TraceOperand = {
  label: string;
  ref: TensorRef;
  value: number;
  provenance: TraceProvenance;
};

export type OperationTrace = {
  resultRef: TensorRef;
  resultValue: number;
  captured?: number;
  reconstructed?: number;
  operands: TraceOperand[];
  steps: TraceStep[];
  rms?: { meanSquare: number; epsilon: number; invRms: number; scale: number; input: number; square: number };
  terms?: number[];
  prefixes?: number[];
  /** Inputs already read for a linear row. Display only; the sum stays in `terms`. */
  series?: { x: Float32Array; w: Float32Array };
  precision?: { absErr: number; relErr: number };
  error?: string;
};

export type TraceServices = {
  readWeight: WeightTileReader;
  readKv?: KvSliceReader;
};

export function traceOutput(
  snap: PositionSnapshot,
  session: SessionInfo,
  ctx: EvalContext,
  ref: TensorRef,
  services: TraceServices,
): OperationTrace {
  const valid = validateSnapshot(snap);
  if (!valid.ok) {
    return { resultRef: ref, resultValue: NaN, operands: [], steps: [], error: valid.error };
  }
  return dispatchTrace(snap, session, ctx, ref, services);
}

export function traceOpId(
  snap: PositionSnapshot,
  session: SessionInfo,
  ctx: EvalContext,
  layer: number,
  stage: number,
  outputIndex: number,
  services: TraceServices,
): OperationTrace {
  return traceOutput(snap, session, ctx, { layer, stage, index: outputIndex }, services);
}

export { inputsForOutput, consumersOf, producersOf } from "./operationRelations.ts";
export { compareTraces } from "./traceCompare.ts";