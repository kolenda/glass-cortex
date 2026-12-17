import type { RunResult } from "../worker/inference.worker";
import { INSPECTION_SCHEMA_VERSION } from "./stages";

export { INSPECTION_SCHEMA_VERSION };

export const GC_WEIGHT_TOKEN_EMBED = 0;
export const GC_WEIGHT_WCLS = 1;
export const GC_WEIGHT_RMS_ATT = 2;
export const GC_WEIGHT_WQ = 3;
export const GC_WEIGHT_WK = 4;
export const GC_WEIGHT_WV = 5;
export const GC_WEIGHT_WO = 6;
export const GC_WEIGHT_RMS_FFN = 7;
export const GC_WEIGHT_W1 = 8;
export const GC_WEIGHT_W2 = 9;
export const GC_WEIGHT_W3 = 10;
export const GC_WEIGHT_RMS_FINAL = 11;
export const TENSOR_DETAIL_API_VERSION = 1;

export type InspectionSide = "A" | "B";

export type TensorDescriptor = {
  stage: number;
  layer: number;
  head: number;
  offsetFloats: number;
  rows: number;
  cols: number;
  rank: number;
};

export type SessionInfo = {
  sessionId: number;
  schemaVersion: number;
  ids: number[];
  tokenLabels: string[];
  nLayers: number;
  dim: number;
  nHeads: number;
  seqLen: number;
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

export type SensitivityState =
  | { status: "idle" }
  | { status: "loading"; fraction: number }
  | { status: "ready"; strength: Float32Array }
  | { status: "error"; message: string };

export type SideInspectionState = {
  session: SessionInfo | null;
  position: number;
  lastSnapshot: PositionSnapshot | null;
  /** Legacy shape for GlassScene when snapshot exists */
  runView: RunResult | null;
  sensitivity: SensitivityState;
};

export type CompareInspectionMeta = {
  runId: number;
  a: SideInspectionState;
  b: SideInspectionState;
};