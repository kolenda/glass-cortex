import type { OperationTrace } from "./operationTrace.ts";
import type { SourceRef } from "./sourceRef.ts";
import type { PositionSnapshot, SessionInfo } from "./types.ts";

export type InspectionMode = "compare" | "generate";
export type InspectionSideName = "A" | "B";
export type SlotStatus = "ready" | "held" | "missing" | "absent" | "unavailable";

export type DetailOperator = "stage" | "finalRms" | "projection" | "logit" | "probability";

export type DetailAddress = {
  operator?: DetailOperator;
  head?: number;
  t?: number;
  termIndex?: number;
  layer: number;
  stage: number;
  outputIndex: number;
  lod: 0 | 1 | 2 | 3 | 4;
};

// Flatten only at the boundary of the specific side (or its parent).
export function detailIndex(detail: DetailAddress, source: SourceRef): number | null {
  if (detail.stage !== 7 && detail.stage !== 8) return detail.outputIndex;
  const { head, t } = detail;
  if (head == null || t == null || !Number.isInteger(head) || !Number.isInteger(t) || head < 0 || head >= 8 || t < 0 || t > source.p) return null;
  return head * (source.p + 1) + t;
}

export type TargetSide = {
  source: SourceRef | null;
  status: SlotStatus;
  reason: string | null;
  pinned: boolean;
  actualP: number | null;
  endStep: number | null;
};

export type Target = {
  sourceEpoch: number;
  cursorVersion: number;
  inspectVersion: number;
  mode: InspectionMode;
  sides: "A" | "AB";
  k: number | null;
  comparePositions: { A: number; B: number } | null;
  A: TargetSide;
  B: TargetSide;
  detailVersion: number;
  detail: DetailAddress | null;
};

export type SideFrame = {
  source: SourceRef | null;
  status: SlotStatus;
  reason: string | null;
  snapshot: PositionSnapshot | null;
  session: SessionInfo | null;
  prefixIds: number[] | null;
  prefixLabels: string[] | null;
  logits: Float32Array | null;
  top5: { id: number; prob: number; label: string }[] | null;
  blockOutputs: Float32Array | null;
};

export type DetailFrame = {
  status: SlotStatus;
  reason: string | null;
  address: DetailAddress | null;
  detailVersion: number;
  traceA: OperationTrace | null;
  traceB: OperationTrace | null;
};

export type FrameLag = {
  delayed: boolean;
  displayedK: number | null;
  requestedK: number | null;
  label: string | null;
};

export type InspectionFrame = {
  frameId: number;
  target: Target;
  A: SideFrame;
  B: SideFrame;
  deltaAvailable: boolean;
  detail: DetailFrame;
  lag: FrameLag;
  parentA?: SideFrame;
  parentB?: SideFrame;
};

// Renderer acknowledges the exact ready frame after draw (integration in R4).
export type Presentation = {
  requested: Target | null;
  ready: InspectionFrame | null;
  presented: InspectionFrame | null;
};

export function acknowledgeDraw(state: Presentation, frameId: number): Presentation {
  return state.ready?.frameId === frameId ? { ...state, presented: state.ready } : state;
}

export type InspectionStoreState = {
  requested: Target | null;
  displayed: InspectionFrame | null;
  pending: boolean;
  error: string | null;
  computeBlocked: boolean;
};

export type CoordinatorStats = {
  published: number;
  rejected: number;
  skipped: number;
  maxQueue: number;
  maxInflight: number;
  inconsistent: number;
  forwards: number;
  cacheHits: number;
  lastManualOk: boolean;
};

export const EMPTY_SIDE_TARGET: TargetSide = {
  source: null,
  status: "absent",
  reason: null,
  pinned: false,
  actualP: null,
  endStep: null,
};

export const EMPTY_SIDE_FRAME: SideFrame = {
  source: null,
  status: "absent",
  reason: null,
  snapshot: null,
  session: null,
  prefixIds: null,
  prefixLabels: null,
  logits: null,
  top5: null,
  blockOutputs: null,
};

export const IDLE_STORE_STATE: InspectionStoreState = {
  requested: null,
  displayed: null,
  pending: false,
  error: null,
  computeBlocked: true,
};
