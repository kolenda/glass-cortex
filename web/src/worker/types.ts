import type { SourceRef } from "../inspection/sourceRef";
import type { InspectionCacheStats } from "../inspection/cache";
import type { PositionSnapshot, SessionInfo } from "../inspection/types";

export type PromptSide = "A" | "B";

export type { SourceRef };

export type CompareRequest = {
  type: "compare";
  requestId: number;
  runId: number;
  promptA: string;
  promptB: string;
  fibersAuto?: boolean;
};

export type ComputeFibersRequest = {
  type: "computeFibers";
  runId: number;
  positionA: number;
  positionB: number;
  sourceA?: SourceRef;
  sourceB?: SourceRef;
  sides?: "A" | "AB";
};

/** GC.3: FD for one inspection session + token position (cache key sessionId:p). */
export type ComputeSensitivityRequest = {
  type: "computeSensitivity";
  runId: number;
  side: "A" | "B";
  sessionId: number;
  position: number;
  source?: SourceRef;
};

export type CancelRequest = { type: "cancel"; runId: number };

export type GenSamplerConfig = {
  temperature: number;
  topK: number;
  topP: number;
  vocabSize: number;
};

export type GenExpectedTips = { A?: string; B?: string };

export type GenStartRequest = {
  type: "genStart";
  runId: number;
  requestId: number;
  lastRevision?: number;
  side: PromptSide;
  prompt: string;
  seedHex: string;
  sampler: GenSamplerConfig;
  expectedTipId: null;
  /** Timeline client. Older callers omit both fields and keep the previous cache. */
  maxNewTokens?: number;
  orderedRequests?: boolean;
};

export type GenPlayRequest = {
  type: "genPlay";
  runId: number;
  requestId: number;
  lastRevision?: number;
  expectedTips: GenExpectedTips;
};

export type GenPauseRequest = {
  type: "genPause";
  runId: number;
  requestId: number;
  lastRevision?: number;
  expectedTips: GenExpectedTips;
};

export type GenStepRequest = {
  type: "genStep";
  runId: number;
  requestId: number;
  lastRevision?: number;
  expectedTips: GenExpectedTips;
};

export type GenSeekRequest = {
  type: "genSeek";
  runId: number;
  requestId: number;
  lastRevision?: number;
  side: PromptSide;
  branchId: string;
  nodeId: string;
};

export type GenCancelRequest = {
  type: "genCancel";
  runId: number;
  requestId: number;
  lastRevision?: number;
};

/** Read-only resync. Does not append and does not sample. */
export type GenSyncRequest = {
  type: "genSync";
  runId: number;
  requestId: number;
};

export type GenBranchResync = {
  side: PromptSide;
  branchId: string;
  tipId: string;
  rngAfterHex: string;
  tokenCount: number;
  tokenIds: number[];
  nodeIds: string[];
  labels: string[];
  promptLength: number;
  termination: {
    reason: "eos" | "limit" | "cancel";
    separatorTokenId: number;
    rngAfterHex: string;
    atNodeId: string;
  } | null;
};

export type GenAckMessage = {
  type: "genAck";
  runId: number;
  requestId: number;
  command: string;
  mode: "idle" | "playing" | "paused";
  revision: number;
  paused?: boolean;
  branch?: GenBranchResync;
  branches?: GenBranchResync[];
};

export type GenDeltaMessage = {
  type: "genDelta";
  runId: number;
  requestId: number;
  side: PromptSide;
  revision: number;
  kind: "token" | "eos" | "limit";
  nodeId?: string;
  tokenId?: number;
  position?: number;
  rngAfterHex?: string;
  separatorTokenId?: number;
  branchId?: string;
  label?: string;
  limitCause?: "user" | "context";
};

export type GenPreviewMessage = {
  type: "genPreview";
  runId: number;
  requestId: number;
  side: PromptSide;
  branchId: string;
  nodeId: string;
  ok: boolean;
  superseded?: boolean;
  error?: string;
  capture?: import("../generation/engineTypes").GenCapture;
};

export type GenErrorMessage = {
  type: "genError";
  runId: number;
  requestId: number;
  code: string;
  message: string;
  revision?: number;
  revisionGap?: GenBranchResync[];
};

export type RunResult = {
  ids: number[];
  tokenLabels: string[];
  logits: Float32Array;
  attention: Float32Array[];
  top5: { id: number; prob: number; label: string }[];
  blockOutputs: Float32Array;
  layerAttention: Float32Array[][];
  sensitivity: Float32Array;
  nLayers: number;
  dim: number;
};

export type CompareResponse = {
  type: "compare";
  requestId: number;
  runId: number;
  ok: boolean;
  error?: string;
  a?: RunResult;
  b?: RunResult;
  maxSeqLen?: number;
  /** GC.3: inspection session handles */
  sessionIdA?: number;
  sessionIdB?: number;
  positionA?: number;
  positionB?: number;
  sensitivityReady?: boolean;
  inspectionMeta?: { schemaVersion: number; descCount: number; floatCount: number };
  snapshotA?: import("../inspection/types").PositionSnapshot;
  snapshotB?: import("../inspection/types").PositionSnapshot;
  timingCompareMs?: number;
  timingFibersMs?: number;
};

export type SensitivityProgressMessage = {
  type: "sensitivityProgress";
  runId: number;
  side: "A" | "B";
  fraction: number;
  message: string;
};

export type SensitivityDoneMessage = {
  type: "sensitivityDone";
  runId: number;
  ok: boolean;
  error?: string;
  sensitivityA?: Float32Array;
  sensitivityB?: Float32Array;
  timingMs?: number;
  sourceKeyA?: string;
  sourceKeyB?: string;
  pA?: number;
  pB?: number;
};

export type ProgressMessage = {
  type: "progress";
  runId: number;
  message: string;
  fraction?: number;
};

export type CaptureRequest = {
  type: "capturePosition";
  requestId: number;
  runId: number;
  sessionId: number;
  position: number;
  source?: SourceRef;
};

export type ResolveInspectionRequest = {
  type: "resolveInspection";
  requestId: number;
  runId: number;
  source: SourceRef;
};

export type InspectionStatsRequest = {
  type: "inspectionStats";
  requestId: number;
};

export type ResetInspectionCountersRequest = {
  type: "resetInspectionCounters";
  requestId: number;
};

export type InspectTensorRequest = {
  type: "inspectTensor";
  requestId: number;
  runId: number;
  revision: number;
  sessionId: number;
  position: number;
  source?: SourceRef;
  weightId?: number;
  layer?: number;
  r0?: number;
  r1?: number;
  c0?: number;
  c1?: number;
  kvKind?: "K" | "V";
  kvHead?: number;
  queryHead?: number;
  t0?: number;
  t1?: number;
  queryPosition: number;
};

export type InspectOperationRequest = {
  head?: number;
  t?: number;
  operator?: import("../inspection/inspectionTypes").DetailOperator;
  type: "inspectOperation";
  requestId: number;
  runId: number;
  revision: number;
  sessionId: number;
  position: number;
  source?: SourceRef;
  layer: number;
  stage: number;
  outputIndex: number;
  side: "A" | "B";
};

export type RunOperationsVerifyRequest = {
  type: "runOperationsVerify";
  requestId: number;
  runId: number;
};

export type AnalyzeDifferencesRequest = {
  type: "analyzeDifferences";
  requestId: number;
  runId: number;
  sessionA: number;
  sessionB: number;
  positionA: number;
  positionB: number;
  sourceA?: SourceRef;
  sourceB?: SourceRef;
  layer?: number;
  stage?: number;
  consumerOf?: { layer: number; stage: number };
  metrics: ("signFlip" | "contribution" | "activation" | "attention" | "score" | "logit" | "probability")[];
  filters?: { minAbs?: number; row?: number; col?: number; signOnly?: boolean; relative?: boolean };
  limit?: number;
  cursor?: number;
};

export type CancelAnalysisRequest = {
  type: "cancelAnalysis";
  requestId: number;
};

export type WorkerIn =
  | { type: "vocabulary"; requestId: number; model: string; assetVersion: string }
  | CompareRequest
  | CancelRequest
  | CaptureRequest
  | InspectTensorRequest
  | InspectOperationRequest
  | RunOperationsVerifyRequest
  | AnalyzeDifferencesRequest
  | CancelAnalysisRequest
  | ComputeFibersRequest
  | ComputeSensitivityRequest
  | ResolveInspectionRequest
  | InspectionStatsRequest
  | ResetInspectionCountersRequest
  | GenStartRequest
  | GenPlayRequest
  | GenPauseRequest
  | GenStepRequest
  | GenSeekRequest
  | GenCancelRequest
  | GenSyncRequest
  | { type: "init"; requestId: number; assetBase?: string };

export type InspectTensorResponse = {
  type: "inspectTensor";
  requestId: number;
  runId: number;
  revision: number;
  ok: boolean;
  error?: string;
  rows?: number;
  cols?: number;
  data?: Float32Array;
};

export type InspectOperationResponse = {
  operator?: import("../inspection/inspectionTypes").DetailOperator;
  source?: SourceRef;
  type: "inspectOperation";
  requestId: number;
  runId: number;
  revision: number;
  ok: boolean;
  error?: string;
  trace?: import("../inspection/operationTrace").OperationTrace;
};

export type RunOperationsVerifyResponse = {
  type: "runOperationsVerify";
  requestId: number;
  runId: number;
  ok: boolean;
  error?: string;
  report?: import("../inspection/verifyOperationsSuite").VerifyReport;
};

export type AnalyzeDifferencesResponse = {
  type: "analyzeDifferences";
  requestId: number;
  runId: number;
  ok: boolean;
  error?: string;
  report?: import("../inspection/differences").DiffReport;
};

export type WorkerOut =
  | { type: "vocabulary"; requestId: number; model: string; assetVersion: string; ok: boolean; data?: ArrayBuffer; error?: string }
  | {
      type: "ready";
      maxSeqLen: number;
      vocabSize?: number;
      capabilities?: { tensorDetail: boolean; inspectOps: boolean; schemaVersion: number };
    }
  | CompareResponse
  | InspectTensorResponse
  | InspectOperationResponse
  | RunOperationsVerifyResponse
  | AnalyzeDifferencesResponse
  | ProgressMessage
  | {
      type: "capturePosition";
      requestId: number;
      runId: number;
      ok: boolean;
      error?: string;
      snapshot?: import("../inspection/types").PositionSnapshot;
    }
  | {
      type: "resolveInspection";
      requestId: number;
      runId: number;
      ok: boolean;
      error?: string;
      source?: SourceRef;
      snapshot?: PositionSnapshot;
      session?: SessionInfo;
      logits?: Float32Array;
      top5?: RunResult["top5"];
      cacheHit?: boolean;
      forwards?: number;
    }
  | {
      type: "inspectionStats";
      requestId: number;
      ok: boolean;
      stats?: InspectionCacheStats;
      heapBytes?: number;
    }
  | {
      type: "resetInspectionCounters";
      requestId: number;
      ok: boolean;
    }
  | SensitivityProgressMessage
  | SensitivityDoneMessage
  | GenAckMessage
  | GenDeltaMessage
  | GenPreviewMessage
  | GenErrorMessage
  | { type: "error"; message: string };