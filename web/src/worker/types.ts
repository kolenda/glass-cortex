export type PromptSide = "A" | "B";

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
};

/** GC.3: FD for one inspection session + token position (cache key sessionId:p). */
export type ComputeSensitivityRequest = {
  type: "computeSensitivity";
  runId: number;
  side: "A" | "B";
  sessionId: number;
  position: number;
};

export type CancelRequest = { type: "cancel"; runId: number };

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
};

export type InspectTensorRequest = {
  type: "inspectTensor";
  requestId: number;
  runId: number;
  revision: number;
  sessionId: number;
  position: number;
  weightId?: number;
  layer?: number;
  r0?: number;
  r1?: number;
  c0?: number;
  c1?: number;
  kvKind?: "K" | "V";
  kvHead?: number;
  t0?: number;
  t1?: number;
  queryPosition: number;
};

export type InspectOperationRequest = {
  type: "inspectOperation";
  requestId: number;
  runId: number;
  revision: number;
  sessionId: number;
  position: number;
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

export type WorkerIn =
  | CompareRequest
  | CancelRequest
  | CaptureRequest
  | InspectTensorRequest
  | InspectOperationRequest
  | RunOperationsVerifyRequest
  | ComputeFibersRequest
  | ComputeSensitivityRequest
  | { type: "init"; requestId: number };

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

export type WorkerOut =
  | {
      type: "ready";
      maxSeqLen: number;
      capabilities?: { tensorDetail: boolean; inspectOps: boolean; schemaVersion: number };
    }
  | CompareResponse
  | InspectTensorResponse
  | InspectOperationResponse
  | RunOperationsVerifyResponse
  | ProgressMessage
  | {
      type: "capturePosition";
      requestId: number;
      runId: number;
      ok: boolean;
      error?: string;
      snapshot?: import("../inspection/types").PositionSnapshot;
    }
  | SensitivityProgressMessage
  | SensitivityDoneMessage
  | { type: "error"; message: string };