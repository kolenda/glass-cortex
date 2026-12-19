import { INSPECTION_SCHEMA_VERSION } from "./stages.ts";

const GC_WEIGHT_TOKEN_EMBED = 0;
const GC_WEIGHT_WCLS = 1;
type InspectionSide = "A" | "B";

export const INSPECTION_MODEL_KEY = "stories260K";

export type CompareSourceRef = {
  kind: "compare";
  model: string;
  schemaVersion: number;
  runId: number;
  side: InspectionSide;
  sessionId: number;
  p: number;
};

export type GenerateSourceRef = {
  kind: "generate";
  model: string;
  schemaVersion: number;
  runId: number;
  side: InspectionSide;
  branchId: string;
  nodeId: string;
  p: number;
};

export type SourceRef = CompareSourceRef | GenerateSourceRef;

export type SourceRefIssue = { ok: true; ref: SourceRef } | { ok: false; error: string };

function isSide(value: unknown): value is InspectionSide {
  return value === "A" || value === "B";
}

function isFiniteInt(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value);
}

export function parseSourceRef(raw: unknown): SourceRefIssue {
  if (!raw || typeof raw !== "object") return { ok: false, error: "missing SourceRef" };
  const rec = raw as Record<string, unknown>;
  if (rec.kind !== "compare" && rec.kind !== "generate") {
    return { ok: false, error: "SourceRef.kind must be compare or generate" };
  }
  if (typeof rec.model !== "string" || rec.model.length < 1) {
    return { ok: false, error: "SourceRef.model required" };
  }
  if (!isFiniteInt(rec.schemaVersion)) return { ok: false, error: "SourceRef.schemaVersion required" };
  if (!isFiniteInt(rec.runId)) return { ok: false, error: "SourceRef.runId required" };
  if (!isSide(rec.side)) return { ok: false, error: "SourceRef.side must be A or B" };
  if (!isFiniteInt(rec.p) || rec.p < 0) return { ok: false, error: "SourceRef.p must be a non-negative integer" };
  if (rec.kind === "compare") {
    if (!isFiniteInt(rec.sessionId) || rec.sessionId < 1) {
      return { ok: false, error: "Compare SourceRef.sessionId required" };
    }
    if ("branchId" in rec || "nodeId" in rec) {
      return { ok: false, error: "Compare SourceRef must not carry generate branch fields" };
    }
    return {
      ok: true,
      ref: {
        kind: "compare",
        model: rec.model,
        schemaVersion: rec.schemaVersion,
        runId: rec.runId,
        side: rec.side,
        sessionId: rec.sessionId,
        p: rec.p,
      },
    };
  }
  if (typeof rec.branchId !== "string" || rec.branchId.length < 1) {
    return { ok: false, error: "Generate SourceRef.branchId required" };
  }
  if (typeof rec.nodeId !== "string" || rec.nodeId.length < 1) {
    return { ok: false, error: "Generate SourceRef.nodeId required" };
  }
  if ("sessionId" in rec) {
    return { ok: false, error: "Generate SourceRef must not carry a session number" };
  }
  return {
    ok: true,
    ref: {
      kind: "generate",
      model: rec.model,
      schemaVersion: rec.schemaVersion,
      runId: rec.runId,
      side: rec.side,
      branchId: rec.branchId,
      nodeId: rec.nodeId,
      p: rec.p,
    },
  };
}

export function sourceCacheKey(ref: SourceRef): string {
  if (ref.kind === "compare") {
    return `compare:${ref.model}:${ref.schemaVersion}:${ref.runId}:${ref.side}:${ref.sessionId}:${ref.p}`;
  }
  return `generate:${ref.model}:${ref.schemaVersion}:${ref.runId}:${ref.side}:${ref.branchId}:${ref.nodeId}:${ref.p}`;
}

export function sourceBelongsToRun(key: string, kind: SourceRef["kind"], runId: number): boolean {
  const parts = key.split(":");
  if (parts[0] !== kind) return false;
  return Number(parts[3]) === runId;
}

export function canonicalWeightId(weightId: number): number {
  return weightId === GC_WEIGHT_WCLS ? GC_WEIGHT_TOKEN_EMBED : weightId;
}

export function weightCacheKey(
  model: string,
  weightId: number,
  layer: number,
  r0: number,
  r1: number,
  c0: number,
  c1: number,
): string {
  return `${model}:w:${canonicalWeightId(weightId)}:${layer}:${r0},${r1},${c0},${c1}`;
}

export function kvCacheKey(
  ref: SourceRef,
  sessionId: number,
  layer: number,
  kind: "K" | "V",
  kvHead: number,
  t0: number,
  t1: number,
): string {
  return `${sourceCacheKey(ref)}:kv:${sessionId}:${layer}:${kind}:${kvHead}:${t0},${t1}`;
}

export function traceCacheKey(ref: SourceRef, layer: number, stage: number, outputIndex: number): string {
  return `${sourceCacheKey(ref)}:trace:${layer}:${stage}:${outputIndex}`;
}

export function defaultModelSchema(): { model: string; schemaVersion: number } {
  return { model: INSPECTION_MODEL_KEY, schemaVersion: INSPECTION_SCHEMA_VERSION };
}

export function kvRangeError(t0: number, t1: number, p: number): string | null {
  if (!Number.isInteger(t0) || !Number.isInteger(t1) || !Number.isInteger(p)) {
    return "KV range must be integers";
  }
  if (t0 < 0 || t1 <= t0) return "invalid token range";
  if (t1 > p + 1) return "token range beyond query position";
  return null;
}
