import {
  getCachedKv,
  getCachedSourceSnapshot,
  getCachedTile,
  getCachedTrace,
  noteCaptureHit,
  noteForward,
  putCachedKv,
  putCachedSourceSnapshot,
  putCachedTile,
  putCachedTrace,
} from "../inspection/cache.ts";
import { softmaxTop5FromLogits } from "../inspection/distribution.ts";
import { probTrace } from "../inspection/operationTraceOps.ts";
import { traceOpId } from "../inspection/operationTrace.ts";
import type { OperationTrace } from "../inspection/operationTrace.ts";
import {
  INSPECTION_MODEL_KEY,
  kvCacheKey,
  kvRangeError,
  parseSourceRef,
  sourceCacheKey,
  traceCacheKey,
  weightCacheKey,
  type SourceRef,
} from "../inspection/sourceRef.ts";
import { snapshotFromCapture, snapshotFromGenCapture } from "../inspection/snapshotAdapter.ts";
import { kvHeadForQueryHead, logitsFromSnapshot } from "../inspection/tensorResolver.ts";
import type { PositionSnapshot, SessionInfo } from "../inspection/types.ts";
import { INSPECTION_SCHEMA_VERSION } from "../inspection/types.ts";
import type { GenRuntime } from "../generation/genRuntime.ts";
import type { RunResult } from "./types.ts";

export type CompareSidePack = {
  sessionId: number;
  position: number;
  ids: number[];
  tokenLabels: string[];
};

export type InspectionHost = {
  modelKey: string;
  maxSeqLen: () => number;
  decodeToken: (prev: number, id: number) => string;
  captureCompare: (
    sessionId: number,
    position: number,
  ) => PositionSnapshot | { error: string; fromCache?: boolean } | { snap: PositionSnapshot; fromCache: boolean };
  readWeightTile: (
    weightId: number,
    layer: number,
    r0: number,
    r1: number,
    c0: number,
    c1: number,
  ) => { data: ArrayLike<number>; error: string };
  readKvSlice: (
    sessionId: number,
    layer: number,
    kind: number,
    kvHead: number,
    t0: number,
    t1: number,
    queryPosition: number,
  ) => { data: ArrayLike<number>; error: string };
  compareRun: () => { runId: number; sideA: CompareSidePack; sideB: CompareSidePack } | null;
  heldSessions: () => { a: number | null; b: number | null };
  runtime: () => GenRuntime | null;
};

export type ResolvedInspection = {
  source: SourceRef;
  sessionId: number;
  position: number;
  snapshot: PositionSnapshot;
  session: SessionInfo;
  logits: Float32Array;
  top5: RunResult["top5"];
  cacheHit: boolean;
};

function labelsFromIds(ids: number[], decode: (prev: number, id: number) => string): string[] {
  const labels: string[] = [];
  let prev = 0;
  for (const id of ids) {
    labels.push(decode(prev, id));
    prev = id;
  }
  return labels;
}

function sessionInfo(
  host: InspectionHost,
  sessionId: number,
  ids: number[],
  tokenLabels: string[],
): SessionInfo {
  return {
    sessionId,
    schemaVersion: INSPECTION_SCHEMA_VERSION,
    ids,
    tokenLabels,
    nLayers: 5,
    dim: 64,
    nHeads: 8,
    seqLen: host.maxSeqLen(),
  };
}

function schemaError(ref: SourceRef): string | null {
  if (ref.model !== INSPECTION_MODEL_KEY) return `unknown model ${ref.model}`;
  if (ref.schemaVersion !== INSPECTION_SCHEMA_VERSION) {
    return `schema ${ref.schemaVersion} != ${INSPECTION_SCHEMA_VERSION}`;
  }
  return null;
}

export function resolveCompareSource(
  host: InspectionHost,
  ref: Extract<SourceRef, { kind: "compare" }>,
): { ok: true; sessionId: number; ids: number[]; labels: string[] } | { ok: false; error: string } {
  const schema = schemaError(ref);
  if (schema) return { ok: false, error: schema };
  const compare = host.compareRun();
  if (!compare || compare.runId !== ref.runId) return { ok: false, error: "compare run is not active" };
  const pack = ref.side === "B" ? compare.sideB : compare.sideA;
  const held = host.heldSessions();
  const heldId = ref.side === "B" ? held.b : held.a;
  if (pack.sessionId !== ref.sessionId || heldId !== ref.sessionId) {
    return { ok: false, error: "compare session does not match SourceRef" };
  }
  if (ref.p >= pack.ids.length) return { ok: false, error: "position beyond compare prefix" };
  return {
    ok: true,
    sessionId: pack.sessionId,
    ids: pack.ids.slice(0, ref.p + 1),
    labels: pack.tokenLabels.slice(0, ref.p + 1),
  };
}

export function resolveGenerateSource(
  host: InspectionHost,
  ref: Extract<SourceRef, { kind: "generate" }>,
):
  | { ok: true; sessionId: number; ids: number[]; labels: string[]; runtime: GenRuntime }
  | { ok: false; error: string } {
  const schema = schemaError(ref);
  if (schema) return { ok: false, error: schema };
  const runtime = host.runtime();
  if (!runtime) return { ok: false, error: "generation runtime missing" };
  const resolved = runtime.resolveInspectionTarget(ref.runId, ref.side, ref.branchId, ref.nodeId, ref.p);
  if (!resolved.ok) return resolved;
  return {
    ok: true,
    sessionId: resolved.sessionId,
    ids: resolved.tokenIds,
    labels: labelsFromIds(resolved.tokenIds, host.decodeToken),
    runtime,
  };
}

export function resolveSourceMeta(
  host: InspectionHost,
  raw: unknown,
):
  | { ok: true; source: SourceRef; sessionId: number; ids: number[]; labels: string[] }
  | { ok: false; error: string } {
  const parsed = parseSourceRef(raw);
  if (!parsed.ok) return parsed;
  if (parsed.ref.kind === "compare") {
    const resolved = resolveCompareSource(host, parsed.ref);
    if (!resolved.ok) return resolved;
    return { ok: true, source: parsed.ref, sessionId: resolved.sessionId, ids: resolved.ids, labels: resolved.labels };
  }
  const resolved = resolveGenerateSource(host, parsed.ref);
  if (!resolved.ok) return resolved;
  return { ok: true, source: parsed.ref, sessionId: resolved.sessionId, ids: resolved.ids, labels: resolved.labels };
}

function copySnapshot(snap: PositionSnapshot): PositionSnapshot {
  return {
    sessionId: snap.sessionId,
    position: snap.position,
    schemaVersion: snap.schemaVersion,
    floatCount: snap.floatCount,
    values: new Float32Array(snap.values),
    descriptors: snap.descriptors.map((d) => ({ ...d })),
    timingMs: snap.timingMs,
  };
}

export function loadResolvedSnapshot(
  host: InspectionHost,
  source: SourceRef,
  sessionId: number,
): { snap: PositionSnapshot; cacheHit: boolean } | { error: string } {
  const key = sourceCacheKey(source);
  const cached = getCachedSourceSnapshot(key);
  if (cached) {
    noteCaptureHit();
    return { snap: cached, cacheHit: true };
  }
  const t0 = performance.now();
  if (source.kind === "compare") {
    const loaded = host.captureCompare(sessionId, source.p);
    if ("error" in loaded) return loaded;
    const snap = "snap" in loaded ? loaded.snap : loaded;
    const fromCache = "snap" in loaded ? loaded.fromCache : false;
    if (fromCache) noteCaptureHit();
    else noteForward();
    putCachedSourceSnapshot(key, snap);
    return { snap, cacheHit: fromCache };
  }
  const runtime = host.runtime();
  if (!runtime) return { error: "generation runtime missing" };
  const captured = runtime.captureInspectionTarget(source.runId, source.side, source.branchId, source.nodeId, source.p);
  if (!captured.ok) return { error: captured.error };
  noteForward();
  const snap = snapshotFromGenCapture(sessionId, captured.capture, performance.now() - t0);
  if ("error" in snap) return snap;
  if (snap.position !== source.p) return { error: `capture position ${snap.position} != p ${source.p}` };
  putCachedSourceSnapshot(key, snap);
  return { snap, cacheHit: false };
}

export function resolveInspection(host: InspectionHost, raw: unknown): ResolvedInspection | { error: string } {
  const meta = resolveSourceMeta(host, raw);
  if (!meta.ok) return { error: meta.error };
  const loaded = loadResolvedSnapshot(host, meta.source, meta.sessionId);
  if ("error" in loaded) return loaded;
  const logits = logitsFromSnapshot(loaded.snap, 512);
  if (!logits) return { error: "logits missing from snapshot" };
  const lastId = meta.ids[meta.source.p];
  if (lastId == null) return { error: "missing token id at p" };
  const top5 = softmaxTop5FromLogits([...logits], (id) => host.decodeToken(lastId, id));
  return {
    source: meta.source,
    sessionId: meta.sessionId,
    position: meta.source.p,
    snapshot: copySnapshot(loaded.snap),
    session: sessionInfo(host, meta.sessionId, meta.ids, meta.labels),
    logits: new Float32Array(logits),
    top5,
    cacheHit: loaded.cacheHit,
  };
}

export function readWeightCached(
  host: InspectionHost,
  weightId: number,
  layer: number,
  r0: number,
  r1: number,
  c0: number,
  c1: number,
): Float32Array | { error: string } {
  const key = weightCacheKey(host.modelKey, weightId, layer, r0, r1, c0, c1);
  const hit = getCachedTile(key);
  if (hit) return hit;
  const raw = host.readWeightTile(weightId, layer, r0, r1, c0, c1);
  if (raw.error) return { error: raw.error };
  const data = new Float32Array(raw.data);
  putCachedTile(key, data);
  return data;
}

export function readKvForSource(
  host: InspectionHost,
  source: SourceRef,
  sessionId: number,
  layer: number,
  kind: "K" | "V",
  kvHead: number,
  t0: number,
  t1: number,
): Float32Array | { error: string } {
  const range = kvRangeError(t0, t1, source.p);
  if (range) return { error: range };
  const still = resolveSourceMeta(host, source);
  if (!still.ok) return { error: still.error };
  if (still.sessionId !== sessionId) return { error: "session changed after SourceRef resolve" };
  const key = kvCacheKey(source, sessionId, layer, kind, kvHead, t0, t1);
  const hit = getCachedKv(key);
  if (hit) return hit;
  const raw = host.readKvSlice(sessionId, layer, kind === "K" ? 0 : 1, kvHead, t0, t1, source.p);
  if (raw.error) return { error: raw.error };
  const data = new Float32Array(raw.data);
  putCachedKv(key, data);
  return data;
}

export function inspectTraceForSource(
  host: InspectionHost,
  source: SourceRef,
  layer: number,
  stage: number,
  outputIndex: number,
  operator: import("../inspection/inspectionTypes").DetailOperator = "stage",
): { trace: OperationTrace; cacheHit: boolean; session: SessionInfo; snapshot: PositionSnapshot } | { error: string } {
  const resolved = resolveInspection(host, source);
  if ("error" in resolved) return resolved;
  const key = traceCacheKey(source, layer, stage, outputIndex) + ":" + operator;
  const cached = getCachedTrace<OperationTrace>(key);
  if (cached) {
    return { trace: cached, cacheHit: true, session: resolved.session, snapshot: resolved.snapshot };
  }
  const live = resolveSourceMeta(host, source);
  if (!live.ok) return { error: live.error };
  const loaded = loadResolvedSnapshot(host, source, live.sessionId);
  if ("error" in loaded) return loaded;
  const services = {
    readWeight: (weightId: number, wLayer: number, r0: number, r1: number, c0: number, c1: number) =>
      readWeightCached(host, weightId, wLayer, r0, r1, c0, c1),
    readKv: (kvLayer: number, kind: "K" | "V", kvHead: number, t0: number, t1: number, _queryPosition: number) =>
      readKvForSource(host, source, live.sessionId, kvLayer, kind, kvHead, t0, t1),
  };
  const trace = operator === "probability" ? probTrace(loaded.snap, outputIndex) : traceOpId(
    loaded.snap,
    resolved.session,
    { modelKey: host.modelKey, sessionId: live.sessionId, side: source.side, p: source.p, queryPosition: source.p },
    layer,
    stage,
    outputIndex,
    services,
  );
  putCachedTrace(key, trace);
  return { trace, cacheHit: false, session: resolved.session, snapshot: resolved.snapshot };
}

export function mapKvHead(kvHead: number | undefined, queryHead: number | undefined): number | { error: string } {
  if (queryHead != null) {
    if (!Number.isInteger(queryHead) || queryHead < 0 || queryHead > 7) return { error: "queryHead out of range" };
    return kvHeadForQueryHead(queryHead);
  }
  if (kvHead == null || !Number.isInteger(kvHead)) return { error: "kvHead required" };
  return kvHead;
}

export { snapshotFromCapture };
