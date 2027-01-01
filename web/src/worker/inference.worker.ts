import { parseVocabulary } from "../io/vocabulary";
/// <reference lib="webworker" />
import { GC_STAGE_ATTENTION_PROBS, GC_STAGE_LOGITS } from "../inspection/stages";
import { runResultFromSnapshot } from "../inspection/selectors";
import type { PositionSnapshot, SessionInfo, TensorDescriptor } from "../inspection/types";
import {
  dropCompareCaches,
  dropSessionCaches,
  dropSourceRunCaches,
  getCachedKv,
  getCachedPosition,
  getCachedSensitivity,
  getCachedSourceSensitivity,
  getCachedTrace,
  inspectionCacheStats,
  putCachedKv,
  putCachedPosition,
  putCachedSensitivity,
  putCachedSourceSensitivity,
  putCachedTrace,
  resetInspectionCounters,
} from "../inspection/cache";
import {
  inspectTraceForSource,
  mapKvHead,
  readKvForSource,
  readWeightCached,
  resolveInspection,
  resolveSourceMeta,
  type InspectionHost,
} from "./inspectionService.ts";
import { parseSourceRef, kvRangeError, sourceCacheKey, type SourceRef } from "../inspection/sourceRef.ts";
import { snapshotFromCapture } from "../inspection/snapshotAdapter.ts";
import { INSPECTION_MODEL_KEY } from "../inspection/sourceRef.ts";
import { softmaxTop5FromLogits } from "../inspection/distribution";
import { setFp32Bridge } from "../inspection/fp32";
import { traceOpId } from "../inspection/operationTrace";
import type { OperationTrace } from "../inspection/operationTrace";
import { runVerifyOperationsSuite } from "../inspection/verifyOperationsSuite";
import { analyzeDifferences, linearPairCount } from "../inspection/differences";
import type { KvSliceReader, WeightTileReader } from "../inspection/tensorResolver";
import { SENS_FLOATS } from "../sensitivity";
import type { CompareRequest, WorkerIn, WorkerOut, RunResult } from "./types";
import { createGenerationBridge, isGenCommand, type GenerationBridge, type GenBridgeMod } from "./generationBridge.ts";

type TensorDescEmbind = {
  stage: number;
  layer: number;
  head: number;
  offsetFloats: number;
  rows: number;
  cols: number;
  rank: number;
};

interface GlassModule extends GenBridgeMod {
  _malloc: (n: number) => number;
  _free: (p: number) => void;
  initEngine: (mPtr: number, mLen: number, tPtr: number, tLen: number) => string;
  runPrompt: (text: string) => {
    ids: number[];
    logits: number[];
    attention: number[][];
    error: string;
  };
  analyzePrompt: (text: string) => {
    ids: number[];
    logits: number[];
    attention: number[][];
    blockOutputs: number[];
    layerAttention: number[][][];
    sensitivity: number[];
    nLayers: number;
    dim: number;
    error: string;
  };
  maxSeqLen: () => number;
  decodeToken: (prev: number, id: number) => string;
  openSession: (text: string) => {
    sessionId: number;
    ids: number[];
    schemaVersion: number;
    nTokens: number;
    error: string;
  };
  capturePosition: (sessionId: number, position: number) => {
    position: number;
    schemaVersion: number;
    floatCount: number;
    values: number[];
    descriptors: TensorDescEmbind[] | EmbindVec<TensorDescEmbind>;
    error: string;
  };
  startSensitivity: (ids: EmbindVectorInt) => { sensitivity: number[]; error: string };
  startSensitivityBlocks: (ids: EmbindVectorInt, blocks: EmbindVectorFloat) => {
    sensitivity: number[];
    error: string;
  };
  stepSensitivity: (steps: number) => { done: number; error: string };
  freeSensitivity: () => void;
  peekSensitivity: () => number[];
  getTensorCatalog: () => {
    tensorDetailApiVersion: number;
    dim: number;
    vocabSize?: number;
    sharedClassifier: number;
    weights: { weightId: number; name: string; rows: number; cols: number }[];
    error: string;
  };
  readWeightTile: (
    weightId: number,
    layer: number,
    r0: number,
    r1: number,
    c0: number,
    c1: number,
  ) => { data: number[]; rows: number; cols: number; error: string };
  readKvSlice: (
    sessionId: number,
    layer: number,
    kind: number,
    kvHead: number,
    t0: number,
    t1: number,
    queryPosition: number,
  ) => { data: number[]; rows: number; cols: number; error: string };
  fp32Op: (op: string, a: number, b: number) => number;
  shutdownEngine: () => void;
}

let mod: GlassModule | null = null;
let heldSessionA: number | null = null;
let heldSessionB: number | null = null;

function normalizeIds(ids: number[] | string | ArrayLike<number>): number[] {
  if (typeof ids === "string") {
    return ids
      .split(",")
      .map((x) => parseInt(x.trim(), 10))
      .filter((x) => Number.isFinite(x));
  }
  return Array.from(ids, (x) => Number(x));
}


let cancelRunId: number | null = null;
let analysisGen = 0;
let fibersCancelRunId: number | null = null;
let fibersCancelRequested = false;
let fibersRunning = false;
let heavySerial = 0;
const FD_METHOD_KEY = "fd:h=0.002:central-v1";

function invalidateHeavyAnalyses() {
  heavySerial += 1;
  analysisGen += 1;
  fibersCancelRequested = true;
}

function heavyRequestStale(msg: WorkerIn): boolean {
  const serial = (msg as WorkerIn & { __heavySerial?: number }).__heavySerial;
  return serial != null && serial !== heavySerial;
}
let lastCompare:
  | {
      runId: number;
      sideA: InspectionSideResult;
      sideB: InspectionSideResult;
    }
  | null = null;

const WASM_CACHE_BUST = "gc4.1-gen-v1";

let generationBridge: GenerationBridge | null = null;
let workerInbox: Promise<void> = Promise.resolve();

function ensureGenerationBridge(): GenerationBridge {
  if (!generationBridge) {
    generationBridge = createGenerationBridge({
      mod: mod!,
      post: (out) => self.postMessage(out),
      yieldToEventLoop: yieldToWorker,
      isSensitivityActive: () => fibersRunning,
      normalizeIds,
    });
  }
  return generationBridge;
}

let assetBase = new URL("/", self.location.origin).href;

async function loadModule(): Promise<GlassModule> {
  const scriptUrl = new URL(`wasm/glass-cortex.js?v=${WASM_CACHE_BUST}`, assetBase).href;
  const wasmUrl = new URL(`wasm/glass-cortex.wasm?v=${WASM_CACHE_BUST}`, assetBase).href;
  const imported = await import(/* @vite-ignore */ scriptUrl);
  const create = (imported.default ?? imported.createGlassCortexModule) as (opts?: {
    locateFile?: (p: string) => string;
  }) => Promise<GlassModule>;
  return create({ locateFile: (p) => (p.endsWith(".wasm") ? wasmUrl : p) });
}

type EmbindVec<T> = { size: () => number; get: (i: number) => T; delete?: () => void };

/** Release a WASM embind vector once. Never call on handles already consumed by `takeEmbindArray`. */
function releaseEmbind(value: unknown): void {
  if (value && typeof (value as EmbindVec<unknown>).delete === "function") {
    (value as EmbindVec<unknown>).delete!();
  }
}

/** Copy to JS and transfer ownership (single `delete` on the embind handle).
 *  The handle is consumed even if copying throws; mark it taken before calling. */
function takeEmbindArray<T>(value: T[] | EmbindVec<T> | null | undefined): T[] {
  return embindToArray(value, { release: true });
}

function releaseEmbindUnlessTaken(taken: boolean, value: unknown): void {
  if (!taken) releaseEmbind(value);
}

type EmbindVectorInt = EmbindVec<number> & { push_back: (n: number) => void };
type EmbindVectorFloat = EmbindVec<number> & { push_back: (n: number) => void };

function toVectorInt(ids: number[]): EmbindVectorInt {
  const Vec = (mod as unknown as { VectorInt: new () => EmbindVectorInt }).VectorInt;
  const v = new Vec();
  for (const id of ids) v.push_back(id | 0);
  return v;
}

function toVectorFloat(data: ArrayLike<number>): EmbindVectorFloat {
  const Vec = (mod as unknown as { VectorFloat: new () => EmbindVectorFloat }).VectorFloat;
  const v = new Vec();
  for (let i = 0; i < data.length; i++) v.push_back(Number(data[i]));
  return v;
}

function embindToArray<T>(value: T[] | EmbindVec<T> | null | undefined, opts?: { release?: boolean }): T[] {
  if (value == null) return [];
  if (Array.isArray(value)) return value;
  if (value && typeof (value as EmbindVec<T>).size === "function") {
    const vec = value as EmbindVec<T>;
    try {
      const out: T[] = [];
      for (let i = 0; i < vec.size(); i++) out.push(vec.get(i));
      return out;
    } finally {
      if (opts?.release) releaseEmbind(vec);
    }
  }
  return [];
}

function writeBuffer(heap: Uint8Array, malloc: (n: number) => number, data: ArrayBuffer) {
  const ptr = malloc(data.byteLength);
  heap.set(new Uint8Array(data), ptr);
  return { ptr, len: data.byteLength };
}

function softmaxTop5(logits: number[], decode: (id: number) => string): RunResult["top5"] {
  return softmaxTop5FromLogits(logits, decode);
}

function runGolden(text: string): RunResult | { error: string } {
  if (!mod) return { error: "module not ready" };
  const raw = mod.runPrompt(text);
  if (raw.error) return { error: raw.error };
  const ids = takeEmbindArray(raw.ids);
  const labels: string[] = [];
  let prev = 0;
  for (const id of ids) {
    labels.push(mod.decodeToken(prev, id));
    prev = id;
  }
  const logits = new Float32Array(takeEmbindArray(raw.logits));
  const attention = takeEmbindArray(raw.attention).map((row) =>
    new Float32Array(takeEmbindArray(row as number[] | EmbindVec<number>)),
  );
  const lastId = ids[ids.length - 1] ?? 0;
  const emptySens = new Float32Array(SENS_FLOATS);
  return {
    ids,
    tokenLabels: labels,
    logits,
    attention,
    top5: softmaxTop5([...logits], (id) => mod!.decodeToken(lastId, id)),
    blockOutputs: new Float32Array(0),
    layerAttention: [],
    sensitivity: emptySens,
    nLayers: 5,
    dim: 64,
  };
}

function tokenLabelsFromIds(ids: number[]): string[] {
  const labels: string[] = [];
  let prev = 0;
  for (const id of ids) {
    labels.push(mod!.decodeToken(prev, id));
    prev = id;
  }
  return labels;
}

function descFromEmbind(raw: TensorDescEmbind[] | EmbindVec<TensorDescEmbind>): TensorDescriptor[] {
  const list = takeEmbindArray(raw as TensorDescEmbind[] | EmbindVec<TensorDescEmbind>);
  return list.map((d) => ({
    stage: d.stage,
    layer: d.layer,
    head: d.head,
    offsetFloats: d.offsetFloats,
    rows: d.rows,
    cols: d.cols,
    rank: d.rank,
  }));
}

function logitsFromSnapshot(snap: PositionSnapshot, vocab: number): Float32Array {
  const d = snap.descriptors.find((x) => x.stage === GC_STAGE_LOGITS);
  if (d) return snap.values.slice(d.offsetFloats, d.offsetFloats + vocab);
  const off = snap.floatCount - vocab;
  if (off >= 0 && snap.values.length >= off + vocab) {
    return snap.values.slice(off, off + vocab);
  }
  return new Float32Array(vocab);
}

function attentionL4FromSnapshot(
  snap: PositionSnapshot,
  nLayers: number,
  nHeads: number,
  w: number,
): Float32Array[] {
  const l = nLayers - 1;
  const desc = snap.descriptors.find(
    (x) => x.stage === GC_STAGE_ATTENTION_PROBS && x.layer === l && x.head === -1,
  );
  const out: Float32Array[] = [];
  for (let h = 0; h < nHeads; h++) {
    const row = new Float32Array(w);
    if (desc) {
      const off = desc.offsetFloats + h * w;
      row.set(snap.values.subarray(off, off + w));
    }
    out.push(row);
  }
  return out;
}

type InspectionSideResult = {
  run: RunResult;
  sessionId: number;
  position: number;
  snapshot: PositionSnapshot;
  inspectionMeta: { schemaVersion: number; descCount: number; floatCount: number };
};

function loadCapture(sessionId: number, position: number): PositionSnapshot | { error: string } {
  const packed = loadCapturePacked(sessionId, position);
  if ("error" in packed) return packed;
  return packed.snap;
}

function loadCapturePacked(
  sessionId: number,
  position: number,
): { snap: PositionSnapshot; fromCache: boolean } | { error: string } {
  if (!mod) return { error: "module not ready" };
  const hit = getCachedPosition(sessionId, position);
  if (hit) return { snap: hit, fromCache: true };
  const capRaw = mod.capturePosition(sessionId, position);
  if (capRaw.error) return { error: capRaw.error };
  let valuesTaken = false;
  let descTaken = false;
  try {
    valuesTaken = true;
    const values = new Float32Array(takeEmbindArray(capRaw.values));
    descTaken = true;
    const descriptors = descFromEmbind(capRaw.descriptors);
    const snap = snapshotFromCapture(
      sessionId,
      {
        position: capRaw.position,
        schemaVersion: capRaw.schemaVersion,
        floatCount: capRaw.floatCount,
        values,
        descriptors,
      },
      0,
    );
    if ("error" in snap) return snap;
    putCachedPosition(snap);
    return { snap, fromCache: false };
  } finally {
    releaseEmbindUnlessTaken(valuesTaken, capRaw.values);
    releaseEmbindUnlessTaken(descTaken, capRaw.descriptors);
  }
}

function inspectionHost(): InspectionHost {
  return {
    modelKey: INSPECTION_MODEL_KEY,
    maxSeqLen: () => mod!.maxSeqLen(),
    decodeToken: (prev, id) => mod!.decodeToken(prev, id),
    captureCompare: (sessionId, position) => loadCapturePacked(sessionId, position),
    readWeightTile: (weightId, layer, r0, r1, c0, c1) => {
      const raw = mod!.readWeightTile(weightId, layer, r0, r1, c0, c1);
      let taken = false;
      try {
        taken = true;
        const data = takeEmbindArray(raw.data);
        return { data, error: raw.error };
      } finally {
        releaseEmbindUnlessTaken(taken, raw.data);
      }
    },
    readKvSlice: (sessionId, layer, kind, kvHead, t0, t1, queryPosition) => {
      const raw = mod!.readKvSlice(sessionId, layer, kind, kvHead, t0, t1, queryPosition);
      let taken = false;
      try {
        taken = true;
        const data = takeEmbindArray(raw.data);
        return { data, error: raw.error };
      } finally {
        releaseEmbindUnlessTaken(taken, raw.data);
      }
    },
    compareRun: () =>
      lastCompare
        ? {
            runId: lastCompare.runId,
            sideA: {
              sessionId: lastCompare.sideA.sessionId,
              position: lastCompare.sideA.position,
              ids: lastCompare.sideA.run.ids ?? [],
              tokenLabels: lastCompare.sideA.run.tokenLabels ?? [],
            },
            sideB: {
              sessionId: lastCompare.sideB.sessionId,
              position: lastCompare.sideB.position,
              ids: lastCompare.sideB.run.ids ?? [],
              tokenLabels: lastCompare.sideB.run.tokenLabels ?? [],
            },
          }
        : null,
    heldSessions: () => ({ a: heldSessionA, b: heldSessionB }),
    runtime: () => generationBridge?.runtime ?? null,
  };
}

function weightReader(modelKey: string): WeightTileReader {
  void modelKey;
  return (weightId, layer, r0, r1, c0, c1) => readWeightCached(inspectionHost(), weightId, layer, r0, r1, c0, c1);
}

function kvReader(modelKey: string, sessionId: number, source?: import("../inspection/sourceRef").SourceRef): KvSliceReader {
  void modelKey;
  return (layer, kind, kvHead, t0, t1, queryPosition) => {
    const range = kvRangeError(t0, t1, queryPosition);
    if (range) return { error: range };
    if (source) return readKvForSource(inspectionHost(), source, sessionId, layer, kind, kvHead, t0, t1);
    const key = `session:${sessionId}:kv:${layer}:${kind}:${kvHead}:${t0},${t1}@${queryPosition}`;
    const hit = getCachedKv(key);
    if (hit) return hit;
    if (!mod) return { error: "module not ready" };
    const raw = mod.readKvSlice(sessionId, layer, kind === "K" ? 0 : 1, kvHead, t0, t1, queryPosition);
    if (raw.error) return { error: raw.error };
    let taken = false;
    try {
      taken = true;
      const data = new Float32Array(takeEmbindArray(raw.data));
      putCachedKv(key, data);
      return data;
    } finally {
      releaseEmbindUnlessTaken(taken, raw.data);
    }
  };
}

function runInspectionSide(text: string, runId: number): InspectionSideResult | { error: string } {
  if (!mod) return { error: "module not ready" };
  if (cancelRunId === runId) return { error: "cancelled" };
  const t0 = performance.now();
  const sessRaw = mod.openSession(text);
  if (sessRaw.error) return { error: `openSession: ${sessRaw.error}` };
  const ids = normalizeIds(takeEmbindArray(sessRaw.ids));
  if (ids.length < 1) return { error: "openSession: empty token sequence" };
  const position = ids.length - 1;
  if (cancelRunId === runId) return { error: "cancelled" };
  let capRaw;
  try {
    capRaw = mod.capturePosition(sessRaw.sessionId, position);
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    return {
      error: `capturePosition(${position}): ${msg}. Try hard refresh (Ctrl+Shift+R) — stale WASM cache often causes this.`,
    };
  }
  if (capRaw.error) return { error: `capturePosition: ${capRaw.error}` };
  if (cancelRunId === runId) {
    releaseEmbind(capRaw.values);
    releaseEmbind(capRaw.descriptors);
    return { error: "cancelled" };
  }
  let snapOrErr;
  let valuesTaken = false;
  let descTaken = false;
  try {
    valuesTaken = true;
    const values = new Float32Array(takeEmbindArray(capRaw.values));
    descTaken = true;
    const descriptors = descFromEmbind(capRaw.descriptors);
    snapOrErr = snapshotFromCapture(
      sessRaw.sessionId,
      {
        position: capRaw.position,
        schemaVersion: capRaw.schemaVersion,
        floatCount: capRaw.floatCount,
        values,
        descriptors,
      },
      performance.now() - t0,
    );
  } finally {
    releaseEmbindUnlessTaken(valuesTaken, capRaw.values);
    releaseEmbindUnlessTaken(descTaken, capRaw.descriptors);
  }
  if ("error" in snapOrErr) return { error: `capture: ${snapOrErr.error}` };
  const snap = snapOrErr;
  const nLayers = 5;
  const dim = 64;
  const nHeads = 8;
  const session: SessionInfo = {
    sessionId: sessRaw.sessionId,
    schemaVersion: sessRaw.schemaVersion,
    ids,
    tokenLabels: tokenLabelsFromIds(ids),
    nLayers,
    dim,
    nHeads,
    seqLen: mod.maxSeqLen(),
  };
  const vocab =
    snap.descriptors.find((d) => d.stage === GC_STAGE_LOGITS)?.rows ??
    logitsFromSnapshot(snap, 512).length;
  const logits = logitsFromSnapshot(snap, vocab);
  const attention = attentionL4FromSnapshot(snap, nLayers, nHeads, position + 1);
  const lastId = ids[position] ?? 0;
  const run = runResultFromSnapshot(session, snap, logits, attention, softmaxTop5([...logits], (id) =>
    mod!.decodeToken(lastId, id),
  ));
  const inspectionMeta = {
    schemaVersion: snap.schemaVersion,
    descCount: snap.descriptors.length,
    floatCount: snap.floatCount,
  };
  putCachedPosition(snap);
  return { run, sessionId: sessRaw.sessionId, position, snapshot: snap, inspectionMeta };
}

const SENS_PAIRS_TOTAL = (5 - 1) * 64;
const SENS_STEP_CHUNK = 4;

function yieldToWorker(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function blockOutputsFromSnap(snap: PositionSnapshot, nLayers: number, dim: number): Float32Array {
  const out = new Float32Array(nLayers * dim);
  for (let l = 0; l < nLayers; l++) {
    const d = snap.descriptors.find((x) => x.stage === 17 && x.layer === l);
    if (d) out.set(snap.values.subarray(d.offsetFloats, d.offsetFloats + dim), l * dim);
  }
  return out;
}

function fdCacheKey(source: SourceRef | undefined, sessionId: number, position: number): string {
  if (source) return `${sourceCacheKey(source)}:${FD_METHOD_KEY}`;
  return `session:${sessionId}:${position}:${FD_METHOD_KEY}`;
}

function sensitivityCancelled(runId: number): boolean {
  return fibersCancelRequested || fibersCancelRunId === runId;
}

async function runSensitivityJob(
  sessionId: number,
  ids: number[],
  position: number,
  blocks: Float32Array,
  runId: number,
  side: "A" | "B",
  source?: SourceRef,
): Promise<Float32Array | { error: string; timingMs: number }> {
  if (!mod) return { error: "module not ready", timingMs: 0 };
  const cacheKey = fdCacheKey(source, sessionId, position);
  const cached = getCachedSourceSensitivity(cacheKey) ?? getCachedSensitivity(sessionId, position);
  if (cached) return cached;

  const prefix = normalizeIds(ids).slice(0, position + 1);
  const t0 = performance.now();
  let started = false;
  const idVec = toVectorInt(prefix);
  const blockVec = toVectorFloat(blocks);
  let spareIdVec: EmbindVectorInt | null = null;
  let sensHandle: unknown = null;
  try {
    let start = mod.startSensitivityBlocks(idVec, blockVec);
    if (start.error) {
      releaseEmbind((start as { sensitivity?: unknown }).sensitivity);
      spareIdVec = toVectorInt(prefix);
      start = mod.startSensitivity(spareIdVec);
    }
    if (start.error) {
      releaseEmbind((start as { sensitivity?: unknown }).sensitivity);
      return { error: start.error, timingMs: performance.now() - t0 };
    }
    started = true;
    sensHandle = start.sensitivity;

    let done = 0;
    let progressed = 0;
    while (!done) {
      if (sensitivityCancelled(runId)) {
        return { error: "cancelled", timingMs: performance.now() - t0 };
      }
      const step = mod.stepSensitivity(SENS_STEP_CHUNK);
      if (step.error) {
        return { error: step.error, timingMs: performance.now() - t0 };
      }
      done = step.done;
      progressed = Math.min(SENS_PAIRS_TOTAL, progressed + SENS_STEP_CHUNK);
      const fraction = progressed / SENS_PAIRS_TOTAL;
      const progress: WorkerOut = {
        type: "sensitivityProgress",
        runId,
        side,
        fraction,
        message: `Computing fibers ${side}… ${Math.round(fraction * 100)}%`,
      };
      self.postMessage(progress);
      await yieldToWorker();
    }
    const peekRaw = mod.peekSensitivity();
    let peekTaken = false;
    try {
      peekTaken = true;
      const live = takeEmbindArray(peekRaw);
      let copied: number[];
      if (live.length) {
        copied = live;
        releaseEmbind(sensHandle);
        sensHandle = null;
      } else {
        const handle = sensHandle;
        sensHandle = null;
        copied = takeEmbindArray(handle as EmbindVec<number>);
      }
      const out = new Float32Array(copied);
      putCachedSourceSensitivity(cacheKey, out);
      putCachedSensitivity(sessionId, position, out);
      return out;
    } finally {
      releaseEmbindUnlessTaken(peekTaken, peekRaw);
    }
  } finally {
    releaseEmbind(sensHandle);
    releaseEmbind(idVec);
    releaseEmbind(blockVec);
    releaseEmbind(spareIdVec);
    if (started) mod.freeSensitivity();
  }
}

type FdSidePack = {
  sessionId: number;
  ids: number[];
  position: number;
  blocks: Float32Array;
  source?: SourceRef;
  key: string;
};

function resolveFdSide(source: SourceRef | undefined, sessionId: number, position: number, ids: number[]): FdSidePack | { error: string } {
  if (source) {
    const resolved = resolveInspection(inspectionHost(), source);
    if ("error" in resolved) return resolved;
    return {
      sessionId: resolved.sessionId,
      ids: resolved.session.ids,
      position: resolved.position,
      blocks: blockOutputsFromSnap(resolved.snapshot, 5, 64),
      source,
      key: fdCacheKey(source, resolved.sessionId, resolved.position),
    };
  }
  const snap = loadCapture(sessionId, position);
  if ("error" in snap) return snap;
  return {
    sessionId,
    ids,
    position,
    blocks: blockOutputsFromSnap(snap, 5, 64),
    key: fdCacheKey(undefined, sessionId, position),
  };
}

async function runFibersPipeline(
  runId: number,
  sideA: FdSidePack,
  sideB: FdSidePack | null,
  positionA: number,
  positionB: number,
  sourceA?: SourceRef,
  sourceB?: SourceRef,
) {
  if (fibersRunning) {
    fibersCancelRunId = runId;
    fibersCancelRequested = true;
    let spin = 0;
    while (fibersRunning && spin++ < 4000) await yieldToWorker();
  }
  fibersRunning = true;
  fibersCancelRunId = null;
  fibersCancelRequested = false;
  const t0 = performance.now();

  try {
  const sensA = await runSensitivityJob(
    sideA.sessionId,
    sideA.ids,
    positionA,
    sideA.blocks,
    runId,
    "A",
    sourceA,
  );
  if ("error" in sensA && sensA.error !== "cancelled") {
    self.postMessage({
      type: "sensitivityDone",
      runId,
      ok: false,
      error: `A: ${sensA.error}`,
    } satisfies WorkerOut);
    return;
  }
  if ("error" in sensA) {
    self.postMessage({
      type: "sensitivityDone",
      runId,
      ok: false,
      error: "cancelled",
    } satisfies WorkerOut);
    return;
  }

  if (!sideB) {
    self.postMessage({
      type: "sensitivityDone",
      runId,
      ok: true,
      sensitivityA: sensA,
      timingMs: performance.now() - t0,
      sourceKeyA: sourceA ? sideA.key : undefined,
      pA: positionA,
    } satisfies WorkerOut);
    return;
  }

  const sensB = await runSensitivityJob(
    sideB.sessionId,
    sideB.ids,
    positionB,
    sideB.blocks,
    runId,
    "B",
    sourceB,
  );
  const timingMs = performance.now() - t0;
  if ("error" in sensB) {
    self.postMessage({
      type: "sensitivityDone",
      runId,
      ok: false,
      error: sensB.error === "cancelled" ? "cancelled" : `B: ${sensB.error}`,
      timingMs,
    } satisfies WorkerOut);
    return;
  }

  self.postMessage({
    type: "sensitivityDone",
    runId,
    ok: true,
    sensitivityA: sensA,
    sensitivityB: sensB,
    timingMs,
    sourceKeyA: sourceA ? sideA.key : undefined,
    sourceKeyB: sourceB ? sideB.key : undefined,
    pA: positionA,
    pB: positionB,
  } satisfies WorkerOut);
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    self.postMessage({
      type: "sensitivityDone",
      runId,
      ok: false,
      error: message,
    } satisfies WorkerOut);
  } finally {
    fibersRunning = false;
  }
}

let vocabularyBuffer: ArrayBuffer | null = null;
async function ensureEngine() {
  if (mod) return;
  mod = await loadModule();
  const modelUrl = new URL("models/stories260K/stories260K.bin", assetBase);
  const tokUrl = new URL("models/stories260K/tok512.bin", assetBase);
  const [modelBuf, tokBuf] = await Promise.all([
    fetch(modelUrl).then((r) => {
      if (!r.ok) throw new Error(`model fetch failed: ${r.status}`);
      return r.arrayBuffer();
    }),
    fetch(tokUrl).then((r) => {
      if (!r.ok) throw new Error(`tokenizer fetch failed: ${r.status}`);
      return r.arrayBuffer();
    }),
  ]);
  // A vocabulary mismatch must not turn a working engine into a failed ranking.
  // Keep the ID-only UI when the static asset cannot be authenticated and parsed.
  try {
    const digest = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", tokBuf)), b => b.toString(16).padStart(2, "0")).join("");
    if (tokBuf.byteLength !== 6227 || digest !== "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312") throw new Error("Unexpected tokenizer asset identity");
    parseVocabulary(tokBuf);
    vocabularyBuffer = tokBuf;
  } catch {
    vocabularyBuffer = null;
  }
  const m = writeBuffer(mod.HEAPU8, mod._malloc, modelBuf);
  const t = writeBuffer(mod.HEAPU8, mod._malloc, tokBuf);
  const err = mod.initEngine(m.ptr, m.len, t.ptr, t.len) as unknown as string;
  mod._free(m.ptr);
  mod._free(t.ptr);
  if (err) throw new Error(err);
  setFp32Bridge({
    exp: (x) => mod!.fp32Op("exp", x, 0),
    sqrt: (x) => mod!.fp32Op("sqrt", x, 0),
    pow: (x, y) => mod!.fp32Op("pow", x, y),
    sin: (x) => mod!.fp32Op("sin", x, 0),
    cos: (x) => mod!.fp32Op("cos", x, 0),
  });
}

async function handleWorkerMessage(msg: WorkerIn): Promise<void> {
  try {
    if (msg.type === "vocabulary") {
      const valid = msg.model === "stories260K" && msg.assetVersion === "tok512-v1";
      self.postMessage({ type: "vocabulary", requestId: msg.requestId, model: msg.model, assetVersion: msg.assetVersion, ok: valid && !!vocabularyBuffer, data: valid && vocabularyBuffer ? vocabularyBuffer.slice(0) : undefined, error: valid ? (vocabularyBuffer ? undefined : "Tokenizer unavailable") : "Tokenizer identity mismatch" } satisfies WorkerOut);
      return;
    }
    if (isGenCommand(msg.type)) {
      await ensureEngine();
      const genMsg = msg as Parameters<GenerationBridge["dispatch"]>[0];
      const previousRun = generationBridge?.runtime.activeRunId ?? null;
      await ensureGenerationBridge().dispatch(genMsg);
      if (genMsg.type === "genCancel") {
        dropSourceRunCaches("generate", genMsg.runId);
      } else if (genMsg.type === "genStart" && previousRun != null && previousRun !== genMsg.runId) {
        dropSourceRunCaches("generate", previousRun);
      }
      return;
    }
    if (msg.type === "cancel") {
      cancelRunId = msg.runId;
      fibersCancelRunId = msg.runId;
      fibersCancelRequested = true;
      analysisGen += 1;
      return;
    }
    if (msg.type === "capturePosition") {
      await ensureEngine();
      const req = msg;
      if (cancelRunId === req.runId) {
        self.postMessage({
          type: "capturePosition",
          requestId: req.requestId,
          runId: req.runId,
          ok: false,
          error: "cancelled",
        } satisfies WorkerOut);
        return;
      }
      if (req.source) {
        const resolved = resolveInspection(inspectionHost(), req.source);
        if ("error" in resolved) {
          self.postMessage({
            type: "capturePosition",
            requestId: req.requestId,
            runId: req.runId,
            ok: false,
            error: resolved.error,
          } satisfies WorkerOut);
          return;
        }
        self.postMessage({
          type: "capturePosition",
          requestId: req.requestId,
          runId: req.runId,
          ok: true,
          snapshot: resolved.snapshot,
        } satisfies WorkerOut);
        return;
      }
      const loaded = loadCapture(req.sessionId, req.position);
      if ("error" in loaded) {
        self.postMessage({
          type: "capturePosition",
          requestId: req.requestId,
          runId: req.runId,
          ok: false,
          error: loaded.error,
        } satisfies WorkerOut);
        return;
      }
      self.postMessage({
        type: "capturePosition",
        requestId: req.requestId,
        runId: req.runId,
        ok: true,
        snapshot: loaded,
      } satisfies WorkerOut);
      return;
    }
    if (msg.type === "resolveInspection") {
      await ensureEngine();
      const resolved = resolveInspection(inspectionHost(), msg.source);
      if ("error" in resolved) {
        self.postMessage({
          type: "resolveInspection",
          requestId: msg.requestId,
          runId: msg.runId,
          ok: false,
          error: resolved.error,
        } satisfies WorkerOut);
        return;
      }
      self.postMessage({
        type: "resolveInspection",
        requestId: msg.requestId,
        runId: msg.runId,
        ok: true,
        source: resolved.source,
        snapshot: resolved.snapshot,
        session: resolved.session,
        logits: resolved.logits,
        top5: resolved.top5,
        cacheHit: resolved.cacheHit,
        forwards: inspectionCacheStats().forwards,
      } satisfies WorkerOut);
      return;
    }
    if (msg.type === "inspectionStats") {
      const heap = mod?.HEAPU8?.byteLength;
      self.postMessage({
        type: "inspectionStats",
        requestId: msg.requestId,
        ok: true,
        stats: inspectionCacheStats(),
        heapBytes: heap,
      } satisfies WorkerOut);
      return;
    }
    if (msg.type === "resetInspectionCounters") {
      resetInspectionCounters();
      self.postMessage({
        type: "resetInspectionCounters",
        requestId: msg.requestId,
        ok: true,
      } satisfies WorkerOut);
      return;
    }
    if (msg.type === "computeSensitivity") {
      await ensureEngine();
      const req = msg;
      if (heavyRequestStale(req)) {
        self.postMessage({
          type: "sensitivityDone",
          runId: req.runId,
          ok: false,
          error: "cancelled",
        } satisfies WorkerOut);
        return;
      }
      fibersRunning = true;
      fibersCancelRequested = false;
      try {
      const parsed = req.source ? parseSourceRef(req.source) : null;
      const source = parsed && parsed.ok ? parsed.ref : undefined;
      const fallbackIds =
        lastCompare && lastCompare.runId === req.runId
          ? normalizeIds((req.side === "A" ? lastCompare.sideA : lastCompare.sideB).run.ids)
          : [];
      const pack = resolveFdSide(source, req.sessionId, req.position, fallbackIds);
      if ("error" in pack) {
        self.postMessage({
          type: "sensitivityDone",
          runId: req.runId,
          ok: false,
          error: pack.error,
        } satisfies WorkerOut);
        return;
      }
      const sens = await runSensitivityJob(
        pack.sessionId,
        pack.ids,
        pack.position,
        pack.blocks,
        req.runId,
        req.side,
        pack.source,
      );
      if ("error" in sens) {
        self.postMessage({
          type: "sensitivityDone",
          runId: req.runId,
          ok: false,
          error: sens.error,
        } satisfies WorkerOut);
        return;
      }
      const patch =
        req.side === "A"
          ? { sensitivityA: sens, sensitivityB: lastCompare?.sideB.run.sensitivity }
          : { sensitivityA: lastCompare?.sideA.run.sensitivity, sensitivityB: sens };
      self.postMessage({
        type: "sensitivityDone",
        runId: req.runId,
        ok: true,
        ...patch,
        timingMs: 0,
        sourceKeyA: req.side === "A" ? pack.key : undefined,
        sourceKeyB: req.side === "B" ? pack.key : undefined,
        pA: req.side === "A" ? pack.position : undefined,
        pB: req.side === "B" ? pack.position : undefined,
      } satisfies WorkerOut);
      return;
      } finally {
        fibersRunning = false;
        try {
          mod?.freeSensitivity();
        } catch {
          /* already freed */
        }
      }
    }
    if (msg.type === "computeFibers") {
      await ensureEngine();
      const req = msg;
      if (heavyRequestStale(req)) {
        self.postMessage({
          type: "sensitivityDone",
          runId: req.runId,
          ok: false,
          error: "cancelled",
        } satisfies WorkerOut);
        return;
      }
      const sourceA = req.sourceA && parseSourceRef(req.sourceA).ok ? (parseSourceRef(req.sourceA) as { ok: true; ref: SourceRef }).ref : undefined;
      const sourceB = req.sourceB && parseSourceRef(req.sourceB).ok ? (parseSourceRef(req.sourceB) as { ok: true; ref: SourceRef }).ref : undefined;
      const wantB = req.sides !== "A" && (!!sourceB || (!sourceA && !!lastCompare));
      let packA: FdSidePack | { error: string };
      let packB: FdSidePack | { error: string } | null = null;
      if (sourceA) {
        packA = resolveFdSide(sourceA, 0, req.positionA, []);
        if (wantB && sourceB) packB = resolveFdSide(sourceB, 0, req.positionB, []);
      } else {
        if (!lastCompare || lastCompare.runId !== req.runId) {
          self.postMessage({
            type: "sensitivityDone",
            runId: req.runId,
            ok: false,
            error: "stale compare (runId)",
          } satisfies WorkerOut);
          return;
        }
        if (heldSessionA == null || (wantB && heldSessionB == null)) {
          self.postMessage({
            type: "sensitivityDone",
            runId: req.runId,
            ok: false,
            error: "missing inspection session",
          } satisfies WorkerOut);
          return;
        }
        packA = resolveFdSide(undefined, heldSessionA, req.positionA, normalizeIds(lastCompare.sideA.run.ids));
        if (wantB && heldSessionB != null) {
          packB = resolveFdSide(undefined, heldSessionB, req.positionB, normalizeIds(lastCompare.sideB.run.ids));
        }
      }
      if ("error" in packA || (packB && "error" in packB)) {
        const packError = "error" in packA ? packA.error : packB && "error" in packB ? packB.error : "FD resolve failed";
        self.postMessage({
          type: "sensitivityDone",
          runId: req.runId,
          ok: false,
          error: packError,
        } satisfies WorkerOut);
        return;
      }
      const sideB = packB && !("error" in packB) ? packB : null;
      await runFibersPipeline(
        req.runId,
        packA,
        sideB,
        packA.position,
        sideB ? sideB.position : packA.position,
        sourceA,
        sourceB,
      );
      return;
    }
    if (msg.type === "inspectTensor") {
      await ensureEngine();
      const req = msg;
      if (req.source) {
        const meta = resolveSourceMeta(inspectionHost(), req.source);
        if (!meta.ok) {
          self.postMessage({
            type: "inspectTensor",
            requestId: req.requestId,
            runId: req.runId,
            revision: req.revision,
            ok: false,
            error: meta.error,
          } satisfies WorkerOut);
          return;
        }
      }
      if (req.weightId != null) {
        const data = weightReader("stories260K")(req.weightId, req.layer ?? 0, req.r0 ?? 0, req.r1 ?? 0, req.c0 ?? 0, req.c1 ?? 0);
        if ("error" in data) {
          self.postMessage({
            type: "inspectTensor",
            requestId: req.requestId,
            runId: req.runId,
            revision: req.revision,
            ok: false,
            error: data.error,
          } satisfies WorkerOut);
          return;
        }
        const rows = (req.r1 ?? 0) - (req.r0 ?? 0);
        const cols = (req.c1 ?? 0) - (req.c0 ?? 0);
        const owned = new Float32Array(data);
        self.postMessage(
          {
            type: "inspectTensor",
            requestId: req.requestId,
            runId: req.runId,
            revision: req.revision,
            ok: true,
            rows,
            cols,
            data: owned,
          } satisfies WorkerOut,
          { transfer: [owned.buffer] },
        );
        return;
      }
      if (req.kvKind != null && (req.kvHead != null || req.queryHead != null) && req.t0 != null && req.t1 != null && req.layer != null) {
        const mapped = mapKvHead(req.kvHead, req.queryHead);
        if (typeof mapped !== "number") {
          self.postMessage({
            type: "inspectTensor",
            requestId: req.requestId,
            runId: req.runId,
            revision: req.revision,
            ok: false,
            error: mapped.error,
          } satisfies WorkerOut);
          return;
        }
        let sessionId = req.sessionId;
        let queryPosition = req.queryPosition;
        let source = req.source;
        if (req.source) {
          const parsed = parseSourceRef(req.source);
          if (!parsed.ok) {
            self.postMessage({
              type: "inspectTensor",
              requestId: req.requestId,
              runId: req.runId,
              revision: req.revision,
              ok: false,
              error: parsed.error,
            } satisfies WorkerOut);
            return;
          }
          const meta = resolveSourceMeta(inspectionHost(), parsed.ref);
          if (!meta.ok) {
            self.postMessage({
              type: "inspectTensor",
              requestId: req.requestId,
              runId: req.runId,
              revision: req.revision,
              ok: false,
              error: meta.error,
            } satisfies WorkerOut);
            return;
          }
          sessionId = meta.sessionId;
          queryPosition = parsed.ref.p;
          source = parsed.ref;
        }
        const range = kvRangeError(req.t0, req.t1, queryPosition);
        if (range) {
          self.postMessage({
            type: "inspectTensor",
            requestId: req.requestId,
            runId: req.runId,
            revision: req.revision,
            ok: false,
            error: range,
          } satisfies WorkerOut);
          return;
        }
        const data = kvReader("stories260K", sessionId, source)(
          req.layer,
          req.kvKind,
          mapped,
          req.t0,
          req.t1,
          queryPosition,
        );
        if ("error" in data) {
          self.postMessage({
            type: "inspectTensor",
            requestId: req.requestId,
            runId: req.runId,
            revision: req.revision,
            ok: false,
            error: data.error,
          } satisfies WorkerOut);
          return;
        }
        const ownedKv = new Float32Array(data);
        self.postMessage(
          {
            type: "inspectTensor",
            requestId: req.requestId,
            runId: req.runId,
            revision: req.revision,
            ok: true,
            rows: req.t1 - req.t0,
            cols: 8,
            data: ownedKv,
          } satisfies WorkerOut,
          { transfer: [ownedKv.buffer] },
        );
        return;
      }
      self.postMessage({
        type: "inspectTensor",
        requestId: req.requestId,
        runId: req.runId,
        revision: req.revision,
        ok: false,
        error: "inspectTensor: specify weightId or kv slice",
      } satisfies WorkerOut);
      return;
    }
    if (msg.type === "cancelAnalysis") {
      return;
    }
    if (msg.type === "analyzeDifferences") {
      await ensureEngine();
      const req = msg;
      if (heavyRequestStale(req)) {
        self.postMessage({
          type: "analyzeDifferences",
          requestId: req.requestId,
          runId: req.runId,
          ok: false,
          error: "cancelled",
        } satisfies WorkerOut);
        return;
      }
      const gen = analysisGen;
      let snapA: PositionSnapshot | { error: string };
      let snapB: PositionSnapshot | { error: string };
      if (req.sourceA && req.sourceB) {
        const resolvedA = resolveInspection(inspectionHost(), req.sourceA);
        const resolvedB = resolveInspection(inspectionHost(), req.sourceB);
        snapA = "error" in resolvedA ? resolvedA : resolvedA.snapshot;
        snapB = "error" in resolvedB ? resolvedB : resolvedB.snapshot;
      } else {
        snapA = loadCapture(req.sessionA, req.positionA);
        snapB = loadCapture(req.sessionB, req.positionB);
      }
      if ("error" in snapA || "error" in snapB) {
        self.postMessage({
          type: "analyzeDifferences",
          requestId: req.requestId,
          runId: req.runId,
          ok: false,
          error: "error" in snapA ? snapA.error : (snapB as { error: string }).error,
        } satisfies WorkerOut);
        return;
      }
      const report = await analyzeDifferences({
        snapA,
        snapB,
        readWeight: weightReader("stories260K"),
        metrics: req.metrics,
        filters: req.filters,
        limit: req.limit,
        cursor: req.cursor,
        layer: req.layer,
        stage: req.stage,
        consumerOf: req.consumerOf,
        control: {
          aborted: () => gen !== analysisGen || heavyRequestStale(req),
          tick: () => new Promise((resolve) => setTimeout(resolve, 0)),
        },
      });
      if (gen !== analysisGen || report.cancelled) {
        self.postMessage({
          type: "analyzeDifferences",
          requestId: req.requestId,
          runId: req.runId,
          ok: false,
          error: "cancelled",
        } satisfies WorkerOut);
        return;
      }
      if (!req.metrics.includes("contribution")) report.linearPairs = linearPairCount();
      if (mod) {
        for (const hit of report.hits) {
          if (
            hit.target.outputIndex != null &&
            (hit.metric === "probability" || hit.metric === "logit" || (hit.target.layer < 0 && hit.target.stage === 19))
          ) {
            hit.token = mod.decodeToken(0, hit.target.outputIndex);
          }
        }
      }
      self.postMessage({
        type: "analyzeDifferences",
        requestId: req.requestId,
        runId: req.runId,
        ok: true,
        report,
      } satisfies WorkerOut);
      return;
    }
    if (msg.type === "runOperationsVerify") {
      await ensureEngine();
      const req = msg;
      if (!lastCompare || lastCompare.runId !== req.runId) {
        self.postMessage({
          type: "runOperationsVerify",
          requestId: req.requestId,
          runId: req.runId,
          ok: false,
          error: "no compare for runId",
        } satisfies WorkerOut);
        return;
      }
      const traceForRun = (
        sessionId: number,
        position: number,
        layer: number,
        stage: number,
        outputIndex: number,
        side: "A" | "B",
      ): OperationTrace => {
        const loaded = loadCapture(sessionId, position);
        if ("error" in loaded) {
          return {
            resultRef: { layer, stage, index: outputIndex },
            resultValue: NaN,
            operands: [],
            steps: [],
            error: loaded.error,
          };
        }
        const sidePack = side === "B" ? lastCompare!.sideB : lastCompare!.sideA;
        const session: SessionInfo = {
          sessionId,
          schemaVersion: loaded.schemaVersion,
          ids: sidePack.run.ids ?? [],
          tokenLabels: sidePack.run.tokenLabels ?? [],
          nLayers: 5,
          dim: 64,
          nHeads: 8,
          seqLen: mod!.maxSeqLen(),
        };
        const services = {
          readWeight: weightReader("stories260K"),
          readKv: kvReader("stories260K", sessionId),
        };
        return traceOpId(
          loaded,
          session,
          { modelKey: "stories260K", sessionId, side, p: position },
          layer,
          stage,
          outputIndex,
          services,
        );
      };
      try {
        const report = runVerifyOperationsSuite({
          runId: req.runId,
          sessionIdA: lastCompare.sideA.sessionId,
          sessionIdB: lastCompare.sideB.sessionId,
          posB: lastCompare.sideB.position,
          idsA: lastCompare.sideA.run.ids ?? [],
          idsB: lastCompare.sideB.run.ids ?? [],
          lenA: lastCompare.sideA.run.ids?.length ?? 0,
          loadCapture,
          trace: traceForRun,
          readWeight: weightReader("stories260K"),
          readKv: (sessionId) => kvReader("stories260K", sessionId),
        });
        self.postMessage({
          type: "runOperationsVerify",
          requestId: req.requestId,
          runId: req.runId,
          ok: report.ok,
          report,
        } satisfies WorkerOut);
      } catch (e) {
        const message = e instanceof Error ? e.message : String(e);
        self.postMessage({
          type: "runOperationsVerify",
          requestId: req.requestId,
          runId: req.runId,
          ok: false,
          error: message,
        } satisfies WorkerOut);
      }
      return;
    }
    if (msg.type === "inspectOperation") {
      await ensureEngine();
      const req = msg;
      if (req.source) {
        const traced = inspectTraceForSource(inspectionHost(), req.source, req.layer, req.stage, req.outputIndex, req.operator);
        if ("error" in traced) {
          self.postMessage({
            type: "inspectOperation",
            requestId: req.requestId,
            runId: req.runId,
            revision: req.revision,
            ok: false,
            error: traced.error,
          } satisfies WorkerOut);
          return;
        }
        self.postMessage({
          type: "inspectOperation",
          requestId: req.requestId,
          runId: req.runId,
          revision: req.revision,
          source: req.source,
          operator: req.operator ?? "stage",
          ok: !traced.trace.error,
          error: traced.trace.error,
          trace: traced.trace,
        } satisfies WorkerOut);
        return;
      }
      const loaded = loadCapture(req.sessionId, req.position);
      if ("error" in loaded) {
        self.postMessage({
          type: "inspectOperation",
          requestId: req.requestId,
          runId: req.runId,
          revision: req.revision,
          ok: false,
          error: loaded.error,
        } satisfies WorkerOut);
        return;
      }
      const cacheKey = `session:${req.sessionId}:${req.position}:trace:${req.layer}:${req.stage}:${req.outputIndex}`;
      const cached = getCachedTrace<import("../inspection/operationTrace").OperationTrace>(cacheKey);
      if (cached) {
        self.postMessage({
          type: "inspectOperation",
          requestId: req.requestId,
          runId: req.runId,
          revision: req.revision,
          ok: true,
          trace: cached,
        } satisfies WorkerOut);
        return;
      }
      const sidePack =
        lastCompare && lastCompare.runId === req.runId
          ? req.side === "B"
            ? lastCompare.sideB
            : lastCompare.sideA
          : null;
      const session: SessionInfo = {
        sessionId: req.sessionId,
        schemaVersion: loaded.schemaVersion,
        ids: sidePack?.run.ids ?? [],
        tokenLabels: sidePack?.run.tokenLabels ?? [],
        nLayers: 5,
        dim: 64,
        nHeads: 8,
        seqLen: mod!.maxSeqLen(),
      };
      const services = {
        readWeight: weightReader("stories260K"),
        readKv: kvReader("stories260K", req.sessionId),
      };
      const trace = traceOpId(loaded, session, { modelKey: "stories260K", sessionId: req.sessionId, side: req.side, p: req.position }, req.layer, req.stage, req.outputIndex, services);
      putCachedTrace(cacheKey, trace);
      self.postMessage({
        type: "inspectOperation",
        requestId: req.requestId,
        runId: req.runId,
        revision: req.revision,
        ok: !trace.error,
        error: trace.error,
        trace,
      } satisfies WorkerOut);
      return;
    }
    if (msg.type === "init") {
      if (msg.assetBase) assetBase = msg.assetBase;
      await ensureEngine();
      const cat = mod!.getTensorCatalog();
      const out: WorkerOut = {
        type: "ready",
        maxSeqLen: mod!.maxSeqLen(),
        vocabSize: Number(cat.vocabSize) || undefined,
        capabilities: {
          tensorDetail: !cat.error,
          inspectOps: !cat.error,
          schemaVersion: 2,
        },
      };
      self.postMessage(out);
      return;
    }
    if (msg.type === "compare") {
      analysisGen += 1;
      await ensureEngine();
      const req = msg as CompareRequest;
      cancelRunId = null;
      fibersCancelRunId = null;
      const progress = (message: string, fraction?: number) => {
        const p: WorkerOut = { type: "progress", runId: req.runId, message, fraction };
        self.postMessage(p);
      };
      if (heldSessionA != null) {
        dropSessionCaches(heldSessionA);
        mod!.closeSession(heldSessionA);
      }
      if (heldSessionB != null) {
        dropSessionCaches(heldSessionB);
        mod!.closeSession(heldSessionB);
      }
      heldSessionA = heldSessionB = null;
      dropCompareCaches();

      const tCompare0 = performance.now();
      progress("Running prompt A (session)…", 0.1);
      const sideA = runInspectionSide(req.promptA, req.runId);
      if ("error" in sideA) {
        self.postMessage({
          type: "compare",
          requestId: req.requestId,
          runId: req.runId,
          ok: false,
          error: sideA.error,
        } satisfies WorkerOut);
        return;
      }
      heldSessionA = sideA.sessionId;
      progress("Running prompt B…", 0.55);
      const sideB = runInspectionSide(req.promptB, req.runId);
      if ("error" in sideB) {
        self.postMessage({
          type: "compare",
          requestId: req.requestId,
          runId: req.runId,
          ok: false,
          error: sideB.error,
        } satisfies WorkerOut);
        return;
      }
      heldSessionB = sideB.sessionId;
      if (cancelRunId === req.runId) {
        self.postMessage({
          type: "compare",
          requestId: req.requestId,
          runId: req.runId,
          ok: false,
          error: "cancelled",
        } satisfies WorkerOut);
        return;
      }
      const compareMs = performance.now() - tCompare0;
      progress("Done", 1);
      const ok: WorkerOut = {
        type: "compare",
        requestId: req.requestId,
        runId: req.runId,
        ok: true,
        a: sideA.run,
        b: sideB.run,
        maxSeqLen: mod!.maxSeqLen(),
        sessionIdA: sideA.sessionId,
        sessionIdB: sideB.sessionId,
        positionA: sideA.position,
        positionB: sideB.position,
        sensitivityReady: false,
        inspectionMeta: sideA.inspectionMeta,
        snapshotA: sideA.snapshot,
        snapshotB: sideB.snapshot,
        timingCompareMs: compareMs,
      };
      lastCompare = { runId: req.runId, sideA, sideB };
      self.postMessage(ok);
    }
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    self.postMessage({ type: "error", message } satisfies WorkerOut);
  }
}

function noteIncomingWorkerMessage(msg: WorkerIn) {
  if (msg.type === "cancelAnalysis") {
    invalidateHeavyAnalyses();
    return;
  }
  if (msg.type === "cancel") {
    cancelRunId = msg.runId;
    fibersCancelRunId = msg.runId;
    invalidateHeavyAnalyses();
    return;
  }
  if (
    msg.type === "genPlay" ||
    msg.type === "genSeek" ||
    msg.type === "genCancel" ||
    msg.type === "genStart" ||
    msg.type === "compare"
  ) {
    invalidateHeavyAnalyses();
    return;
  }
  if (msg.type === "analyzeDifferences" || msg.type === "computeFibers" || msg.type === "computeSensitivity") {
    (msg as WorkerIn & { __heavySerial?: number }).__heavySerial = ++heavySerial;
    fibersCancelRequested = false;
  }
}

self.onmessage = (ev: MessageEvent<WorkerIn>) => {
  noteIncomingWorkerMessage(ev.data);
  workerInbox = workerInbox.then(() => handleWorkerMessage(ev.data));
};

export type { RunResult };
export { runGolden };