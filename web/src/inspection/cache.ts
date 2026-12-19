import { sourceBelongsToRun, type SourceRef } from "./sourceRef.ts";

type PositionSnapshot = {
  sessionId: number;
  position: number;
  schemaVersion: number;
  floatCount: number;
  values: Float32Array;
  descriptors: {
    stage: number;
    layer: number;
    head: number;
    offsetFloats: number;
    rows: number;
    cols: number;
    rank: number;
  }[];
  timingMs: number;
};

type OperationTrace = {
  operands?: unknown[];
  steps?: unknown[];
  terms?: number[];
  prefixes?: number[];
  series?: { x?: Float32Array; w?: Float32Array };
  error?: string;
};

const SNAP_LIMIT = 2 * 1024 * 1024;
const TILE_LIMIT = 2 * 1024 * 1024;
const KV_LIMIT = 2 * 1024 * 1024;
const TRACE_LIMIT = 2 * 1024 * 1024;
const S_LIMIT = 1024 * 1024;

type LruEntry<T> = {
  key: string;
  bytes: number;
  at: number;
  value: T;
};

export type CacheBucketStats = {
  entries: number;
  bytes: number;
  hits: number;
  misses: number;
  stores: number;
  skipped: number;
  evictions: number;
};

export type InspectionCacheStats = {
  snapshots: CacheBucketStats;
  weights: CacheBucketStats;
  kv: CacheBucketStats;
  traces: CacheBucketStats;
  sensitivity: CacheBucketStats;
  forwards: number;
  captureHits: number;
};

let clock = 1;
let forwards = 0;
let captureHits = 0;

function emptyStats(): CacheBucketStats {
  return { entries: 0, bytes: 0, hits: 0, misses: 0, stores: 0, skipped: 0, evictions: 0 };
}

function makeBucket<T>(limit: number) {
  const map = new Map<string, LruEntry<T>>();
  let bytes = 0;
  const stats = emptyStats();

  function sync() {
    stats.entries = map.size;
    stats.bytes = bytes;
  }

  function evictUntil(need: number) {
    while (bytes + need > limit && map.size > 0) {
      let oldest: LruEntry<T> | null = null;
      for (const e of map.values()) {
        if (!oldest || e.at < oldest.at) oldest = e;
      }
      if (!oldest) break;
      bytes -= oldest.bytes;
      map.delete(oldest.key);
      stats.evictions += 1;
    }
  }

  return {
    get(key: string): T | null {
      const hit = map.get(key);
      if (!hit) {
        stats.misses += 1;
        return null;
      }
      hit.at = ++clock;
      stats.hits += 1;
      return hit.value;
    },
    peek(key: string): T | null {
      return map.get(key)?.value ?? null;
    },
    put(key: string, value: T, entryBytes: number): boolean {
      if (entryBytes > limit) {
        stats.skipped += 1;
        return false;
      }
      const prev = map.get(key);
      if (prev) {
        bytes -= prev.bytes;
        map.delete(key);
      }
      evictUntil(entryBytes);
      if (bytes + entryBytes > limit) {
        stats.skipped += 1;
        sync();
        return false;
      }
      map.set(key, { key, bytes: entryBytes, at: ++clock, value });
      bytes += entryBytes;
      stats.stores += 1;
      sync();
      return true;
    },
    dropWhere(pred: (key: string) => boolean) {
      for (const k of [...map.keys()]) {
        if (!pred(k)) continue;
        const e = map.get(k)!;
        bytes -= e.bytes;
        map.delete(k);
      }
      sync();
    },
    clear() {
      map.clear();
      bytes = 0;
      sync();
    },
    stats(): CacheBucketStats {
      sync();
      return { ...stats };
    },
    keys(): string[] {
      return [...map.keys()];
    },
  };
}

const packs = makeBucket<PositionSnapshot>(SNAP_LIMIT);
const tiles = makeBucket<Float32Array>(TILE_LIMIT);
const kvs = makeBucket<Float32Array>(KV_LIMIT);
const traces = makeBucket<unknown>(TRACE_LIMIT);
const sens = makeBucket<Float32Array>(S_LIMIT);

export function snapshotCacheBytes(snap: PositionSnapshot): number {
  let bytes = snap.values.byteLength;
  bytes += snap.descriptors.length * 28;
  bytes += 64;
  return bytes;
}

export function typedArrayBytes(data: Float32Array): number {
  return data.byteLength + 32;
}

export function traceCacheBytes(trace: unknown): number {
  const t = trace as OperationTrace | null;
  if (!t || typeof t !== "object") return 64;
  let bytes = 128;
  bytes += (t.operands?.length ?? 0) * 64;
  bytes += (t.steps?.length ?? 0) * 48;
  bytes += (t.terms?.length ?? 0) * 8;
  bytes += (t.prefixes?.length ?? 0) * 8;
  if (t.series?.x) bytes += t.series.x.byteLength;
  if (t.series?.w) bytes += t.series.w.byteLength;
  if (t.error) bytes += t.error.length * 2;
  return bytes;
}

function packKey(sessionId: number, position: number) {
  return `session:${sessionId}:${position}`;
}

function sensKey(sessionId: number, position: number) {
  return `session:${sessionId}:${position}`;
}

export function noteForward(): void {
  forwards += 1;
}

export function noteCaptureHit(): void {
  captureHits += 1;
}

export function getCachedPosition(sessionId: number, position: number): PositionSnapshot | null {
  return packs.get(packKey(sessionId, position));
}

export function putCachedPosition(snap: PositionSnapshot): void {
  packs.put(packKey(snap.sessionId, snap.position), snap, snapshotCacheBytes(snap));
}

export function getCachedSourceSnapshot(key: string): PositionSnapshot | null {
  return packs.get(key);
}

export function putCachedSourceSnapshot(key: string, snap: PositionSnapshot): void {
  packs.put(key, snap, snapshotCacheBytes(snap));
}

export function getCachedSensitivity(sessionId: number, position: number): Float32Array | null {
  return sens.get(sensKey(sessionId, position));
}

export function putCachedSensitivity(sessionId: number, position: number, data: Float32Array): void {
  sens.put(sensKey(sessionId, position), data, typedArrayBytes(data));
}

export function getCachedSourceSensitivity(key: string): Float32Array | null {
  return sens.get(key);
}

export function putCachedSourceSensitivity(key: string, data: Float32Array): void {
  sens.put(key, data, typedArrayBytes(data));
}

export function getCachedTile(key: string): Float32Array | null {
  return tiles.get(key);
}

export function putCachedTile(key: string, data: Float32Array): void {
  tiles.put(key, new Float32Array(data), typedArrayBytes(data));
}

export function getCachedKv(key: string): Float32Array | null {
  return kvs.get(key);
}

export function putCachedKv(key: string, data: Float32Array): void {
  kvs.put(key, new Float32Array(data), typedArrayBytes(data));
}

export function getCachedTrace<T>(key: string): T | null {
  return traces.get(key) as T | null;
}

export function putCachedTrace(key: string, trace: unknown): void {
  traces.put(key, trace, traceCacheBytes(trace));
}

export function dropSessionCaches(sessionId: number): void {
  const sessionPrefix = `session:${sessionId}:`;
  packs.dropWhere((k) => k.startsWith(sessionPrefix) || k.includes(`:${sessionId}:`));
  kvs.dropWhere((k) => k.includes(`:${sessionId}:`) || k.startsWith(sessionPrefix));
  traces.dropWhere((k) => k.startsWith(sessionPrefix) || k.includes(`:${sessionId}:`));
  sens.dropWhere((k) => k.startsWith(sessionPrefix) || k.includes(`:${sessionId}:`));
}

export function dropSourceRunCaches(kind: SourceRef["kind"], runId: number): void {
  const match = (k: string) => sourceBelongsToRun(k, kind, runId);
  packs.dropWhere(match);
  kvs.dropWhere(match);
  traces.dropWhere(match);
  sens.dropWhere(match);
}

export function dropCompareCaches(): void {
  const match = (k: string) => k.startsWith("compare:") || k.startsWith("session:");
  packs.dropWhere(match);
  kvs.dropWhere(match);
  traces.dropWhere(match);
  sens.dropWhere(match);
}

export function clearInspectionCache(): void {
  packs.clear();
  tiles.clear();
  kvs.clear();
  traces.clear();
  sens.clear();
}

export function inspectionCacheStats(): InspectionCacheStats {
  return {
    snapshots: packs.stats(),
    weights: tiles.stats(),
    kv: kvs.stats(),
    traces: traces.stats(),
    sensitivity: sens.stats(),
    forwards,
    captureHits,
  };
}

export function resetInspectionCounters(): void {
  forwards = 0;
  captureHits = 0;
}

export function cacheKeys(): { snapshots: string[]; kv: string[]; traces: string[]; weights: string[] } {
  return { snapshots: packs.keys(), kv: kvs.keys(), traces: traces.keys(), weights: tiles.keys() };
}
