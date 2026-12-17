import type { PositionSnapshot } from "./types";

const PACK_LIMIT = 2 * 1024 * 1024;
const S_LIMIT = 1024 * 1024;

type PackEntry = {
  key: string;
  bytes: number;
  at: number;
  snap: PositionSnapshot;
};

type SensEntry = {
  key: string;
  bytes: number;
  at: number;
  data: Float32Array;
};

let packBytes = 0;
let sensBytes = 0;
const packs = new Map<string, PackEntry>();
const sens = new Map<string, SensEntry>();

function packKey(sessionId: number, position: number) {
  return `${sessionId}:${position}`;
}

export function getCachedPosition(sessionId: number, position: number): PositionSnapshot | null {
  const key = packKey(sessionId, position);
  const hit = packs.get(key);
  if (hit) {
    hit.at = Date.now();
    return hit.snap;
  }
  return null;
}

export function putCachedPosition(snap: PositionSnapshot): void {
  const key = packKey(snap.sessionId, snap.position);
  const bytes = snap.values.byteLength;
  const prev = packs.get(key);
  if (prev) {
    packBytes -= prev.bytes;
    packs.delete(key);
  }
  while (packBytes + bytes > PACK_LIMIT && packs.size > 0) {
    let oldest: PackEntry | null = null;
    for (const e of packs.values()) {
      if (!oldest || e.at < oldest.at) oldest = e;
    }
    if (!oldest) break;
    packBytes -= oldest.bytes;
    packs.delete(oldest.key);
  }
  packs.set(key, { key, bytes, at: Date.now(), snap });
  packBytes += bytes;
}

export function getCachedSensitivity(sessionId: number, position: number): Float32Array | null {
  const key = `${sessionId}:${position}`;
  const hit = sens.get(key);
  if (hit) {
    hit.at = Date.now();
    return hit.data;
  }
  return null;
}

export function putCachedSensitivity(sessionId: number, position: number, data: Float32Array): void {
  const key = `${sessionId}:${position}`;
  const bytes = data.byteLength;
  const prev = sens.get(key);
  if (prev) {
    sensBytes -= prev.bytes;
    sens.delete(key);
  }
  while (sensBytes + bytes > S_LIMIT && sens.size > 0) {
    let oldest: SensEntry | null = null;
    for (const e of sens.values()) {
      if (!oldest || e.at < oldest.at) oldest = e;
    }
    if (!oldest) break;
    sensBytes -= oldest.bytes;
    sens.delete(oldest.key);
  }
  sens.set(key, { key, bytes, at: Date.now(), data });
  sensBytes += bytes;
}

export function clearInspectionCache(): void {
  packs.clear();
  sens.clear();
  packBytes = 0;
  sensBytes = 0;
  tileCache.clear();
  kvCache.clear();
  traceCache.clear();
  tileBytes = 0;
  kvBytes = 0;
  traceBytes = 0;
}

const TILE_LIMIT = 2 * 1024 * 1024;
let tileBytes = 0;
const tileCache = new Map<string, { key: string; at: number; bytes: number; data: Float32Array }>();

function evictLru<T extends { at: number; bytes: number; key: string }>(
  map: Map<string, T>,
  bytesRef: { v: number },
  need: number,
) {
  while (bytesRef.v + need > TILE_LIMIT && map.size > 0) {
    let oldest: T | null = null;
    for (const e of map.values()) {
      if (!oldest || e.at < oldest.at) oldest = e;
    }
    if (!oldest) break;
    bytesRef.v -= oldest.bytes;
    map.delete(oldest.key);
  }
}

export function getCachedTile(key: string): Float32Array | null {
  const hit = tileCache.get(key);
  if (!hit) return null;
  hit.at = Date.now();
  return hit.data;
}

export function putCachedTile(key: string, data: Float32Array): void {
  const bytes = data.byteLength;
  const prev = tileCache.get(key);
  if (prev) {
    tileBytes -= prev.bytes;
    tileCache.delete(key);
  }
  const bytesRef = { v: tileBytes };
  evictLru(tileCache, bytesRef, bytes);
  tileBytes = bytesRef.v;
  tileCache.set(key, { key, at: Date.now(), bytes, data: new Float32Array(data) });
  tileBytes += bytes;
}

let kvBytes = 0;
const kvCache = new Map<string, { key: string; at: number; bytes: number; data: Float32Array }>();

export function getCachedKv(key: string): Float32Array | null {
  const hit = kvCache.get(key);
  if (!hit) return null;
  hit.at = Date.now();
  return hit.data;
}

export function putCachedKv(key: string, data: Float32Array): void {
  const bytes = data.byteLength;
  const prev = kvCache.get(key);
  if (prev) {
    kvBytes -= prev.bytes;
    kvCache.delete(key);
  }
  const bytesRef = { v: kvBytes };
  evictLru(kvCache, bytesRef, bytes);
  kvBytes = bytesRef.v;
  kvCache.set(key, { key, at: Date.now(), bytes, data: new Float32Array(data) });
  kvBytes += bytes;
}

let traceBytes = 0;
const traceCache = new Map<string, { key: string; at: number; bytes: number; trace: unknown }>();

export function getCachedTrace<T>(key: string): T | null {
  const hit = traceCache.get(key);
  if (!hit) return null;
  hit.at = Date.now();
  return hit.trace as T;
}

export function putCachedTrace(key: string, trace: unknown): void {
  const bytes = 4096;
  const prev = traceCache.get(key);
  if (prev) {
    traceBytes -= prev.bytes;
    traceCache.delete(key);
  }
  const bytesRef = { v: traceBytes };
  evictLru(traceCache, bytesRef, bytes);
  traceBytes = bytesRef.v;
  traceCache.set(key, { key, at: Date.now(), bytes, trace });
  traceBytes += bytes;
}

export function dropSessionCaches(sessionId: number): void {
  const prefix = `${sessionId}:`;
  for (const k of [...tileCache.keys()]) if (k.startsWith(prefix)) {
    const e = tileCache.get(k)!;
    tileBytes -= e.bytes;
    tileCache.delete(k);
  }
  for (const k of [...kvCache.keys()]) if (k.includes(`:${sessionId}:`)) {
    const e = kvCache.get(k)!;
    kvBytes -= e.bytes;
    kvCache.delete(k);
  }
  for (const k of [...traceCache.keys()]) if (k.startsWith(prefix)) {
    const e = traceCache.get(k)!;
    traceBytes -= e.bytes;
    traceCache.delete(k);
  }
}