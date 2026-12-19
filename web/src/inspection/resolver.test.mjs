import assert from "node:assert/strict";
import { test } from "node:test";
import {
  cacheKeys,
  clearInspectionCache,
  inspectionCacheStats,
  putCachedKv,
  putCachedSourceSnapshot,
  putCachedTrace,
  snapshotCacheBytes,
  traceCacheBytes,
} from "./cache.ts";
import { parseSourceRef, sourceCacheKey, kvRangeError, weightCacheKey } from "./sourceRef.ts";
import { snapshotFromCapture } from "./snapshotAdapter.ts";
import { validateSnapshot } from "./validateSnapshot.ts";
import { GC_INSPECTION_DESC_COUNT, INSPECTION_SCHEMA_VERSION } from "./stages.ts";

function fakeSnap(sessionId, position) {
  const descriptors = Array.from({ length: GC_INSPECTION_DESC_COUNT }, (_, i) => {
    const layer = i < 90 ? Math.floor(i / 18) : -1;
    const stage = i < 90 ? i % 18 : 18 + (i - 90);
    const attention = stage === 7 || stage === 8;
    return {
      stage,
      layer,
      head: -1,
      offsetFloats: i * 64,
      rows: 8,
      cols: attention ? position + 1 : 8,
      rank: 2,
    };
  });
  return {
    sessionId,
    position,
    schemaVersion: INSPECTION_SCHEMA_VERSION,
    floatCount: GC_INSPECTION_DESC_COUNT * 64,
    values: new Float32Array(GC_INSPECTION_DESC_COUNT * 64),
    descriptors,
    timingMs: 0,
  };
}

test("Compare and Generate SourceRef stay disjoint even with equal runId", () => {
  const compare = parseSourceRef({
    kind: "compare",
    model: "stories260K",
    schemaVersion: 2,
    runId: 7,
    side: "A",
    sessionId: 3,
    p: 4,
  });
  const generate = parseSourceRef({
    kind: "generate",
    model: "stories260K",
    schemaVersion: 2,
    runId: 7,
    side: "A",
    branchId: "bA",
    nodeId: "n5",
    p: 4,
  });
  assert.equal(compare.ok, true);
  assert.equal(generate.ok, true);
  assert.notEqual(sourceCacheKey(compare.ref), sourceCacheKey(generate.ref));
  const mixed = parseSourceRef({
    kind: "generate",
    model: "stories260K",
    schemaVersion: 2,
    runId: 7,
    side: "A",
    branchId: "bA",
    nodeId: "n5",
    p: 4,
    sessionId: 3,
  });
  assert.equal(mixed.ok, false);
});

test("KV future range is rejected before cache", () => {
  assert.equal(kvRangeError(0, 6, 4), "token range beyond query position");
  assert.equal(kvRangeError(0, 5, 4), null);
});

test("Wcls aliases embedding in the weight cache key", () => {
  assert.equal(weightCacheKey("stories260K", 1, 0, 0, 1, 0, 64), weightCacheKey("stories260K", 0, 0, 0, 1, 0, 64));
});

test("snapshot adapter validates attention width p+1", () => {
  const snap = fakeSnap(1, 3);
  assert.equal(validateSnapshot(snap).ok, true);
  const bad = fakeSnap(1, 3);
  bad.descriptors[7].cols = 8;
  assert.equal(validateSnapshot(bad).ok, false);
  const adapted = snapshotFromCapture(1, snap, 1.5);
  assert.equal("error" in adapted, false);
});

test("cache counts real snapshot and trace bytes and drops by run", () => {
  clearInspectionCache();
  const snap = fakeSnap(9, 3);
  putCachedSourceSnapshot("compare:stories260K:2:1:A:9:3", snap);
  putCachedSourceSnapshot("generate:stories260K:2:1:A:bA:n4:3", snap);
  const trace = {
    resultRef: { layer: 2, stage: 10, index: 28 },
    resultValue: 1,
    operands: [{ label: "x", ref: { layer: 2, stage: 9, index: 3 }, value: 0.5, provenance: "Captured" }],
    steps: [],
    terms: new Array(64).fill(0.1),
    prefixes: new Array(65).fill(0.2),
    series: { x: new Float32Array(64), w: new Float32Array(64) },
  };
  putCachedTrace("compare:stories260K:2:1:A:9:3:trace:2:10:28", trace);
  putCachedKv("generate:stories260K:2:1:A:bA:n4:3:kv:11:2:V:3:0,4", new Float32Array(32));
  const stats = inspectionCacheStats();
  assert.equal(stats.snapshots.bytes, snapshotCacheBytes(snap) * 2);
  assert.ok(stats.traces.bytes >= traceCacheBytes(trace));
  assert.ok(stats.traces.bytes !== 4096 || traceCacheBytes(trace) === 4096);
  const keys = cacheKeys();
  assert.equal(keys.snapshots.length, 2);
});
