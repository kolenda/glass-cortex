import test from "node:test";
import assert from "node:assert/strict";
import { analyzeDifferences, describeHit, isSignFlip, linearPairCount } from "./differences.ts";
import { weightRoundTrip, physicalKvFromQuery, queryIndexForKv, attentionFlat, splitAttentionFlat, woHeadDim } from "./selectionAddress.ts";

test("readable difference names keep the technical address", () => {
  const hit = {
    metric: "contribution",
    groupKey: "c",
    address: "L2/s10/j=28/i=3",
    a: 1,
    b: 2,
    delta: 1,
    signFlip: false,
    target: { ownerId: "block/2/10", layer: 2, stage: 10, baseLod: 4, outputIndex: 28, termIndex: 3, flat: 1795 },
  };
  const text = describeHit(hit);
  assert.equal(text.title, "Block 2 · Wo[28,3]");
  assert.equal(text.tip, hit.address);
  const vocab = describeHit({
    ...hit,
    metric: "probability",
    address: "prob/378",
    token: "cat",
    target: { ...hit.target, layer: -1, stage: 19, outputIndex: 378, ownerId: "output/softmax" },
  });
  assert.match(vocab.title, /Token probability “cat”/);
});

test("linear catalogue has 259328 pairs", () => {
  assert.equal(linearPairCount(), 259_328);
});

test("address round-trips and KV heads", () => {
  assert.equal(weightRoundTrip(171, 63, 64), true);
  assert.equal(weightRoundTrip(63, 171, 172), true);
  assert.equal(weightRoundTrip(511, 63, 64), true);
  assert.equal(weightRoundTrip(28, 3, 64), true);
  const h2 = 2 * 8 + 3;
  const h3 = 3 * 8 + 3;
  assert.equal(physicalKvFromQuery(h2), 1 * 8 + 3);
  assert.equal(physicalKvFromQuery(h3), 1 * 8 + 3);
  assert.equal(physicalKvFromQuery(queryIndexForKv(31, 0)), 31);
  assert.equal(queryIndexForKv(1 * 8 + 3, 0), h2);
  assert.equal(queryIndexForKv(1 * 8 + 3, 1), h3);
  assert.deepEqual(woHeadDim(3), { h: 0, d: 3 });
  assert.equal(attentionFlat(2, 16, 15), 2 * 16 + 15);
  assert.deepEqual(splitAttentionFlat(attentionFlat(2, 11, 4), 11), { head: 2, t: 4 });
  assert.notEqual(physicalKvFromQuery(physicalKvFromQuery(h2)), physicalKvFromQuery(h2));
  assert.equal(physicalKvFromQuery(queryIndexForKv(physicalKvFromQuery(h2), 0)), physicalKvFromQuery(h2));
});

test("sign flip ignores zero and identical sign", () => {
  assert.equal(isSignFlip(-1, 2), true);
  assert.equal(isSignFlip(2, -1), true);
  assert.equal(isSignFlip(0, 1), false);
  assert.equal(isSignFlip(-0, 1), false);
  assert.equal(isSignFlip(-1, -2), false);
});

function snap(values, stage, layer) {
  return {
    sessionId: 1,
    position: 0,
    schemaVersion: 2,
    floatCount: values.length,
    values,
    descriptors: [{ stage, layer, head: -1, offsetFloats: 0, rows: values.length, cols: 1, rank: 1 }],
    timingMs: 0,
  };
}

test("A=A is empty and swap flips contribution sign", async () => {
  const a = snap(new Float32Array([1, -2]), 9, 2);
  const same = await analyzeDifferences({
    snapA: a,
    snapB: a,
    readWeight: () => new Float32Array([0.5, -0.25]),
    metrics: ["signFlip"],
    stage: 9,
    layer: 2,
  });
  assert.equal(same.hits.length, 0);
  const b = snap(new Float32Array([-1, 2]), 9, 2);
  const flips = await analyzeDifferences({
    snapA: a,
    snapB: b,
    readWeight: () => new Float32Array([1, 1]),
    metrics: ["signFlip"],
    stage: 9,
    layer: 2,
  });
  assert.equal(flips.hits.length, 2);
  const back = await analyzeDifferences({
    snapA: b,
    snapB: a,
    readWeight: () => new Float32Array([1, 1]),
    metrics: ["signFlip"],
    stage: 9,
    layer: 2,
  });
  assert.equal(back.hits[0].delta, -flips.hits.find((h) => h.address === back.hits[0].address).delta);
});

test("contribution filter j,i uses FP32 and does not invent delta W", async () => {
  const x = new Float32Array(64);
  x[3] = -0.125008896;
  const y = new Float32Array(64);
  y[3] = 0.0616286248;
  const w = 0.034370482;
  const readWeight = (_id, _layer, r0) => {
    const row = new Float32Array(64);
    if (r0 === 28) row[3] = w;
    return row;
  };
  const desc = (stage) => ({
    sessionId: 1,
    position: 15,
    schemaVersion: 2,
    floatCount: 64,
    values: stage === 9 ? x : new Float32Array(64),
    descriptors: [{ stage, layer: 2, head: -1, offsetFloats: 0, rows: 64, cols: 1, rank: 1 }],
    timingMs: 0,
  });
  const snapA = {
    ...desc(9),
    values: x,
    descriptors: [desc(9).descriptors[0]],
  };
  const snapB = { ...snapA, values: y };
  const report = await analyzeDifferences({
    snapA,
    snapB,
    readWeight,
    metrics: ["contribution"],
    layer: 2,
    stage: 10,
    filters: { row: 28, col: 3 },
    limit: 5,
  });
  assert.equal(report.hits.length, 1);
  const hit = report.hits[0];
  assert.equal(hit.target.flat, 28 * 64 + 3);
  assert.equal(hit.target.outputIndex, 28);
  assert.equal(hit.target.termIndex, 3);
  assert.ok(Math.abs(hit.a - -0.0042966162) < 1e-6);
  assert.ok(Math.abs(hit.b - 0.0021182057) < 1e-6);
});

test("relative score divides by the tensor denominator", async () => {
  const x = new Float32Array(64);
  x[0] = 1;
  const y = new Float32Array(64);
  y[0] = -1;
  const desc = [{ stage: 9, layer: 0, head: -1, offsetFloats: 0, rows: 64, cols: 1, rank: 1 }];
  const snapA = { sessionId: 1, position: 0, schemaVersion: 2, floatCount: 64, values: x, descriptors: desc, timingMs: 0 };
  const report = await analyzeDifferences({
    snapA,
    snapB: { ...snapA, values: y },
    readWeight: () => new Float32Array(64).fill(0.5),
    metrics: ["contribution"],
    layer: 0,
    stage: 10,
    filters: { relative: true, row: 0, col: 0 },
    limit: 1,
  });
  const hit = report.hits[0];
  assert.ok(hit.scale > 0);
  assert.ok(Math.abs(hit.score - Math.abs(hit.delta) / hit.scale) < 1e-9);
});

test("Next and Prev page a ranking longer than 50", async () => {
  const n = 80;
  const a = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) b[i] = i + 1;
  const desc = [{ stage: 17, layer: 2, head: -1, offsetFloats: 0, rows: n, cols: 1, rank: 1 }];
  const snapA = { sessionId: 1, position: 0, schemaVersion: 2, floatCount: n, values: a, descriptors: desc, timingMs: 0 };
  const snapB = { ...snapA, values: b };
  const args = {
    snapA,
    snapB,
    readWeight: () => new Float32Array(0),
    metrics: ["activation"],
    layer: 2,
    stage: 17,
    limit: 50,
  };
  const first = await analyzeDifferences(args);
  assert.equal(first.hits.length, 50);
  assert.equal(first.nextCursor, 50);
  assert.equal(first.hits[0].address, "L2/s17[79]");
  const second = await analyzeDifferences({ ...args, cursor: 50 });
  assert.equal(second.hits.length, 30);
  assert.equal(second.nextCursor, undefined);
  assert.equal(second.hits[0].address, "L2/s17[29]");
  assert.ok(!first.hits.some((hit) => hit.address === second.hits[0].address));
  const back = await analyzeDifferences({ ...args, cursor: 0 });
  assert.equal(back.hits[0].address, first.hits[0].address);
  assert.equal(back.hits[49].address, "L2/s17[30]");
  const fifty = new Float32Array(50);
  for (let i = 0; i < 50; i++) fifty[i] = i + 1;
  const exactDesc = [{ stage: 17, layer: 2, head: -1, offsetFloats: 0, rows: 50, cols: 1, rank: 1 }];
  const exact = await analyzeDifferences({
    ...args,
    snapA: { ...snapA, floatCount: 50, values: new Float32Array(50), descriptors: exactDesc },
    snapB: { ...snapB, floatCount: 50, values: fifty, descriptors: exactDesc },
  });
  assert.equal(exact.hits.length, 50);
  assert.equal(exact.nextCursor, undefined);
});
