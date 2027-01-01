import test from "node:test";
import assert from "node:assert/strict";
import { analyzeDifferences, describeHit, isSignFlip, linearPairCount, navigationForHit } from "./differences.ts";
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

test("attention ranking uses each side stride and only common t", async () => {
  const wA = 3;
  const wB = 5;
  const valuesA = new Float32Array(8 * wA);
  const valuesB = new Float32Array(8 * wB);
  valuesA[7 * wA + 2] = 0.9;
  valuesB[7 * wB + 2] = 0.1;
  valuesB[7 * wB + 4] = 0.8;
  const snapA = {
    sessionId: 1,
    position: 2,
    schemaVersion: 2,
    floatCount: valuesA.length,
    values: valuesA,
    descriptors: [{ stage: 8, layer: 2, head: -1, offsetFloats: 0, rows: 8, cols: wA, rank: 2 }],
    timingMs: 0,
  };
  const snapB = {
    ...snapA,
    position: 4,
    floatCount: valuesB.length,
    values: valuesB,
    descriptors: [{ stage: 8, layer: 2, head: -1, offsetFloats: 0, rows: 8, cols: wB, rank: 2 }],
  };
  const report = await analyzeDifferences({
    snapA,
    snapB,
    readWeight: () => new Float32Array(0),
    metrics: ["attention"],
    layer: 2,
    limit: 5,
  });
  const hit = report.hits.find((h) => h.target.head === 7 && h.target.t === 2);
  assert.ok(hit);
  assert.equal(hit.a, Math.fround(0.9));
  assert.equal(hit.b, Math.fround(0.1));
  assert.ok(!report.hits.some((h) => h.target.t === 4));
});

test("sign-flip logit is not labeled as output projection W[j,i]", async () => {
  const a = new Float32Array(512);
  const b = new Float32Array(512);
  a[378] = 1.25;
  b[378] = -2.5;
  const desc = [{ stage: 19, layer: -1, head: -1, offsetFloats: 0, rows: 512, cols: 1, rank: 1 }];
  const snapA = { sessionId: 1, position: 14, schemaVersion: 2, floatCount: 512, values: a, descriptors: desc, timingMs: 0 };
  const snapB = { ...snapA, values: b };
  const report = await analyzeDifferences({
    snapA,
    snapB,
    readWeight: () => new Float32Array(0),
    metrics: ["signFlip"],
    limit: 5,
  });
  const hit = report.hits.find((h) => h.target.outputIndex === 378 || h.target.flat === 378);
  assert.ok(hit, "missing logit 378 sign flip");
  assert.equal(hit.target.stage, 19);
  assert.equal(hit.target.layer, -1);
  assert.equal(hit.target.ownerId, "output/logits");
  assert.equal(hit.target.outputIndex, 378);
  assert.equal(hit.target.termIndex, undefined);
  const text = describeHit(hit);
  assert.match(text.title, /Logit/);
  assert.match(text.title, /378/);
  assert.doesNotMatch(text.title, /W\[378,\s*378\]/);
  assert.doesNotMatch(text.title, /Output projection/);
});

test("sign-flip score label includes head and token", async () => {
  const w = 15;
  const valuesA = new Float32Array(8 * w);
  const valuesB = new Float32Array(8 * w);
  valuesA[6 * w + 7] = 1.01;
  valuesB[6 * w + 7] = -11.98;
  const desc = [{ stage: 7, layer: 1, head: -1, offsetFloats: 0, rows: 8, cols: w, rank: 2 }];
  const snapA = { sessionId: 1, position: 14, schemaVersion: 2, floatCount: valuesA.length, values: valuesA, descriptors: desc, timingMs: 0 };
  const snapB = { ...snapA, values: valuesB };
  const report = await analyzeDifferences({
    snapA,
    snapB,
    readWeight: () => new Float32Array(0),
    metrics: ["signFlip"],
    layer: 1,
    limit: 5,
  });
  const hit = report.hits.find((h) => h.target.head === 6 && h.target.t === 7);
  assert.ok(hit, "missing L1 H6 t7 score flip");
  const text = describeHit(hit);
  assert.match(text.title, /H6/);
  assert.match(text.title, /t7|t=7/);
  assert.doesNotMatch(text.title, /Scores\[7\]$/);
});

test("contribution addresses stay inside the weight shape", async () => {
  const xA = new Float32Array(64);
  const xB = new Float32Array(64);
  xA[3] = 0.5;
  xB[3] = -0.25;
  const descX = [{ stage: 18, layer: -1, head: -1, offsetFloats: 0, rows: 64, cols: 1, rank: 1 }];
  const logitsA = new Float32Array(512);
  const logitsB = new Float32Array(512);
  const snapA = {
    sessionId: 1,
    position: 0,
    schemaVersion: 2,
    floatCount: 64,
    values: xA,
    descriptors: descX,
    timingMs: 0,
  };
  const snapB = { ...snapA, values: xB };
  void logitsA;
  void logitsB;
  const report = await analyzeDifferences({
    snapA,
    snapB,
    readWeight: (_id, _layer, r0) => {
      const row = new Float32Array(64);
      if (r0 === 378) row[3] = 0.2;
      return row;
    },
    metrics: ["contribution"],
    layer: -1,
    stage: 19,
    filters: { row: 378, col: 3 },
    limit: 5,
  });
  assert.equal(report.hits.length, 1);
  const hit = report.hits[0];
  assert.equal(hit.metric, "contribution");
  assert.equal(hit.target.outputIndex, 378);
  assert.equal(hit.target.termIndex, 3);
  assert.ok(hit.target.outputIndex < 512);
  assert.ok(hit.target.termIndex < 64);
  const text = describeHit(hit);
  assert.match(text.title, /W\[378,3\]/);
  assert.doesNotMatch(text.title, /W\[378,378\]/);
});

test("describeHit distinguishes activation, score, logit and contribution", () => {
  const score = describeHit({
    metric: "signFlip",
    groupKey: "act:1:7",
    address: "L1/s7/h=6/t=7",
    a: 1,
    b: -1,
    delta: -2,
    signFlip: true,
    target: { ownerId: "block/1/7", layer: 1, stage: 7, baseLod: 3, head: 6, t: 7, flat: 6 * 15 + 7 },
  });
  assert.match(score.title, /Scores/);
  assert.match(score.title, /H6/);
  const logit = describeHit({
    metric: "signFlip",
    groupKey: "act:-1:19",
    address: "logit/378",
    a: 1,
    b: -1,
    delta: -2,
    signFlip: true,
    target: { ownerId: "output/logits", layer: -1, stage: 19, baseLod: 3, outputIndex: 378, flat: 378 },
  });
  assert.match(logit.title, /Logit/);
  assert.doesNotMatch(logit.title, /W\[/);
  const nav = navigationForHit({
    metric: "signFlip",
    groupKey: "act:-1:19",
    address: "logit/378",
    a: 1,
    b: -1,
    delta: -2,
    signFlip: true,
    target: { ownerId: "output/logits", layer: -1, stage: 19, baseLod: 3, outputIndex: 378, flat: 378 },
  });
  assert.equal(nav.ownerId, "output/logits");
  assert.equal(nav.operation?.outputIndex, 378);
  assert.equal(nav.operation?.termIndex, undefined);
  const scoreNav = navigationForHit({
    metric: "signFlip",
    groupKey: "act:1:7",
    address: "L1/s7/h=6/t=7",
    a: 1,
    b: -1,
    delta: -2,
    signFlip: true,
    target: { ownerId: "block/1/7", layer: 1, stage: 7, baseLod: 3, head: 6, t: 7, flat: 6 * 15 + 7 },
  });
  assert.equal(scoreNav.ownerId, "block/1/7");
  assert.equal(scoreNav.head, 6);
  assert.equal(scoreNav.layer, 1);
  assert.equal(scoreNav.operation?.outputIndex, 6 * 15 + 7);
});



const desc=(stage, offset)=>({stage,layer:2,head:-1,offsetFloats:offset,rows:64,cols:1});
const a={values:new Float32Array(128).fill(1),descriptors:[desc(1,0),desc(9,64)]};
const b={...a,values:new Float32Array(128).fill(2)};
const readWeight=(_id,_layer,_r0,_r1,c0,c1)=>new Float32Array(c1-c0).fill(1);
test("consumer filter selects only operators of the source layer",async()=>{
 for(const [stage,expected] of [[9,[10]],[1,[2,3,4]]]){
  const r=await analyzeDifferences({snapA:a,snapB:b,readWeight,metrics:["contribution"],consumerOf:{layer:2,stage},filters:{col:1},limit:500});
  assert.deepEqual([...new Set(r.hits.map(h=>h.target.stage))].sort((a,b)=>a-b),expected);
  assert.ok(r.hits.every(h=>h.target.layer===2&&h.target.termIndex===1));
 }
});
test("relative ranking uses complete group and exact row",async()=>{
 const x={values:new Float32Array([0,100,0,0]),descriptors:[{stage:1,layer:2,head:-1,offsetFloats:0,rows:2,cols:1},{stage:9,layer:2,head:-1,offsetFloats:2,rows:2,cols:1}]};
 const y={...x,values:new Float32Array([10,100,2,0])};
 const r=await analyzeDifferences({snapA:x,snapB:y,readWeight,metrics:["activation"],filters:{relative:true},limit:1});
 assert.equal(r.hits[0].address,"L2/s9[0]");
 const c=await analyzeDifferences({snapA:a,snapB:b,readWeight,metrics:["contribution"],layer:2,stage:10,filters:{relative:true,row:1,col:3}});
 assert.deepEqual(c.hits.map(h=>h.address),["L2/s10/j=1/i=3"]);
});

test("activation and sign flip filter the exact vector index including zero", async () => {
  const a = snap(new Float32Array([1, 2, 3, 4]), 9, 2);
  const b = snap(new Float32Array([-1, -2, -3, -4]), 9, 2);
  for (const metric of ["activation", "signFlip"]) for (const index of [0, 3]) {
    const report = await analyzeDifferences({snapA:a, snapB:b, readWeight:()=>null, metrics:[metric], layer:2, stage:9, filters:{col:index, relative:true}});
    assert.deepEqual(report.hits.map(hit => hit.target.outputIndex), [index]);
  }
});

test("logit and probability filter exact output index", async () => {
 const a=snap(new Float32Array([1,2,3]),19,-1), b=snap(new Float32Array([3,1,2]),19,-1);
 for(const metric of ['logit','probability']) {
  const r=await analyzeDifferences({snapA:a,snapB:b,readWeight:()=>new Float32Array(),metrics:[metric],filters:{col:1}});
  assert.ok(r.hits.length); assert.ok(r.hits.every(h=>h.target.outputIndex===1));
 }
});

test("attention and score filter token index without narrowing RMS group", async () => {
 for (const [metric,stage] of [['attention',8],['score',7]]) {
  const a={values:new Float32Array(24).fill(1), descriptors:[{stage,layer:0,head:-1,offsetFloats:0,rows:8,cols:3}]};
  const b={...a,values:new Float32Array(24).fill(2)};
  const r=await analyzeDifferences({snapA:a,snapB:b,readWeight:()=>new Float32Array(),metrics:[metric],filters:{row:1,relative:true}});
  assert.ok(r.hits.length); assert.ok(r.hits.every(h=>h.target.t===1));
  assert.ok(r.hits.every(h=>Math.abs(h.scale-Math.sqrt(2.5))<1e-6));
 }
});
