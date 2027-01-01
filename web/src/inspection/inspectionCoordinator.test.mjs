import test from "node:test";
import assert from "node:assert/strict";
import { createTimelineController } from "../generation/timelineController.ts";
import { createInspectionCoordinator, frameIsConsistent } from "./inspectionCoordinator.ts";
import { fakeSnap } from "./snapshotFixture.mjs";
import { acknowledgeDraw } from "./inspectionTypes.ts";
import { sourceCacheKey } from "./sourceRef.ts";

function createClock() {
  let now = 0;
  const items = [];
  return {
    now: () => now,
    schedule(fn, ms) {
      const item = { at: now + ms, fn, dead: false };
      items.push(item);
      return () => {
        item.dead = true;
      };
    },
    advance(ms) {
      const target = now + ms;
      for (;;) {
        let next = null;
        for (const item of items) {
          if (item.dead || item.at > target) continue;
          if (!next || item.at < next.at) next = item;
        }
        if (!next) break;
        next.dead = true;
        now = next.at;
        next.fn();
      }
      now = target;
    },
  };
}


function harness(clock, options = {}) {
  const delay = options.delay ?? 0;
  const reverse = options.reverse === true;
  const previewBeforeAck = options.previewBeforeAck === true;
  const listeners = new Set();
  const posts = [];
  const delayed = [];
  let revision = 0;
  const generated = { A: 0, B: 0 };
  const started = new Set();
  const promptLen = { A: options.promptA ?? 1, B: options.promptB ?? 1 };
  let inflightReads = 0;
  let maxInflight = 0;
  const cache = new Map();

  function emit(msg) {
    for (const fn of [...listeners]) fn(msg);
  }
  function later(fn) {
    if (delay <= 0) fn();
    else delayed.push({ at: clock.now() + delay, fn });
  }
  function flushDelay() {
    delayed.sort((a, b) => a.at - b.at);
    while (delayed.length && delayed[0].at <= clock.now()) delayed.shift().fn();
  }

  function branch(side) {
    const n = promptLen[side] + generated[side];
    const nodeIds = Array.from({ length: n }, (_, i) => `${side}${i}`);
    return {
      side,
      branchId: side === "A" ? "bA" : "bB",
      tipId: nodeIds[n - 1],
      rngAfterHex: "0000000000000001",
      promptLength: promptLen[side],
      tokenCount: n,
      tokenIds: Array.from({ length: n }, (_, i) => i + 1),
      nodeIds,
      labels: nodeIds,
      termination: options.eosA && side === "A" && generated.A >= 1 ? { reason: "eos", atNodeId: nodeIds[n - 1], separatorTokenId: 1, rngAfterHex: "0000000000000001" } : null,
    };
  }

  function respond(msg) {
    posts.push(msg);
    if (msg.type === "genStart") {
      started.add(msg.side);
      later(() =>
        emit({
          type: "genAck",
          command: "genStart",
          runId: msg.runId,
          requestId: msg.requestId,
          mode: "paused",
          revision: 0,
          branch: branch(msg.side),
        }),
      );
      return;
    }
    if (msg.type === "genStep") {
      later(() => {
        const order = reverse ? ["B", "A"] : ["A", "B"];
        for (const side of order) {
          if (!started.has(side)) continue;
          generated[side] += 1;
          revision += 1;
          emit({
            type: "genDelta",
            kind: "token",
            side,
            runId: msg.runId,
            requestId: msg.requestId,
            revision,
            tokenId: 10 + generated[side],
            nodeId: `${side}${promptLen[side] + generated[side] - 1}`,
            position: promptLen[side] + generated[side] - 1,
            label: "t",
            branchId: side === "A" ? "bA" : "bB",
            rngAfterHex: "aa",
          });
        }
        emit({ type: "genAck", command: "genStep", runId: msg.runId, requestId: msg.requestId, mode: "paused", revision });
      });
      return;
    }
    if (msg.type === "genCancel") {
      later(() => emit({ type: "genAck", command: "genCancel", runId: msg.runId, requestId: msg.requestId, mode: "idle", revision: 0 }));
      return;
    }
    if (msg.type === "genSync") {
      later(() =>
        emit({
          type: "genAck",
          command: "genSync",
          runId: msg.runId,
          requestId: msg.requestId,
          mode: "paused",
          revision,
          branches: [...started].map((side) => branch(side)),
        }),
      );
      return;
    }
    if (msg.type === "resolveInspection") {
      inflightReads += 1;
      maxInflight = Math.max(maxInflight, inflightReads);
      const source = msg.source;
      const key = sourceCacheKey(source);
      const hit = cache.get(key);
      const deliver = () => {
        inflightReads -= 1;
        const snap = hit ?? fakeSnap(source.kind === "compare" ? source.sessionId : 50 + (source.side === "A" ? 0 : 1), source.p, source.p + (source.side === "B" ? 100 : 0));
        cache.set(key, snap);
        emit({
          type: "resolveInspection",
          requestId: msg.requestId,
          runId: msg.runId,
          ok: true,
          source,
          snapshot: snap,
          session: { sessionId: snap.sessionId, schemaVersion: 2, ids: [1], tokenLabels: ["x"], nLayers: 5, dim: 64, nHeads: 8, seqLen: 512 },
          logits: new Float32Array(512),
          top5: [],
          cacheHit: !!hit,
        });
      };
      later(deliver);
      return;
    }
    if (msg.type === "inspectOperation") {
      inflightReads += 1;
      maxInflight = Math.max(maxInflight, inflightReads);
      later(() => {
        inflightReads -= 1;
        emit({
          type: "inspectOperation",
          requestId: msg.requestId,
          runId: msg.runId,
          revision: msg.revision,
          ok: true,
          source: msg.source,
          operator: msg.operator,
          trace: {
            resultRef: { layer: msg.layer, stage: msg.stage, index: msg.outputIndex },
            resultValue: msg.position ?? msg.outputIndex,
            captured: msg.position ?? msg.outputIndex,
            terms: [msg.position ?? 0],
            prefixes: [0, msg.position ?? 0],
            operands: [],
            steps: [],
          },
        });
      });
    }
  }

  const transport = {
    posts,
    post(msg) {
      respond(msg);
    },
    subscribe(fn) {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    now: () => clock.now(),
    schedule: (fn, ms) => clock.schedule(fn, ms),
  };

  return {
    transport,
    posts,
    flushDelay,
    get maxInflight() {
      return maxInflight;
    },
    cache,
  };
}

function boot(clock, options = {}) {
  const box = harness(clock, options);
  const timeline = createTimelineController(box.transport, { vocabSize: 512 });
  const coord = createInspectionCoordinator({ transport: box.transport, timeline });
  return { box, timeline, coord };
}

function assertAllConsistent(coord) {
  const frames = coord.publishedFrames();
  assert.ok(frames.length, "no publication sampled");
  for (const frame of frames) {
    assert.equal(frameIsConsistent(frame), true);
    for (const side of ["A", "B"]) {
      const expected = frame.target[side].source;
      const slot = frame[side];
      if (!expected) {
        assert.ok(!slot.snapshot);
        continue;
      }
      assert.equal(expected.side, side);
      assert.deepEqual(slot.source, expected);
      assert.equal(slot.snapshot.position, expected.p);
      if (expected.kind === "generate") {
        assert.equal(expected.branchId, "b" + side);
        assert.equal(slot.snapshot.sessionId, side === "A" ? 50 : 51);
        assert.equal(slot.snapshot.values[0], expected.p + (side === "A" ? 0 : 100));
      } else assert.equal(slot.snapshot.sessionId, expected.sessionId);
    }
  }
  return frames;
}

test("round barrier hides partial A/B until genStep ack", () => {
  const clock = createClock();
  const { timeline, box } = boot(clock);
  timeline.dispatch({ type: "editDraft", patch: { promptA: "dog", promptB: "cat", sides: "AB", temperature: 0, topK: 0, topP: 1, seedHex: "1", maxNewTokens: 4 } });
  timeline.dispatch({ type: "generate" });
  clock.advance(0);
  box.flushDelay();
  const afterStart = timeline.getSnapshot();
  assert.equal(afterStart.sides.A != null && afterStart.sides.B != null, true);
  const k0 = afterStart.K;
  timeline.dispatch({ type: "play" });
  clock.advance(250);
  box.flushDelay();
  assert.ok(timeline.getSnapshot().K >= k0);
});

test("coordinator publishes consistent frames under delay and reverse A/B", () => {
  const clock = createClock();
  const { timeline, coord, box } = boot(clock, { delay: 50, reverse: true });
  timeline.dispatch({ type: "editDraft", patch: { promptA: "dog", promptB: "cat", sides: "AB", temperature: 0, topK: 0, topP: 1, seedHex: "1", maxNewTokens: 3 } });
  coord.setMode("generate");
  timeline.dispatch({ type: "generate" });
  for (let t = 0; t < 40; t++) {
    clock.advance(50);
    box.flushDelay();
  }
  const frames = assertAllConsistent(coord);
  assert.ok(frames.length >= 1);
  const stats = coord.getStats();
  assert.equal(stats.inconsistent, 0);
  coord.dispose();
  timeline.dispose();
});

test("coordinator publishes ready pairs behind Play cursor when replies are delayed", () => {
  const clock = createClock();
  const { timeline, coord, box } = boot(clock, { delay: 100, reverse: true });
  timeline.dispatch({ type: "editDraft", patch: { promptA: "dog", promptB: "cat", sides: "AB", temperature: 0, topK: 0, topP: 1, seedHex: "1", maxNewTokens: 8 } });
  coord.setMode("generate");
  timeline.dispatch({ type: "generate" });
  clock.advance(0);
  box.flushDelay();
  timeline.dispatch({ type: "play" });
  for (let t = 0; t < 12; t++) {
    clock.advance(50);
    box.flushDelay();
  }
  const readyKs = coord
    .publishedFrames()
    .filter((frame) => frame.A.status === "ready" && frame.B.status === "ready")
    .map((frame) => frame.lag.displayedK ?? frame.target.k);
  assert.ok(readyKs.some((k) => k > 0), "ready snapshot data should advance during delayed Play");
  const displayed = coord.store.getSnapshot().displayed;
  assert.ok(displayed);
  assert.ok((displayed.lag.displayedK ?? 0) > 0 || displayed.A.status === "held");
  assertAllConsistent(coord);
  assert.equal(coord.getStats().inconsistent, 0);
  coord.dispose();
  timeline.dispose();
});

test("run restart still issues resolveInspection for B when frame slot is briefly missing", () => {
  const clock = createClock();
  const listeners = new Set();
  const posts = [];
  let run = 1;
  let publishFrame;
  const source = (side, position) => ({
    kind: "generate",
    model: "stories260K",
    schemaVersion: 2,
    runId: run,
    side,
    branchId: side === "A" ? "bA" : "bB",
    nodeId: `${side}${position}`,
    p: position,
  });
  const slot = (side, position) => ({
    address: { runId: run, side, branchId: side === "A" ? "bA" : "bB", nodeId: `${side}${position}` },
    position,
    status: "ready",
  });
  const timeline = {
    getSnapshot: () => ({
      runId: run,
      k: 0,
      playback: "paused",
      activeConfig: { sides: "AB" },
      sides: {
        A: {
          promptLength: 1,
          status: "live",
          chips: [{ position: 0, address: { runId: run, side: "A", branchId: "bA", nodeId: "A0" } }],
        },
        B: {
          promptLength: 1,
          status: "live",
          chips: [{ position: 0, address: { runId: run, side: "B", branchId: "bB", nodeId: "B0" } }],
        },
      },
    }),
    subscribeFrame(fn) {
      publishFrame = fn;
      return () => {};
    },
  };
  const transport = {
    post(msg) {
      posts.push(msg);
    },
    subscribe(fn) {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    now: () => clock.now(),
    schedule: (fn, ms) => clock.schedule(fn, ms),
  };
  function respond(msg) {
    const snap = fakeSnap(
      msg.source.side === "A" ? 50 : 51,
      msg.source.p,
      msg.source.side === "A" ? msg.source.p : msg.source.p + 100,
    );
    snap.position = msg.source.p;
    for (const fn of listeners) {
      fn({
        type: "resolveInspection",
        requestId: msg.requestId,
        runId: msg.runId,
        ok: true,
        revision: msg.requestId,
        source: msg.source,
        snapshot: snap,
        session: { sessionId: snap.sessionId, ids: [1], tokenLabels: ["t"], schemaVersion: 2, nLayers: 5, dim: 64, nHeads: 8, seqLen: 512 },
      });
    }
  }
  const coord = createInspectionCoordinator({ transport, timeline });
  coord.setMode("generate");
  publishFrame({ runId: 1, k: 0, cursorVersion: 1, A: slot("A", 0), B: slot("B", 0) });
  for (const msg of [...posts]) respond(msg);
  posts.length = 0;
  run = 2;
  publishFrame({ runId: 2, k: 0, cursorVersion: 1, A: slot("A", 0), B: null });
  clock.advance(0);
  const requestedSides = posts.filter((m) => m.type === "resolveInspection").map((m) => m.source.side).sort();
  assert.deepEqual(requestedSides, ["A", "B"]);
  for (const msg of posts) respond(msg);
  clock.advance(0);
  const displayed = coord.store.getSnapshot().displayed;
  assert.ok(displayed);
  assert.equal(displayed.A.status, "ready");
  assert.equal(displayed.B.status, "ready");
  assert.equal(displayed.A.source?.runId, 2);
  assert.equal(displayed.B.source?.runId, 2);
  assertAllConsistent(coord);
  coord.dispose();
});

test("100 slider moves keep last manual choice and bounded queue", () => {
  const clock = createClock();
  const { timeline, coord, box } = boot(clock, { delay: 10 });
  timeline.dispatch({ type: "editDraft", patch: { promptA: "dog", promptB: "cat", sides: "AB", temperature: 0, topK: 0, topP: 1, seedHex: "1", maxNewTokens: 6 } });
  coord.setMode("generate");
  timeline.dispatch({ type: "generate" });
  for (let t = 0; t < 30; t++) {
    clock.advance(20);
    box.flushDelay();
  }
  timeline.dispatch({ type: "pause" });
  coord.noteManualTime();
  timeline.dispatch({ type: "beginScrub" });
  for (let i = 0; i < 100; i++) {
    const K = timeline.getSnapshot().K;
    timeline.dispatch({ type: "updateScrub", k: i % (K + 1) });
    clock.advance(5);
    box.flushDelay();
  }
  timeline.dispatch({ type: "endScrub" });
  coord.noteManualTime();
  clock.advance(200);
  box.flushDelay();
  const frames = assertAllConsistent(coord);
  const last = frames[frames.length - 1];
  assert.equal(last.target.k, timeline.getSnapshot().k);
  assert.ok(coord.getStats().maxQueue <= 4);
  coord.dispose();
  timeline.dispose();
});

test("detail change does not require a new snapshot identity", () => {
  const clock = createClock();
  const { timeline, coord, box } = boot(clock);
  timeline.dispatch({ type: "editDraft", patch: { promptA: "dog", promptB: "", sides: "A", temperature: 0, topK: 0, topP: 1, seedHex: "1", maxNewTokens: 2 } });
  coord.setMode("generate");
  timeline.dispatch({ type: "generate" });
  clock.advance(500);
  box.flushDelay();
  const before = coord.store.getSnapshot().displayed;
  coord.setDetail({ layer: 2, stage: 10, outputIndex: 28, lod: 4 });
  clock.advance(50);
  box.flushDelay();
  const after = coord.store.getSnapshot().displayed;
  assert.ok(after);
  assert.ok(before?.A.snapshot && after.A.snapshot);
  assert.equal(after.A.snapshot.position, before.A.snapshot.position);
  assert.equal(after.detail.address.outputIndex, 28);
  assertAllConsistent(coord);
  coord.dispose();
  timeline.dispose();
});

test("LOD4 traces refresh when the generate cursor changes", () => {
  const clock = createClock();
  const { timeline, coord, box } = boot(clock);
  timeline.dispatch({ type: "editDraft", patch: { promptA: "dog", promptB: "cat", sides: "AB", temperature: 0, topK: 0, topP: 1, seedHex: "1", maxNewTokens: 4 } });
  coord.setMode("generate");
  timeline.dispatch({ type: "generate" });
  clock.advance(800);
  box.flushDelay();
  coord.setDetail({ layer: 2, stage: 10, outputIndex: 28, lod: 4 });
  clock.advance(80);
  box.flushDelay();
  const first = coord.store.getSnapshot().displayed;
  assert.ok(first?.detail.traceA);
  const firstP = first.A.snapshot?.position;
  const firstTrace = first.detail.traceA.resultValue;
  timeline.dispatch({ type: "pause" });
  clock.advance(50);
  timeline.dispatch({ type: "previous" });
  clock.advance(200);
  box.flushDelay();
  const second = coord.store.getSnapshot().displayed;
  assert.ok(second?.A.snapshot);
  assert.notEqual(second.A.snapshot.position, firstP);
  assert.equal(second.detail.status, "ready");
  assert.equal(second.detail.traceA.resultValue, second.A.snapshot.position);
  assert.notEqual(second.detail.traceA.resultValue, firstTrace);
  assert.equal(second.detail.traceB.resultValue, second.B.snapshot.position);
  assertAllConsistent(coord);
  coord.dispose();
  timeline.dispose();
});

test("A without B disables delta and B slot", () => {
  const clock = createClock();
  const { timeline, coord, box } = boot(clock);
  timeline.dispatch({ type: "editDraft", patch: { promptA: "dog", promptB: "", sides: "A", temperature: 0, topK: 0, topP: 1, seedHex: "1", maxNewTokens: 2 } });
  coord.setMode("generate");
  timeline.dispatch({ type: "generate" });
  clock.advance(800);
  box.flushDelay();
  const frame = coord.store.getSnapshot().displayed;
  assert.ok(frame);
  assert.equal(frame.B.status, "absent");
  assert.equal(frame.deltaAvailable, false);
  assertAllConsistent(coord);
  coord.dispose();
  timeline.dispose();
});

test("compare positions before BOS are missing", () => {
  const clock = createClock();
  const box = harness(clock);
  const coord = createInspectionCoordinator({ transport: box.transport });
  coord.setCompare({
    runId: 3,
    sessionIdA: 1,
    sessionIdB: 2,
    positionA: 2,
    positionB: 2,
    snapshotA: fakeSnap(1, 2, 1),
    snapshotB: fakeSnap(2, 2, 2),
    idsA: [1, 2, 3],
    idsB: [1, 2, 3],
    labelsA: ["a", "b", "c"],
    labelsB: ["a", "b", "c"],
  });
  clock.advance(0);
  box.flushDelay();
  coord.setComparePositions(-1, 2);
  clock.advance(20);
  box.flushDelay();
  const frame = coord.store.getSnapshot().displayed;
  assert.ok(frame);
  assert.equal(frame.A.status === "missing" || frame.target.A.status === "missing", true);
  assertAllConsistent(coord);
  coord.dispose();
});

test("delayed responses 0 10 50 100 250 keep zero mixed frames", () => {
  for (const delay of [0, 10, 50, 100, 250]) {
    const clock = createClock();
    const { timeline, coord, box } = boot(clock, { delay });
    timeline.dispatch({ type: "editDraft", patch: { promptA: "dog", promptB: "cat", sides: "AB", temperature: 0, topK: 0, topP: 1, seedHex: "1", maxNewTokens: 2 } });
    coord.setMode("generate");
    timeline.dispatch({ type: "generate" });
    for (let t = 0; t < 20; t++) {
      clock.advance(Math.max(20, delay));
      box.flushDelay();
    }
    assert.equal(coord.getStats().inconsistent, 0);
    assertAllConsistent(coord);
    coord.dispose();
    timeline.dispose();
  }
});

test("seeded random event sequences keep published frames consistent", () => {
  const clock = createClock();
  const { timeline, coord, box } = boot(clock, { delay: 10 });
  timeline.dispatch({ type: "editDraft", patch: { promptA: "dog", promptB: "cat", sides: "AB", temperature: 0, topK: 0, topP: 1, seedHex: "1", maxNewTokens: 5 } });
  coord.setMode("generate");
  timeline.dispatch({ type: "generate" });
  let seed = 7;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
  for (let i = 0; i < 80; i++) {
    const n = rand();
    if (n < 0.2) timeline.dispatch({ type: "pause" });
    else if (n < 0.4) timeline.dispatch({ type: "play" });
    else if (n < 0.55) timeline.dispatch({ type: "previous" });
    else if (n < 0.7) timeline.dispatch({ type: "next" });
    else if (n < 0.8) coord.setDetail({ layer: 2, stage: 10, outputIndex: Math.floor(rand() * 8), lod: 4 });
    else coord.noteManualTime();
    clock.advance(30);
    box.flushDelay();
    if (coord.publishedFrames().length) assertAllConsistent(coord);
  }
  assertAllConsistent(coord);
  assert.equal(coord.getStats().inconsistent, 0);
  coord.dispose();
  timeline.dispose();
});

test("draw acknowledgement cannot present an obsolete pair", () => {
  const ready = { frameId: 7 }, presented = { frameId: 5 };
  const state = { requested: { k: 9 }, ready, presented };
  assert.equal(acknowledgeDraw(state, 6), state);
  assert.equal(acknowledgeDraw(state, 7).presented, ready);
  assert.equal(state.presented, presented);
});

test("held presentation uses visible k and latest request", async () => {
  const { presentationState } = await import('./presentationState.ts');
  const frame = { target:{k:8}, lag:{displayedK:5, requestedK:8, delayed:true, label:'old'} };
  const state = presentationState({requested:{k:9}, displayed:frame, pending:true, error:null, computeBlocked:true}, frame);
  assert.equal(state.displayed.lag.displayedK, 5);
  assert.equal(state.displayed.lag.requestedK, 9);
  assert.equal(state.displayed.lag.label, null);
  const ready = {...frame, target:{k:9}, lag:{displayedK:9, requestedK:9, delayed:false, label:null}};
  assert.equal(presentationState(state,ready).displayed.lag.displayedK, 9);
});
