import test from "node:test";
import assert from "node:assert/strict";
import { createTimelineController } from "./timelineController.ts";
import { DEFAULT_DRAFT } from "./timelineTypes.ts";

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

function harness(clock, { maxNew = 64, delaySteps = 0 } = {}) {
  const posts = [];
  const listeners = new Set();
  let seeks = 0;
  let steps = 0;
  let inflight = 0;
  let revision = 0;
  let generated = { A: 0, B: 0 };
  const started = new Set();
  const queued = [];
  function emit(msg) {
    for (const fn of [...listeners]) fn(msg);
  }
  function respond(msg) {
    if (msg.type === "genStart") {
      started.add(msg.side);
      const id = msg.side === "A" ? "n1" : "n2";
      emit({
        type: "genAck",
        command: "genStart",
        runId: msg.runId,
        requestId: msg.requestId,
        mode: "paused",
        revision: 0,
        branch: {
          side: msg.side,
          branchId: msg.side === "A" ? "bA" : "bB",
          tipId: id,
          rngAfterHex: "0000000000000001",
          promptLength: 1,
          tokenCount: 1,
          tokenIds: [1],
          nodeIds: [id],
          labels: [msg.side],
          termination: null,
        },
      });
      return;
    }
    if (msg.type === "genStep") {
      if (inflight) throw new Error("second genStep while one is in flight");
      inflight = 1;
      steps += 1;
      const deliver = () => {
        for (const side of ["A", "B"]) {
          if (!started.has(side)) continue;
          if (generated[side] >= maxNew) {
            revision += 1;
            emit({
              type: "genDelta",
              kind: "limit",
              side,
              runId: msg.runId,
              requestId: msg.requestId,
              revision,
              branchId: side === "A" ? "bA" : "bB",
              nodeId: side === "A" ? "n1" : "n2",
              limitCause: "user",
            });
            continue;
          }
          generated[side] += 1;
          revision += 1;
          emit({
            type: "genDelta",
            kind: "token",
            side,
            runId: msg.runId,
            requestId: msg.requestId,
            revision,
            tokenId: 100 + generated[side],
            nodeId: `${side}${generated[side]}`,
            position: generated[side],
            label: "t",
            branchId: side === "A" ? "bA" : "bB",
            rngAfterHex: "00000000000000ab",
          });
        }
        inflight = 0;
        emit({
          type: "genAck",
          command: "genStep",
          runId: msg.runId,
          requestId: msg.requestId,
          mode: "paused",
          revision,
        });
      };
      if (delaySteps > 0) queued.push(deliver);
      else deliver();
      return;
    }
    if (msg.type === "genCancel") {
      inflight = 0;
      started.clear();
      generated = { A: 0, B: 0 };
      revision = 0;
      emit({ type: "genAck", command: "genCancel", runId: msg.runId, requestId: msg.requestId, mode: "idle", revision: 0 });
      return;
    }
    if (msg.type === "genSync") {
      emit({
        type: "genAck",
        command: "genSync",
        runId: msg.runId,
        requestId: msg.requestId,
        mode: "paused",
        revision,
        branches: [...started].map((side) => ({
          side,
          branchId: side === "A" ? "bA" : "bB",
          tipId: side === "A" ? "n1" : "n2",
          rngAfterHex: "0000000000000001",
          promptLength: 1,
          tokenCount: 1 + generated[side],
          tokenIds: [1, ...Array.from({ length: generated[side] }, (_, i) => 101 + i)],
          nodeIds: [side === "A" ? "n1" : "n2", ...Array.from({ length: generated[side] }, (_, i) => `${side}${i + 1}`)],
          labels: [side, ...Array.from({ length: generated[side] }, () => "t")],
          termination: null,
        })),
      });
      return;
    }
    if (msg.type === "genSeek") {
      seeks += 1;
      emit({
        type: "genPreview",
        runId: msg.runId,
        requestId: msg.requestId,
        side: msg.side,
        branchId: msg.branchId,
        nodeId: msg.nodeId,
        ok: true,
        capture: { marker: msg.nodeId },
      });
    }
  }
  const transport = {
    posts,
    post(msg) {
      posts.push(msg);
      const snapK = ctrl ? ctrl.getSnapshot() : null;
      if (msg.type === "genStep" && snapK && snapK.k < snapK.K) throw new Error("genStep during replay");
      respond(msg);
    },
    subscribe(fn) {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    now: () => clock.now(),
    schedule: (fn, ms) => clock.schedule(fn, ms),
  };
  let ctrl = null;
  return {
    transport,
    posts,
    get seeks() {
      return seeks;
    },
    get steps() {
      return steps;
    },
    flushDelayed() {
      const batch = queued.splice(0, queued.length);
      for (const deliver of batch) deliver();
    },
    bind(next) {
      ctrl = next;
    },
  };
}

function readyDraft() {
  return { promptA: "dog", promptB: "cat", sides: "A", temperature: 0, topK: 0, topP: 1, seedHex: "1", maxNewTokens: 4 };
}

function boot(options = {}) {
  const clock = createClock();
  const box = harness(clock, options);
  const ctrl = createTimelineController(box.transport, { vocabSize: 512 });
  box.bind(ctrl);
  ctrl.dispatch({ type: "editDraft", patch: readyDraft() });
  return { clock, box, ctrl };
}

test("snapshot reference is stable until the state changes", () => {
  const { ctrl } = boot();
  const first = ctrl.getSnapshot();
  assert.equal(ctrl.getSnapshot(), first);
  ctrl.dispatch({ type: "editDraft", patch: { promptA: "dog!" } });
  assert.notEqual(ctrl.getSnapshot(), first);
  assert.equal(ctrl.getSnapshot(), ctrl.getSnapshot());
});

test("replay does not step and the next tick can generate", () => {
  const { clock, box, ctrl } = boot({ maxNew: 3 });
  ctrl.dispatch({ type: "generate" });
  clock.advance(10_000);
  const live = ctrl.getSnapshot();
  assert.equal(live.K, 3);
  assert.equal(live.phase, "finished");
  const stepsAfterFill = box.steps;
  ctrl.dispatch({ type: "previous" });
  ctrl.dispatch({ type: "previous" });
  ctrl.dispatch({ type: "play" });
  clock.advance(10_000);
  assert.equal(box.steps, stepsAfterFill);
  assert.equal(ctrl.getSnapshot().k, ctrl.getSnapshot().K);
  assert.equal(ctrl.getSnapshot().phase, "finished");
});

test("reaching K lets the following tick generate one token", () => {
  const { clock, box, ctrl } = boot({ maxNew: 6 });
  ctrl.dispatch({ type: "generate" });
  clock.advance(450);
  const filled = box.steps;
  assert.ok(filled >= 2);
  ctrl.dispatch({ type: "pause" });
  const oldK = ctrl.getSnapshot().K;
  while (ctrl.getSnapshot().k > 0) ctrl.dispatch({ type: "previous" });
  const stepsAtRewind = box.steps;
  ctrl.dispatch({ type: "play" });
  clock.advance(200 * oldK);
  assert.equal(box.steps, stepsAtRewind);
  clock.advance(200);
  assert.equal(box.steps, stepsAtRewind + 1);
  assert.equal(ctrl.getSnapshot().k, oldK + 1);
});

test("pause pins k and a later token does not move the cursor", () => {
  const { clock, box, ctrl } = boot({ delaySteps: 1, maxNew: 5 });
  ctrl.dispatch({ type: "generate" });
  clock.advance(200);
  assert.equal(ctrl.getSnapshot().stepInFlight, true);
  const pinned = ctrl.getSnapshot().k;
  ctrl.dispatch({ type: "pause" });
  box.flushDelayed();
  const after = ctrl.getSnapshot();
  assert.equal(after.k, pinned);
  assert.equal(after.playback, "paused");
  assert.equal(after.followLive, false);
  assert.ok(after.K >= pinned);
});

test("play during an in-flight pause is the remembered intention", () => {
  const { clock, box, ctrl } = boot({ delaySteps: 1 });
  ctrl.dispatch({ type: "generate" });
  clock.advance(200);
  ctrl.dispatch({ type: "pause" });
  ctrl.dispatch({ type: "play" });
  assert.equal(ctrl.getSnapshot().intention, "play");
  ctrl.dispatch({ type: "pause" });
  assert.equal(ctrl.getSnapshot().intention, null);
  box.flushDelayed();
  assert.equal(ctrl.getSnapshot().playback, "paused");
});

test("fast play stop restart and cancel replace the run", () => {
  const { clock, box, ctrl } = boot();
  ctrl.dispatch({ type: "generate" });
  clock.advance(400);
  const first = ctrl.getSnapshot().runId;
  ctrl.dispatch({ type: "stop" });
  assert.equal(ctrl.getSnapshot().phase, "stopped");
  assert.equal(ctrl.getSnapshot().runId, first);
  ctrl.dispatch({ type: "restart" });
  const restarted = ctrl.getSnapshot().runId;
  assert.notEqual(restarted, first);
  ctrl.dispatch({ type: "cancel" });
  assert.equal(ctrl.getSnapshot().phase, "idle");
  assert.equal(ctrl.getSnapshot().runId, null);
  assert.equal(box.posts.filter((m) => m.type === "genCancel").length >= 1, true);
});

test("scrub freezes the range and follow live jumps without forcing play", () => {
  const { clock, ctrl } = boot({ maxNew: 4 });
  ctrl.dispatch({ type: "generate" });
  clock.advance(5_000);
  ctrl.dispatch({ type: "pause" });
  const frozen = ctrl.getSnapshot().K;
  ctrl.dispatch({ type: "beginScrub" });
  ctrl.dispatch({ type: "updateScrub", k: 1 });
  assert.equal(ctrl.getSnapshot().k, 1);
  assert.equal(ctrl.getSnapshot().scrub.frozenKMax, frozen);
  ctrl.dispatch({ type: "endScrub" });
  assert.equal(ctrl.getSnapshot().playback, "paused");
  ctrl.dispatch({ type: "followLive", value: true });
  assert.equal(ctrl.getSnapshot().k, ctrl.getSnapshot().K);
  assert.equal(ctrl.getSnapshot().playback, "paused");
});

test("rate change replaces the pending interval", () => {
  const { clock, box, ctrl } = boot({ maxNew: 8 });
  ctrl.dispatch({ type: "generate" });
  clock.advance(100);
  const before = box.steps;
  ctrl.dispatch({ type: "setRate", tokensPerSecond: 1 });
  clock.advance(150);
  const mid = box.steps;
  clock.advance(900);
  assert.ok(box.steps > mid);
  assert.equal(before <= mid, true);
});

test("subscribeFrame does not capture and requestPreview does", () => {
  const { clock, box, ctrl } = boot({ maxNew: 2 });
  let frames = 0;
  ctrl.subscribeFrame(() => {
    frames += 1;
  });
  ctrl.dispatch({ type: "generate" });
  clock.advance(3_000);
  assert.equal(box.seeks, 0);
  assert.ok(frames > 1);
  let live = null;
  ctrl.subscribeFrame((frame) => {
    live = frame;
  });
  ctrl.requestPreview(live);
  clock.advance(0);
  assert.equal(box.seeks, 1);
  assert.equal(ctrl.getSnapshot().preview.A.status, "ready");
});

test("one thousand seeded actions keep the controller invariants", () => {
  const { clock, box, ctrl } = boot({ maxNew: 6 });
  let seed = 42;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
  const names = ["play", "pause", "stop", "previous", "next", "follow", "scrub", "rate", "cancel", "restart", "generate"];
  for (let i = 0; i < 1000; i++) {
    const name = names[Math.floor(rand() * names.length)];
    const before = ctrl.getSnapshot();
    if (name === "play") ctrl.dispatch({ type: "play" });
    else if (name === "pause") ctrl.dispatch({ type: "pause" });
    else if (name === "stop") ctrl.dispatch({ type: "stop" });
    else if (name === "previous") ctrl.dispatch({ type: "previous" });
    else if (name === "next") ctrl.dispatch({ type: "next" });
    else if (name === "follow") ctrl.dispatch({ type: "followLive", value: rand() > 0.5 });
    else if (name === "scrub") {
      ctrl.dispatch({ type: "beginScrub" });
      ctrl.dispatch({ type: "updateScrub", k: before.kMin + rand() * (before.K - before.kMin + 1) });
      ctrl.dispatch({ type: "endScrub" });
    } else if (name === "rate") ctrl.dispatch({ type: "setRate", tokensPerSecond: [1, 2, 5, 10, 20][Math.floor(rand() * 5)] });
    else if (name === "cancel") ctrl.dispatch({ type: "cancel" });
    else if (name === "restart") ctrl.dispatch({ type: "restart" });
    else ctrl.dispatch({ type: "generate" });
    if (rand() > 0.4) clock.advance(Math.floor(rand() * 600));
    const snap = ctrl.getSnapshot();
    assert.equal(ctrl.getSnapshot(), snap);
    if (snap.scrub) {
      assert.ok(snap.k >= snap.scrub.frozenKMin && snap.k <= snap.scrub.frozenKMax);
    } else {
      assert.ok(snap.k >= snap.kMin && snap.k <= Math.max(snap.kMin, snap.K));
    }
    assert.equal(snap.stepInFlight, false);
    assert.ok(["idle", "starting", "ready", "finished", "stopped", "stopping", "syncing", "cancelling", "error"].includes(snap.phase));
  }
  assert.equal(box.seeks, 0);
  void DEFAULT_DRAFT;
});
