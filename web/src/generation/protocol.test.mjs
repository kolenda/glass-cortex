import test from "node:test";
import assert from "node:assert/strict";
import { addPromptBranch, createHistory, rngAt, tip } from "./history.ts";
import { rngFromHex, rngToHex } from "./rng.ts";
import { GenRuntime } from "./genRuntime.ts";
import { acceptPreview, noteRevision } from "./protocol.ts";
import { stepSide } from "./step.ts";

const identity = {
  modelDigest: "m",
  tokenizerDigest: "t",
  engineVersion: "gc4.1",
  numericMode: "fp32-wasm",
  eosTokenId: 1,
  maxPositions: 512,
};

const sampler = { temperature: 0, topK: 0, topP: 0, vocabSize: 8 };
const seed = rngFromHex("0000000000000001");

function outbox() {
  const msgs = [];
  return { msgs, push(m) { msgs.push(m); } };
}

function fakeEngine(logits = [0, 0, 5, 0, 0, 0, 0, 0]) {
  const eng = {
    limit: 512,
    tokens: [10],
    logits: Float32Array.from(logits),
    kv: 11,
    pending: false,
    pendingId: -1,
    undo: null,
    failPropose: false,
    prime() { return { ok: true }; },
    nTokens() { return eng.tokens.length; },
    tokenIds() { return eng.tokens.slice(); },
    kvHash() { return eng.kv; },
    endLogits() { return new Float32Array(eng.logits); },
    propose(id) {
      if (eng.failPropose) return { ok: false, error: "propose failed" };
      eng.pending = true;
      eng.pendingId = id;
      return { ok: true };
    },
    commit(id) {
      eng.undo = { tokens: eng.tokens.slice(), kv: eng.kv };
      eng.tokens = eng.tokens.concat(id);
      eng.kv += 1;
      eng.pending = false;
      return { ok: true };
    },
    abort() { eng.pending = false; },
    uncommit() {
      if (!eng.undo) return { ok: false, error: "nothing" };
      eng.tokens = eng.undo.tokens.slice();
      eng.kv = eng.undo.kv;
      return { ok: true };
    },
    capture() {
      return { position: 0, schemaVersion: 2, floatCount: 0, values: new Float32Array(), descriptors: [] };
    },
    close() {},
  };
  return eng;
}

function makeRuntime(o, { sensitivityActive = () => false, yieldHook = async () => {} } = {}) {
  const state = { history: createHistory(identity) };
  const rt = new GenRuntime({
    yieldToEventLoop: yieldHook,
    isSensitivityActive: sensitivityActive,
    identity,
    eosTokenId: 1,
    maxPositions: 512,
    post: (m) => o.push(m),
    tokenizePrompt: () => ({ ok: true, tokenIds: [10] }),
    startSide(side, _ids, seedHex, smp, baseHistory) {
      const branchId = side === "A" ? "bA" : "bB";
      let base = baseHistory ?? state.history;
      if (!baseHistory && base.branches.has(branchId)) base = createHistory(identity);
      const added = addPromptBranch(base, side, branchId, [10], seedHex);
      assert.equal(added.ok, true);
      state.history = added.history;
      return {
        ok: true,
        history: state.history,
        runtime: { branchId, engine: fakeEngine(), rng: rngFromHex(seedHex), sampler: smp },
      };
    },
  });
  return { rt, state };
}

async function startAB(rt, runId = 1) {
  await rt.handle({
    type: "genStart",
    runId,
    requestId: 1,
    side: "A",
    prompt: "a",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  await rt.handle({
    type: "genStart",
    runId,
    requestId: 2,
    side: "B",
    prompt: "b",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
}

test("duplicate genStep requestId emits one token batch", async () => {
  const o = outbox();
  const { rt, state } = makeRuntime(o);
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  const tipA = tip(rt.getHistory(), "bA").id;
  const nodesBefore = rt.getHistory().nodes.size;
  await rt.handle({ type: "genStep", runId: 1, requestId: 9, expectedTips: { A: tipA } });
  assert.equal(o.msgs.filter((m) => m.type === "genDelta").length, 1);
  assert.equal(rt.getHistory().nodes.size, nodesBefore + 1);
  await rt.handle({ type: "genStep", runId: 1, requestId: 9, expectedTips: { A: tipA } });
  assert.equal(rt.getHistory().nodes.size, nodesBefore + 1);
});

test("wrong expected tip does not append", async () => {
  const o = outbox();
  const { rt } = makeRuntime(o);
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  o.msgs.length = 0;
  await rt.handle({ type: "genStep", runId: 1, requestId: 2, expectedTips: { A: "bad" } });
  assert.equal(o.msgs.some((m) => m.type === "genDelta"), false);
  assert.equal(o.msgs[0]?.code, "round-failed");
});

test("cancel during play aborts before commit", async () => {
  const resumes = [];
  const o = outbox();
  const { rt } = makeRuntime(o, {
    yieldHook: async () => {
      await new Promise((r) => resumes.push(r));
    },
  });
  await startAB(rt);
  const tipBefore = tip(rt.getHistory(), "bA").id;
  await rt.handle({ type: "genPlay", runId: 1, requestId: 3, expectedTips: { A: "n1", B: "n2" } });
  await rt.handle({ type: "genCancel", runId: 1, requestId: 4 });
  const first = resumes.shift();
  if (first) first();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(rt.getHistory(), null);
  assert.equal(o.msgs.filter((m) => m.type === "genDelta").length, 0);
  void tipBefore;
});

test("two seeks keep the newer preview valid", async () => {
  const resumes = [];
  const o = outbox();
  const { rt } = makeRuntime(o, {
    yieldHook: async () => {
      await new Promise((r) => resumes.push(r));
    },
  });
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  await rt.handle({ type: "genPlay", runId: 1, requestId: 2, expectedTips: { A: "n1" } });
  await rt.handle({ type: "genSeek", runId: 1, requestId: 10, side: "A", branchId: "bA", nodeId: "n1" });
  await rt.handle({ type: "genSeek", runId: 1, requestId: 11, side: "A", branchId: "bA", nodeId: "n1" });
  assert.ok(o.msgs.some((p) => p.type === "genPreview" && p.requestId === 10 && p.superseded));
  const resume = resumes.shift();
  if (resume) resume();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(rt.peekAcceptPreview(1, "A", 11).accept, true);
  assert.equal(
    acceptPreview({ activeRunId: 1, runId: 1, side: "A", requestId: 10, latestSeekRequestId: { A: 11 } }).accept,
    false,
  );
});

test("revision gap returns branch tokenIds for resync", () => {
  let history = createHistory(identity);
  const added = addPromptBranch(history, "A", "bA", [10, 20], rngToHex(seed));
  history = added.history;
  const noted = noteRevision(2, 0, history, { A: "bA" });
  assert.equal(noted.ok, false);
  assert.deepEqual(noted.gap.branches[0].tokenIds, [10, 20]);
});

test("after EOS on A side B can still step", async () => {
  const o = outbox();
  const state = { history: createHistory(identity) };
  const rt = new GenRuntime({
    yieldToEventLoop: async () => {},
    isSensitivityActive: () => false,
    identity,
    eosTokenId: 1,
    maxPositions: 512,
    post: (m) => o.push(m),
    tokenizePrompt: () => ({ ok: true, tokenIds: [10] }),
    startSide(side, _ids, seedHex, smp) {
      const branchId = side === "A" ? "bA" : "bB";
      const added = addPromptBranch(state.history, side, branchId, [10], seedHex);
      state.history = added.history;
      const logits =
        side === "A" ? [0, 10, 0, 0, 0, 0, 0, 0] : [0, 0, 5, 0, 0, 0, 0, 0];
      return {
        ok: true,
        history: state.history,
        runtime: { branchId, engine: fakeEngine(logits), rng: rngFromHex(seedHex), sampler: smp },
      };
    },
  });
  await startAB(rt);
  await rt.handle({ type: "genStep", runId: 1, requestId: 3, expectedTips: { A: "n1", B: "n2" } });
  assert.ok(o.msgs.some((m) => m.type === "genDelta" && m.side === "A" && m.kind === "eos"));
  assert.ok(o.msgs.some((m) => m.type === "genDelta" && m.side === "B" && m.kind === "token"));
});

test("seek during play does not change tip A or rng A", async () => {
  const resumes = [];
  const o = outbox();
  const { rt, state } = makeRuntime(o, {
    yieldHook: async () => {
      await new Promise((r) => resumes.push(r));
    },
  });
  await startAB(rt);
  const tipBefore = tip(rt.getHistory(), "bA").id;
  const rngBefore = rngAt(rt.getHistory(), "bA");
  await rt.handle({ type: "genPlay", runId: 1, requestId: 3, expectedTips: { A: "n1", B: "n2" } });
  await rt.handle({ type: "genSeek", runId: 1, requestId: 4, side: "A", branchId: "bA", nodeId: "n1" });
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(tip(rt.getHistory(), "bA").id, tipBefore);
  assert.equal(rngAt(rt.getHistory(), "bA"), rngBefore);
});

test("failure on side A does not step side B in the same round", async () => {
  const o = outbox();
  const state = { history: createHistory(identity) };
  let bProposed = false;
  const rt = new GenRuntime({
    yieldToEventLoop: async () => {},
    isSensitivityActive: () => false,
    identity,
    eosTokenId: 1,
    maxPositions: 512,
    post: (m) => o.push(m),
    tokenizePrompt: () => ({ ok: true, tokenIds: [10] }),
    startSide(side, _ids, seedHex, smp) {
      const branchId = side === "A" ? "bA" : "bB";
      const added = addPromptBranch(state.history, side, branchId, [10], seedHex);
      state.history = added.history;
      const eng = fakeEngine();
      if (side === "A") eng.failPropose = true;
      if (side === "B") {
        const orig = eng.propose.bind(eng);
        eng.propose = (...args) => {
          bProposed = true;
          return orig(...args);
        };
      }
      return {
        ok: true,
        history: state.history,
        runtime: { branchId, engine: eng, rng: rngFromHex(seedHex), sampler: smp },
      };
    },
  });
  await startAB(rt);
  await rt.handle({ type: "genStep", runId: 1, requestId: 3, expectedTips: { A: "n1", B: "n2" } });
  assert.equal(bProposed, false);
});

test("pause confirms after in-flight round", async () => {
  const resumes = [];
  const o = outbox();
  const { rt } = makeRuntime(o, {
    yieldHook: async () => {
      await new Promise((r) => resumes.push(r));
    },
  });
  await startAB(rt);
  await rt.handle({ type: "genPlay", runId: 1, requestId: 3, expectedTips: { A: "n1", B: "n2" } });
  const enter = resumes.shift();
  assert.ok(enter);
  enter();
  await new Promise((r) => setTimeout(r, 0));
  assert.ok(o.msgs.some((m) => m.type === "genDelta" && m.side === "A"));
  assert.ok(o.msgs.some((m) => m.type === "genDelta" && m.side === "B"));
  const tipsAfterRound = {
    A: tip(rt.getHistory(), "bA").id,
    B: tip(rt.getHistory(), "bB").id,
  };
  const deltasBeforePause = o.msgs.filter((m) => m.type === "genDelta").length;
  await rt.handle({ type: "genPause", runId: 1, requestId: 4, expectedTips: tipsAfterRound });
  for (const resume of resumes) resume();
  resumes.length = 0;
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(o.msgs.filter((m) => m.type === "genDelta").length, deltasBeforePause);
  const pauseAck = o.msgs.find((m) => m.type === "genAck" && m.command === "genPause");
  assert.equal(pauseAck?.requestId, 4);
  assert.equal(pauseAck?.paused, true);
});

test("sensitivity-active returns error without stepping", async () => {
  const o = outbox();
  const { rt } = makeRuntime(o, { sensitivityActive: () => true });
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  o.msgs.length = 0;
  await rt.handle({ type: "genStep", runId: 1, requestId: 2, expectedTips: { A: "n1" } });
  assert.equal(o.msgs.some((m) => m.type === "genDelta"), false);
  assert.match(o.msgs[0]?.message ?? "", /sensitivity-active/);
});

function drain(resumes) {
  const pending = resumes.splice(0, resumes.length);
  for (const resume of pending) resume();
}

test("GC41D D1 cancelled play loop does not append into the next run", async () => {
  const resumes = [];
  const o = outbox();
  const { rt } = makeRuntime(o, {
    yieldHook: async () => {
      await new Promise((r) => resumes.push(r));
    },
  });
  await startAB(rt, 1);
  await rt.handle({ type: "genPlay", runId: 1, requestId: 3, expectedTips: { A: "n1", B: "n2" } });
  await rt.handle({ type: "genCancel", runId: 1, requestId: 4 });
  await rt.handle({
    type: "genStart",
    runId: 2,
    requestId: 5,
    side: "A",
    prompt: "a",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  const tip2 = tip(rt.getHistory(), "bA").id;
  await rt.handle({ type: "genPlay", runId: 2, requestId: 6, expectedTips: { A: tip2 } });
  const nodesAtNewPlay = rt.getHistory().nodes.size;
  const stale = resumes.shift();
  assert.ok(stale, "old play loop should still be waiting");
  stale();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(rt.getHistory().nodes.size, nodesAtNewPlay);
  assert.equal(o.msgs.filter((m) => m.type === "genDelta" && m.runId === 2).length, 0);
});

test("GC41D D2 pause with stale revision and stale tips still stops play", async () => {
  const resumes = [];
  const o = outbox();
  const { rt } = makeRuntime(o, {
    yieldHook: async () => {
      await new Promise((r) => resumes.push(r));
    },
  });
  await startAB(rt);
  await rt.handle({ type: "genPlay", runId: 1, requestId: 3, expectedTips: { A: "n1", B: "n2" } });
  const enter = resumes.shift();
  enter();
  await new Promise((r) => setTimeout(r, 0));
  const deltasAfterRound = o.msgs.filter((m) => m.type === "genDelta").length;
  assert.ok(deltasAfterRound >= 1);
  await rt.handle({
    type: "genPause",
    runId: 1,
    requestId: 4,
    lastRevision: 0,
    expectedTips: { A: "n1", B: "n2" },
  });
  drain(resumes);
  await new Promise((r) => setTimeout(r, 0));
  const pauseAck = o.msgs.find((m) => m.type === "genAck" && m.command === "genPause" && m.requestId === 4);
  assert.equal(pauseAck?.paused, true);
  assert.equal(o.msgs.filter((m) => m.type === "genDelta").length, deltasAfterRound);
  assert.equal(rt.mode, "paused");
});

test("GC41D D3 second side keeps tokens already committed on the first", async () => {
  const o = outbox();
  const rt = new GenRuntime({
    yieldToEventLoop: async () => {},
    isSensitivityActive: () => false,
    identity,
    eosTokenId: 1,
    maxPositions: 512,
    post: (m) => o.push(m),
    tokenizePrompt: () => ({ ok: true, tokenIds: [10] }),
    startSide(side, _ids, seedHex, smp, baseHistory) {
      const branchId = side === "A" ? "bA" : "bB";
      const base = baseHistory ?? createHistory(identity);
      const added = addPromptBranch(base, side, branchId, [10], seedHex);
      assert.equal(added.ok, true);
      return {
        ok: true,
        history: added.history,
        runtime: { branchId, engine: fakeEngine(), rng: rngFromHex(seedHex), sampler: smp },
      };
    },
  });
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "a",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  const tipA = tip(rt.getHistory(), "bA").id;
  await rt.handle({ type: "genStep", runId: 1, requestId: 2, expectedTips: { A: tipA } });
  const nodesAfterA = rt.getHistory().nodes.size;
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 3,
    side: "B",
    prompt: "b",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  assert.ok(rt.getHistory().nodes.has(tipA));
  assert.ok(rt.getHistory().nodes.size > nodesAfterA);
  assert.equal(tip(rt.getHistory(), "bA").id === tipA, false);
  assert.ok(rt.getHistory().branches.has("bB"));
});

test("GC41D D4 revision gap carries revision, node ids and eos termination", async () => {
  const o = outbox();
  const { rt } = makeRuntime(o);
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  await rt.handle({ type: "genStep", runId: 1, requestId: 2, expectedTips: { A: "n1" } });
  o.msgs.length = 0;
  await rt.handle({ type: "genStep", runId: 1, requestId: 3, lastRevision: 0, expectedTips: { A: "n1" } });
  const gap = o.msgs.find((m) => m.type === "genError" && m.code === "revision-gap");
  assert.ok(gap);
  assert.equal(gap.revision, rt.revision);
  assert.ok(Array.isArray(gap.revisionGap[0].nodeIds));
  assert.equal(gap.revisionGap[0].nodeIds.length, gap.revisionGap[0].tokenIds.length);
  assert.equal(gap.revisionGap[0].nodeIds.at(-1), gap.revisionGap[0].tipId);
  assert.equal(o.msgs.some((m) => m.type === "genDelta"), false);

  const eosBox = outbox();
  const eosRt = new GenRuntime({
    yieldToEventLoop: async () => {},
    isSensitivityActive: () => false,
    identity,
    eosTokenId: 1,
    maxPositions: 512,
    post: (m) => eosBox.push(m),
    tokenizePrompt: () => ({ ok: true, tokenIds: [10] }),
    startSide(side, _ids, seedHex, smp) {
      const added = addPromptBranch(createHistory(identity), side, "bA", [10], seedHex);
      return {
        ok: true,
        history: added.history,
        runtime: {
          branchId: "bA",
          engine: fakeEngine([0, 10, 0, 0, 0, 0, 0, 0]),
          rng: rngFromHex(seedHex),
          sampler: smp,
        },
      };
    },
  });
  await eosRt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  await eosRt.handle({ type: "genStep", runId: 1, requestId: 2, expectedTips: { A: "n1" } });
  const eosDelta = eosBox.msgs.find((m) => m.kind === "eos");
  assert.equal(eosDelta?.nodeId, "n1");
  assert.equal(typeof eosDelta?.position, "number");
  eosBox.msgs.length = 0;
  await eosRt.handle({ type: "genStep", runId: 1, requestId: 3, lastRevision: 0, expectedTips: { A: "n1" } });
  const eosGap = eosBox.msgs.find((m) => m.code === "revision-gap");
  assert.equal(eosGap.revisionGap[0].termination?.reason, "eos");
  assert.equal(eosGap.revisionGap[0].termination?.separatorTokenId, 1);
  assert.equal(eosGap.revisionGap[0].rngAfterHex, eosGap.revisionGap[0].termination.rngAfterHex);
});

test("GC41D D5 seek during play survives a stale revision", async () => {
  const resumes = [];
  const o = outbox();
  const { rt } = makeRuntime(o, {
    yieldHook: async () => {
      await new Promise((r) => resumes.push(r));
    },
  });
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  await rt.handle({ type: "genPlay", runId: 1, requestId: 2, expectedTips: { A: "n1" } });
  const enter = resumes.shift();
  enter();
  await new Promise((r) => setTimeout(r, 0));
  const tipBefore = tip(rt.getHistory(), "bA").id;
  const rngBefore = rngAt(rt.getHistory(), "bA");
  const deltasBefore = o.msgs.filter((m) => m.type === "genDelta").length;
  await rt.handle({
    type: "genSeek",
    runId: 1,
    requestId: 8,
    lastRevision: 0,
    side: "A",
    branchId: "bA",
    nodeId: "n1",
  });
  await rt.handle({
    type: "genPause",
    runId: 1,
    requestId: 9,
    lastRevision: 0,
    expectedTips: { A: "n1" },
  });
  drain(resumes);
  await new Promise((r) => setTimeout(r, 0));
  const preview = o.msgs.find((m) => m.type === "genPreview" && m.requestId === 8);
  assert.equal(preview?.ok, true);
  assert.equal(tip(rt.getHistory(), "bA").id, tipBefore);
  assert.equal(rngAt(rt.getHistory(), "bA"), rngBefore);
  assert.equal(o.msgs.filter((m) => m.type === "genDelta").length, deltasBefore);
});

test("GC41D D6 play waits out sensitivity instead of leaving the run", async () => {
  const resumes = [];
  let active = true;
  const o = outbox();
  const { rt } = makeRuntime(o, {
    sensitivityActive: () => active,
    yieldHook: async () => {
      await new Promise((r) => resumes.push(r));
    },
  });
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  await rt.handle({ type: "genPlay", runId: 1, requestId: 2, expectedTips: { A: "n1" } });
  const first = resumes.shift();
  first();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(o.msgs.some((m) => m.type === "genDelta"), false);
  assert.equal(o.msgs.some((m) => m.code === "round-failed"), false);
  assert.equal(rt.mode, "playing");
  active = false;
  const second = resumes.shift();
  assert.ok(second);
  second();
  await new Promise((r) => setTimeout(r, 0));
  assert.ok(o.msgs.some((m) => m.type === "genDelta" && m.side === "A"));
});

test("GC41D D7 limit delta is published once and play stops when nothing remains", async () => {
  const resumes = [];
  const o = outbox();
  const rt = new GenRuntime({
    yieldToEventLoop: async () => {
      await new Promise((r) => resumes.push(r));
    },
    isSensitivityActive: () => false,
    identity,
    eosTokenId: 1,
    maxPositions: 1,
    post: (m) => o.push(m),
    tokenizePrompt: () => ({ ok: true, tokenIds: [10] }),
    startSide(_side, _ids, seedHex, smp) {
      const added = addPromptBranch(createHistory(identity), "A", "bA", [10], seedHex);
      return {
        ok: true,
        history: added.history,
        runtime: { branchId: "bA", engine: fakeEngine(), rng: rngFromHex(seedHex), sampler: smp },
      };
    },
  });
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  await rt.handle({ type: "genPlay", runId: 1, requestId: 2, expectedTips: { A: "n1" } });
  for (let i = 0; i < 4 && rt.mode === "playing"; i++) {
    const resume = resumes.shift();
    if (!resume) break;
    resume();
    await new Promise((r) => setTimeout(r, 0));
  }
  const limits = o.msgs.filter((m) => m.type === "genDelta" && m.kind === "limit");
  assert.equal(limits.length, 1);
  assert.equal(rt.mode, "paused");
  assert.equal(rt.getHistory().branches.get("bA").termination?.reason, "limit");
});

test("GC41D D8 a new run drops the previous request cache", async () => {
  const o = outbox();
  const { rt } = makeRuntime(o);
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  await rt.handle({ type: "genStep", runId: 1, requestId: 2, expectedTips: { A: "n1" } });
  await rt.handle({ type: "genCancel", runId: 1, requestId: 3 });
  const beforeNext = rt.cachedResponseCount();
  assert.ok(beforeNext >= 2);
  await rt.handle({
    type: "genStart",
    runId: 2,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  assert.equal(rt.cachedResponseCount(), 1);
  const nodes = rt.getHistory().nodes.size;
  await rt.handle({ type: "genStep", runId: 1, requestId: 2, expectedTips: { A: "n1" } });
  assert.equal(rt.getHistory().nodes.size, nodes);
});

test("GC41D D9 seek rejects a node that is not on the requested branch", async () => {
  const o = outbox();
  const { rt } = makeRuntime(o);
  await startAB(rt);
  o.msgs.length = 0;
  await rt.handle({
    type: "genSeek",
    runId: 1,
    requestId: 9,
    side: "A",
    branchId: "bB",
    nodeId: "n2",
  });
  const preview = o.msgs.find((m) => m.type === "genPreview" && m.requestId === 9);
  assert.equal(preview?.ok, false);
});

test("GC41D D10 genStart ack names the branch", async () => {
  const o = outbox();
  const { rt } = makeRuntime(o);
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  const ack = o.msgs.find((m) => m.type === "genAck" && m.command === "genStart");
  assert.equal(ack.branch?.branchId, "bA");
  assert.equal(ack.branch?.tipId, "n1");
  assert.deepEqual(ack.branch?.nodeIds, ["n1"]);
  assert.deepEqual(ack.branch?.tokenIds, [10]);
});

test("GC41D D12 play does not cancel an unconfirmed pause", async () => {
  const resumes = [];
  const o = outbox();
  const { rt } = makeRuntime(o, {
    yieldHook: async () => {
      await new Promise((r) => resumes.push(r));
    },
  });
  await startAB(rt);
  await rt.handle({ type: "genPlay", runId: 1, requestId: 3, expectedTips: { A: "n1", B: "n2" } });
  const enter = resumes.shift();
  enter();
  await new Promise((r) => setTimeout(r, 0));
  const deltas = o.msgs.filter((m) => m.type === "genDelta").length;
  await rt.handle({
    type: "genPause",
    runId: 1,
    requestId: 4,
    expectedTips: { A: "n1", B: "n2" },
  });
  await rt.handle({ type: "genPlay", runId: 1, requestId: 5, expectedTips: { A: "n1", B: "n2" } });
  drain(resumes);
  await new Promise((r) => setTimeout(r, 0));
  const pauseAck = o.msgs.find((m) => m.type === "genAck" && m.command === "genPause" && m.requestId === 4);
  assert.equal(pauseAck?.paused, true);
  assert.equal(o.msgs.filter((m) => m.type === "genDelta").length, deltas);
});

test("GC41D side B failure after side A commit keeps A and allows another A step", async () => {
  const o = outbox();
  const state = { history: createHistory(identity) };
  const rt = new GenRuntime({
    yieldToEventLoop: async () => {},
    isSensitivityActive: () => false,
    identity,
    eosTokenId: 1,
    maxPositions: 512,
    post: (m) => o.push(m),
    tokenizePrompt: () => ({ ok: true, tokenIds: [10] }),
    startSide(side, _ids, seedHex, smp) {
      const branchId = side === "A" ? "bA" : "bB";
      const added = addPromptBranch(state.history, side, branchId, [10], seedHex);
      state.history = added.history;
      const badSampler = side === "B" ? { ...smp, temperature: Number.NaN } : smp;
      return {
        ok: true,
        history: state.history,
        runtime: { branchId, engine: fakeEngine(), rng: rngFromHex(seedHex), sampler: badSampler },
      };
    },
  });
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "a",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 2,
    side: "B",
    prompt: "b",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  const tipB = tip(rt.getHistory(), "bB").id;
  const rngB = rngAt(rt.getHistory(), "bB");
  await rt.handle({ type: "genStep", runId: 1, requestId: 3, expectedTips: { A: "n1", B: "n2" } });
  assert.equal(o.msgs.filter((m) => m.type === "genDelta" && m.side === "A").length, 1);
  assert.equal(o.msgs.some((m) => m.type === "genDelta" && m.side === "B"), false);
  assert.equal(tip(rt.getHistory(), "bB").id, tipB);
  assert.equal(rngAt(rt.getHistory(), "bB"), rngB);
  const tipA = tip(rt.getHistory(), "bA").id;
  assert.notEqual(tipA, "n1");
  const rev = rt.revision;
  o.msgs.length = 0;
  await rt.handle({ type: "genStep", runId: 1, requestId: 4, expectedTips: { A: tipA, B: tipB } });
  assert.equal(o.msgs.filter((m) => m.type === "genDelta" && m.side === "A").length, 1);
  assert.ok(rt.revision > rev);
  assert.equal(tip(rt.getHistory(), "bB").id, tipB);
});

test("stepSide sanity still passes with fake engine", () => {
  const eng = fakeEngine();
  let history = createHistory(identity);
  const added = addPromptBranch(history, "A", "bA", [10], rngToHex(seed));
  history = added.history;
  const node = tip(history, "bA");
  const r = stepSide({
    engine: eng,
    history,
    branchId: "bA",
    rng: seed,
    sampler,
    expectedTipId: node.id,
    eosTokenId: 1,
    maxPositions: 512,
    aborted: () => false,
  });
  assert.equal(r.ok, true);
  assert.equal(r.kind, "token");
});

test("GC42 maxNewTokens returns one user limit and does not sample again", async () => {
  const o = outbox();
  const { rt } = makeRuntime(o);
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
    maxNewTokens: 1,
  });
  await rt.handle({ type: "genStep", runId: 1, requestId: 2, expectedTips: { A: "n1" } });
  const nodes = rt.getHistory().nodes.size;
  o.msgs.length = 0;
  await rt.handle({ type: "genStep", runId: 1, requestId: 3, expectedTips: { A: tip(rt.getHistory(), "bA").id } });
  assert.equal(rt.getHistory().nodes.size, nodes);
  const limit = o.msgs.find((m) => m.kind === "limit");
  assert.equal(limit?.limitCause, "user");
  assert.equal(o.msgs.some((m) => m.kind === "token"), false);
});

test("GC42 ordered cache evicts old ids and does not store preview buffers", async () => {
  const o = outbox();
  const { rt } = makeRuntime(o);
  const eng = fakeEngine();
  eng.capture = () => ({
    position: 0,
    schemaVersion: 2,
    floatCount: 3,
    values: new Float32Array(300_000),
    descriptors: [],
  });
  await rt.handle({
    type: "genStart",
    runId: 4,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
    orderedRequests: true,
  });
  let tipId = "n1";
  for (let id = 2; id <= 130; id++) {
    await rt.handle({ type: "genStep", runId: 4, requestId: id, expectedTips: { A: tipId } });
    tipId = tip(rt.getHistory(), "bA").id;
  }
  const nodes = rt.getHistory().nodes.size;
  o.msgs.length = 0;
  await rt.handle({ type: "genStep", runId: 4, requestId: 2, expectedTips: { A: tipId } });
  assert.equal(o.msgs[0]?.code, "expired");
  assert.equal(rt.getHistory().nodes.size, nodes);
  assert.ok(rt.cacheBudget().entries <= 128);
  assert.ok(rt.cacheBudget().bytes < 2 * 1024 * 1024);
  o.msgs.length = 0;
  await rt.handle({ type: "genSeek", runId: 4, requestId: 200, side: "A", branchId: "bA", nodeId: "n1" });
  assert.ok(o.msgs.some((m) => m.type === "genPreview" && m.capture));
  o.msgs.length = 0;
  await rt.handle({ type: "genSeek", runId: 4, requestId: 200, side: "A", branchId: "bA", nodeId: "n1" });
  assert.equal(o.msgs.some((m) => m.capture), false);
});

test("GC42 genSync returns paths without appending", async () => {
  const o = outbox();
  const { rt } = makeRuntime(o);
  await rt.handle({
    type: "genStart",
    runId: 1,
    requestId: 1,
    side: "A",
    prompt: "x",
    seedHex: rngToHex(seed),
    sampler,
    expectedTipId: null,
  });
  const nodes = rt.getHistory().nodes.size;
  o.msgs.length = 0;
  await rt.handle({ type: "genSync", runId: 1, requestId: 2 });
  const ack = o.msgs.find((m) => m.command === "genSync");
  assert.equal(ack?.branches?.[0]?.promptLength, 1);
  assert.equal(ack.branches[0].labels.length, ack.branches[0].tokenIds.length);
  assert.equal(rt.getHistory().nodes.size, nodes);
  assert.equal(o.msgs.some((m) => m.type === "genDelta"), false);
});