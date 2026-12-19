import test from "node:test";
import assert from "node:assert/strict";
import { addPromptBranch, createHistory, tip } from "./history.ts";
import { rngFromHex, rngToHex } from "./rng.ts";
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

function historyWithPrompt() {
  const created = createHistory(identity);
  const added = addPromptBranch(created, "A", "bA", [10], rngToHex(seed));
  assert.equal(added.ok, true);
  return added.history;
}

function fakeEngine(logits = [0, 0, 5, 0, 0, 0, 0, 0]) {
  const eng = {
    limit: 8,
    tokens: [10],
    logits: Float32Array.from(logits),
    kv: 11,
    pending: false,
    pendingId: -1,
    undo: null,
    calls: [],
    mode: "ok",
    logitReads: 0,
    prime() {
      return { ok: true };
    },
    nTokens() {
      return eng.tokens.length;
    },
    tokenIds() {
      return eng.tokens.slice();
    },
    kvHash() {
      return eng.kv;
    },
    endLogits() {
      eng.logitReads += 1;
      return new Float32Array(eng.logits);
    },
    propose(id) {
      eng.calls.push("propose");
      if (eng.mode === "propose-fail") return { ok: false, error: "propose failed" };
      eng.pending = true;
      eng.pendingId = id;
      return { ok: true };
    },
    commit(id) {
      eng.calls.push("commit");
      if (eng.mode === "commit-before") return { ok: false, mutated: false, error: "before" };
      if (eng.mode === "commit-dirty") {
        eng.kv = 999;
        return { ok: false, mutated: false, error: "dirty" };
      }
      if (eng.mode === "commit-nogrow") {
        eng.kv = 999;
        eng.pending = false;
        return { ok: false, mutated: true, error: "partial" };
      }
      if (!eng.pending || id !== eng.pendingId) return { ok: false, mutated: false, error: "no pending" };
      eng.undo = { tokens: eng.tokens.slice(), logits: new Float32Array(eng.logits), kv: eng.kv };
      eng.tokens = eng.tokens.concat(id);
      const next = new Float32Array(eng.logits.length);
      next[3] = 4;
      eng.logits = next;
      eng.kv += 1;
      eng.pending = false;
      if (eng.mode === "commit-after" || eng.mode === "uncommit-overshoot") {
        return { ok: false, mutated: true, error: "after" };
      }
      if (eng.mode === "commit-lie") return { ok: false, mutated: false, error: "lie" };
      return { ok: true };
    },
    abort() {
      eng.calls.push("abort");
      eng.pending = false;
    },
    uncommit() {
      eng.calls.push("uncommit");
      if (eng.mode === "uncommit-overshoot") {
        eng.tokens = [];
        eng.kv = 0;
        return { ok: true };
      }
      if (!eng.undo) return { ok: false, error: "nothing to uncommit" };
      eng.tokens = eng.undo.tokens.slice();
      eng.logits = new Float32Array(eng.undo.logits);
      eng.kv = eng.undo.kv;
      eng.undo = null;
      return { ok: true };
    },
    capture() {
      return { position: 0, schemaVersion: 2, floatCount: 0, values: new Float32Array(), descriptors: [] };
    },
    close() {
      eng.calls.push("close");
    },
  };
  return eng;
}

function step(eng, history, rng = seed, extra = {}) {
  const node = tip(history, "bA");
  return stepSide({
    engine: eng,
    history,
    branchId: "bA",
    rng,
    sampler,
    expectedTipId: node.id,
    eosTokenId: 1,
    maxPositions: 512,
    aborted: () => false,
    ...extra,
  });
}

test("greedy step publishes one token and leaves the prompt in place", () => {
  const eng = fakeEngine();
  const history = historyWithPrompt();
  const before = tip(history, "bA");
  const result = step(eng, history);
  assert.equal(result.ok, true);
  assert.equal(result.kind, "token");
  assert.equal(result.tokenId, 2);
  assert.equal(result.rng, seed);
  assert.deepEqual(eng.tokenIds(), [10, 2]);
  assert.equal(tip(result.history, "bA").parentId, before.id);
  assert.equal(tip(result.history, "bA").tokenId, 2);
  assert.deepEqual(eng.calls, ["propose", "commit"]);
});

test("limit before sampling does not draw or touch the engine", () => {
  const eng = fakeEngine();
  eng.tokens = [10, 2, 3, 4, 5, 6, 7, 8];
  const history = historyWithPrompt();
  const result = step(eng, history, seed, { maxPositions: 8 });
  assert.equal(result.ok, true);
  assert.equal(result.kind, "limit");
  assert.equal(result.rng, seed);
  assert.equal(result.history, history);
  assert.equal(eng.logitReads, 0);
  assert.deepEqual(eng.calls, []);
  assert.equal(eng.nTokens(), 8);
});

test("abort before sampling touches nothing", () => {
  const eng = fakeEngine();
  const history = historyWithPrompt();
  const result = step(eng, history, seed, { aborted: () => true });
  assert.equal(result.kind, "aborted");
  assert.equal(result.rng, seed);
  assert.equal(result.history, history);
  assert.equal(eng.logitReads, 0);
  assert.deepEqual(eng.calls, []);
});

test("abort after the draw discards it and does not propose", () => {
  const eng = fakeEngine();
  const history = historyWithPrompt();
  let checks = 0;
  const result = step(eng, history, seed, {
    aborted: () => {
      checks += 1;
      return checks >= 2;
    },
  });
  assert.equal(result.kind, "aborted");
  assert.equal(result.rng, seed);
  assert.equal(result.history, history);
  assert.equal(eng.logitReads, 1);
  assert.deepEqual(eng.calls, []);
  assert.deepEqual(eng.tokenIds(), [10]);
});

test("EOS only appends a termination", () => {
  const eng = fakeEngine([0, 9, 1, 0, 0, 0, 0, 0]);
  const history = historyWithPrompt();
  const tipBefore = tip(history, "bA").id;
  const result = step(eng, history);
  assert.equal(result.ok, true);
  assert.equal(result.kind, "eos");
  assert.equal(result.tokenId, 1);
  assert.equal(result.history.branches.get("bA").termination.reason, "eos");
  assert.equal(result.history.branches.get("bA").termination.separatorTokenId, 1);
  assert.equal(result.history.branches.get("bA").tipId, tipBefore);
  assert.deepEqual(eng.tokenIds(), [10]);
  assert.deepEqual(eng.calls, []);
});

test("propose failure aborts and does not uncommit the previous token", () => {
  const eng = fakeEngine();
  const first = step(eng, historyWithPrompt());
  assert.equal(first.kind, "token");
  eng.calls = [];
  eng.mode = "propose-fail";
  const result = step(eng, first.history, first.rng);
  assert.equal(result.ok, false);
  assert.equal(result.history, first.history);
  assert.equal(result.rng, first.rng);
  assert.deepEqual(eng.calls, ["propose", "abort"]);
  assert.deepEqual(eng.tokenIds(), [10, 2]);
  assert.equal(tip(result.history, "bA").tokenId, 2);
});

test("commit error before mutation does not uncommit the previous token", () => {
  const eng = fakeEngine();
  const first = step(eng, historyWithPrompt());
  const kv = eng.kvHash();
  const logits = eng.endLogits();
  eng.calls = [];
  eng.mode = "commit-before";
  const result = step(eng, first.history, first.rng);
  assert.equal(result.ok, false);
  assert.match(result.error, /before/);
  assert.equal(result.history, first.history);
  assert.equal(result.rng, first.rng);
  assert.deepEqual(eng.calls, ["propose", "commit", "abort"]);
  assert.equal(eng.calls.includes("uncommit"), false);
  assert.deepEqual(eng.tokenIds(), [10, 2]);
  assert.equal(eng.kvHash(), kv);
  assert.deepEqual(eng.endLogits(), logits);
  assert.equal(tip(result.history, "bA").id, tip(first.history, "bA").id);
});

test("commit error after publish rolls back only the new token", () => {
  const eng = fakeEngine();
  const first = step(eng, historyWithPrompt());
  const kv = eng.kvHash();
  const logits = Array.from(eng.endLogits());
  eng.calls = [];
  eng.mode = "commit-after";
  const result = step(eng, first.history, first.rng);
  assert.equal(result.ok, false);
  assert.match(result.error, /after/);
  assert.equal(result.history, first.history);
  assert.equal(result.rng, first.rng);
  assert.deepEqual(eng.calls, ["propose", "commit", "uncommit"]);
  assert.deepEqual(eng.tokenIds(), [10, 2]);
  assert.equal(eng.kvHash(), kv);
  assert.deepEqual(Array.from(eng.endLogits()), logits);
  assert.equal(tip(result.history, "bA").tokenId, 2);
});

test("published token is rolled back even if commit claims it did not mutate", () => {
  const eng = fakeEngine();
  const first = step(eng, historyWithPrompt());
  eng.calls = [];
  eng.mode = "commit-lie";
  const result = step(eng, first.history, first.rng);
  assert.equal(result.ok, false);
  assert.equal(eng.calls.filter((c) => c === "uncommit").length, 1);
  assert.deepEqual(eng.tokenIds(), [10, 2]);
  assert.equal(result.history, first.history);
});

test("partial commit that did not publish a token is not uncommitted", () => {
  const eng = fakeEngine();
  const first = step(eng, historyWithPrompt());
  eng.calls = [];
  eng.mode = "commit-nogrow";
  const result = step(eng, first.history, first.rng);
  assert.equal(result.ok, false);
  assert.match(result.error, /uncommit skipped/);
  assert.equal(eng.calls.includes("uncommit"), false);
  assert.deepEqual(eng.tokenIds(), [10, 2]);
  assert.equal(result.history, first.history);
});

test("dirty KV without a new token is not repaired by uncommit", () => {
  const eng = fakeEngine();
  const first = step(eng, historyWithPrompt());
  eng.calls = [];
  eng.mode = "commit-dirty";
  const result = step(eng, first.history, first.rng);
  assert.equal(result.ok, false);
  assert.match(result.error, /kv prefix/);
  assert.equal(eng.calls.includes("uncommit"), false);
  assert.deepEqual(eng.tokenIds(), [10, 2]);
  assert.equal(result.history, first.history);
  assert.equal(result.rng, first.rng);
});

test("a second uncommit is not issued when rollback overshoots", () => {
  const eng = fakeEngine();
  const first = step(eng, historyWithPrompt());
  eng.calls = [];
  eng.mode = "uncommit-overshoot";
  const result = step(eng, first.history, first.rng);
  assert.equal(result.ok, false);
  assert.match(result.error, /did not restore n_tokens/);
  assert.equal(eng.calls.filter((c) => c === "uncommit").length, 1);
  assert.equal(result.history, first.history);
  assert.equal(tip(result.history, "bA").tokenId, 2);
});

test("mismatched tip does not propose", () => {
  const eng = fakeEngine();
  const history = historyWithPrompt();
  const result = stepSide({
    engine: eng,
    history,
    branchId: "bA",
    rng: seed,
    sampler,
    expectedTipId: "missing",
    eosTokenId: 1,
    maxPositions: 512,
    aborted: () => false,
  });
  assert.equal(result.ok, false);
  assert.equal(result.history, history);
  assert.deepEqual(eng.calls, []);
  assert.deepEqual(eng.tokenIds(), [10]);
});
