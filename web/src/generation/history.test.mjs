import test from "node:test";
import assert from "node:assert/strict";
import {
  addPromptBranch,
  appendChoice,
  createHistory,
  forkBranch,
  nodeAtStep,
  prefixTokenIds,
  rngAt,
  tip,
} from "./history.ts";
import { rngToHex } from "./rng.ts";

const identity = {
  modelDigest: "m",
  tokenizerDigest: "t",
  engineVersion: "gc4",
  numericMode: "fp32-wasm",
  eosTokenId: 1,
  maxPositions: 512,
};

test("EOS appends termination without new node", () => {
  let h = createHistory(identity);
  const added = addPromptBranch(h, "A", "bA", [10, 20], "0000000000000001");
  assert.equal(added.ok, true);
  h = added.history;
  const tipBefore = tip(h, "bA");
  const res = appendChoice(
    h,
    "bA",
    {
      tokenId: 1,
      source: "sample",
      rngAfterHex: "0000000000000002",
      samplerVersion: 1,
      samplerConfig: { temperature: 1, topK: 0, topP: 0, vocabSize: 512 },
    },
    tipBefore.id,
    1,
  );
  assert.equal(res.ok, true);
  assert.equal(res.eos, true);
  assert.equal(tip(res.history, "bA").id, tipBefore.id);
  const branch = res.history.branches.get("bA");
  assert.equal(branch.termination.separatorTokenId, 1);
});

test("wrong expectedTipId leaves history unchanged", () => {
  let h = createHistory(identity);
  const added = addPromptBranch(h, "A", "bA", [5], "0000000000000003");
  h = added.history;
  const nodesBefore = h.nodes.size;
  const res = appendChoice(
    h,
    "bA",
    {
      tokenId: 9,
      source: "greedy",
      rngAfterHex: "0000000000000004",
      samplerVersion: 1,
      samplerConfig: { temperature: 0, topK: 0, topP: 0, vocabSize: 10 },
    },
    "wrong-tip",
    1,
  );
  assert.equal(res.ok, false);
  assert.equal(res.history, h);
  assert.equal(res.history.nodes.size, nodesBefore);
});

test("second child does not move original branch tip", () => {
  let h = createHistory(identity);
  let added = addPromptBranch(h, "A", "main", [1, 2], "0000000000000005");
  h = added.history;
  const parentTip = tip(h, "main");
  const first = appendChoice(
    h,
    "main",
    {
      tokenId: 100,
      source: "greedy",
      rngAfterHex: "0000000000000006",
      samplerVersion: 1,
      samplerConfig: { temperature: 0, topK: 0, topP: 0, vocabSize: 200 },
    },
    parentTip.id,
    1,
  );
  h = first.history;
  assert.equal(tip(h, "main").tokenId, 100);

  const forked = forkBranch(h, "A", "alt", parentTip.id);
  assert.equal(forked.ok, true);
  const alt = appendChoice(
    forked.history,
    "alt",
    {
      tokenId: 200,
      source: "greedy",
      rngAfterHex: "0000000000000007",
      samplerVersion: 1,
      samplerConfig: { temperature: 0, topK: 0, topP: 0, vocabSize: 200 },
    },
    parentTip.id,
    1,
  );
  assert.equal(alt.ok, true);
  assert.equal(tip(alt.history, "main").tokenId, 100);
  assert.equal(tip(alt.history, "alt").tokenId, 200);
});

test("prefixTokenIds matches prompt plus choices", () => {
  let h = createHistory(identity);
  const added = addPromptBranch(h, "B", "bB", [3, 4, 5], "0000000000000008");
  h = added.history;
  const t = tip(h, "bB");
  const next = appendChoice(
    h,
    "bB",
    {
      tokenId: 6,
      source: "sample",
      rngAfterHex: "0000000000000009",
      samplerVersion: 1,
      samplerConfig: { temperature: 1, topK: 0, topP: 0, vocabSize: 10 },
    },
    t.id,
    1,
  );
  assert.deepEqual(prefixTokenIds(next.history, tip(next.history, "bB").id), [3, 4, 5, 6]);
});

test("immutability of prior history after appendChoice and forkBranch", () => {
  let h = createHistory(identity);
  const added = addPromptBranch(h, "A", "bA", [7, 8], "000000000000000a");
  h = added.history;
  const snapNodes = h.nodes;
  const snapChildren = new Map([...h.children.entries()].map(([k, v]) => [k, [...v]]));
  const snapBranches = h.branches;
  const tipNode = tip(h, "bA");
  const frozenRef = h.nodes.get(tipNode.id);

  const appended = appendChoice(
    h,
    "bA",
    {
      tokenId: 11,
      source: "greedy",
      rngAfterHex: "000000000000000b",
      samplerVersion: 1,
      samplerConfig: { temperature: 0, topK: 0, topP: 0, vocabSize: 20 },
    },
    tipNode.id,
    1,
  );
  assert.notEqual(appended.history, h);
  assert.equal(h.nodes, snapNodes);
  assert.equal(h.nodes.get(tipNode.id), appended.history.nodes.get(tipNode.id));
  for (const [key, val] of snapChildren) {
    assert.deepEqual(h.children.get(key), val);
  }
  assert.equal(h.branches, snapBranches);
  assert.equal(h.nodes.get(tipNode.id), frozenRef);

  const forked = forkBranch(appended.history, "B", "bB", tipNode.id);
  for (const [key, val] of snapChildren) {
    assert.deepEqual(h.children.get(key), val);
  }
  assert.notEqual(forked.history, h);
});

test("frozen node mutation throws in strict mode", () => {
  let h = createHistory(identity);
  const added = addPromptBranch(h, "A", "bA", [1], "000000000000000c");
  const node = tip(added.history, "bA");
  assert.throws(() => {
    node.tokenId = 2;
  }, /read only/i);
});

test("nodeAtStep follows generation index k", () => {
  let h = createHistory(identity);
  const added = addPromptBranch(h, "A", "bA", [9, 10], "000000000000000d");
  h = added.history;
  assert.equal(nodeAtStep(h, "bA", 0).position, 1);
  const step1 = appendChoice(
    h,
    "bA",
    {
      tokenId: 12,
      source: "greedy",
      rngAfterHex: "000000000000000e",
      samplerVersion: 1,
      samplerConfig: { temperature: 0, topK: 0, topP: 0, vocabSize: 20 },
    },
    tip(h, "bA").id,
    1,
  );
  assert.equal(nodeAtStep(step1.history, "bA", 1).tokenId, 12);
});

test("rngAt reports tip rng hex", () => {
  let h = createHistory(identity);
  const added = addPromptBranch(h, "A", "bA", [2], "000000000000000f");
  assert.equal(rngAt(added.history, "bA"), "000000000000000f");
});

test("generation node stores sampler config for replay", () => {
  let h = createHistory(identity);
  const added = addPromptBranch(h, "A", "bA", [1], "0000000000000010");
  h = added.history;
  const cfg = { temperature: 0.7, topK: 5, topP: 0.95, vocabSize: 100 };
  const out = appendChoice(
    h,
    "bA",
    {
      tokenId: 42,
      source: "sample",
      rngAfterHex: "0000000000000011",
      samplerVersion: 1,
      samplerConfig: cfg,
    },
    tip(h, "bA").id,
    1,
  );
  const genNode = tip(out.history, "bA");
  assert.deepEqual(genNode.samplerConfig, cfg);
  assert.equal(genNode.samplerVersion, 1);
});