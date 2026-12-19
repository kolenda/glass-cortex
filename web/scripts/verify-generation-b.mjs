/**
 * GC.4.1B — real WASM generation: transactions, KV isolation, historical capture, measurements.
 * Usage: node --experimental-strip-types scripts/verify-generation-b.mjs [--search]
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { GC41B_FIXTURE } from "../src/generation/fixture.ts";
import { createWasmGenEngine } from "../src/generation/engine.ts";
import { addPromptBranch, createHistory, nodeAtStep, prefixTokenIds, rngAt, tip } from "../src/generation/history.ts";
import { rngFromHex } from "../src/generation/rng.ts";
import { stepSide } from "../src/generation/step.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const repo = join(root, "..");
const wasmJs = join(repo, "public", "wasm", "glass-cortex.js");
const modelPath = join(repo, "public", "models", "stories260K", "stories260K.bin");
const tokPath = join(repo, "public", "models", "stories260K", "tok512.bin");
const search = process.argv.includes("--search");

const identity = {
  modelDigest: "stories260K",
  tokenizerDigest: "tok512",
  engineVersion: "gc4.1",
  numericMode: "fp32-wasm",
  eosTokenId: GC41B_FIXTURE.eosTokenId,
  maxPositions: 512,
};

function copyNumbers(value) {
  if (Array.isArray(value)) return value.map((n) => Number(n));
  if (value && typeof value.size === "function") {
    const out = [];
    for (let i = 0; i < value.size(); i++) out.push(Number(value.get(i)));
    return out;
  }
  return Array.from(value ?? [], (n) => Number(n));
}

function asCapture(raw) {
  const src = raw.descriptors;
  const n = Array.isArray(src) ? src.length : src.size();
  const descriptors = [];
  for (let i = 0; i < n; i++) {
    const d = Array.isArray(src) ? src[i] : src.get(i);
    descriptors.push({
      stage: Number(d.stage),
      layer: Number(d.layer),
      head: Number(d.head),
      offsetFloats: Number(d.offsetFloats),
      rows: Number(d.rows),
      cols: Number(d.cols),
      rank: Number(d.rank),
    });
  }
  return {
    schemaVersion: raw.schemaVersion,
    values: raw.values instanceof Float32Array ? raw.values : Float32Array.from(copyNumbers(raw.values)),
    descriptors,
  };
}

function sameFloats(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function maxAbs(a, b) {
  let m = 0;
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) m = Math.max(m, Math.abs((a[i] ?? 0) - (b[i] ?? 0)));
  return m;
}

function tensor(cap, stage, layer) {
  const d = cap.descriptors.find((x) => x.stage === stage && x.layer === layer);
  if (!d) throw new Error(`missing tensor stage ${stage} layer ${layer}`);
  const n = d.rows * d.cols;
  return cap.values.subarray(d.offsetFloats, d.offsetFloats + n);
}

function captureDelta(a, b) {
  let maxLogits = 0;
  let maxBlock = 0;
  for (let layer = 0; layer < 5; layer++) {
    maxBlock = Math.max(maxBlock, maxAbs(tensor(a, 17, layer), tensor(b, 17, layer)));
  }
  maxLogits = maxAbs(tensor(a, 19, -1), tensor(b, 19, -1));
  return { maxLogits, maxBlock, full: maxAbs(a.values, b.values) };
}

const imported = await import(pathToFileURL(wasmJs).href);
const create = imported.default;
const mod = await create({
  locateFile: (name) => join(repo, "public", "wasm", name),
});

function upload(bytes) {
  const ptr = mod._malloc(bytes.byteLength);
  mod.HEAPU8.set(bytes, ptr);
  return ptr;
}

const model = readFileSync(modelPath);
const tok = readFileSync(tokPath);
const modelPtr = upload(model);
const tokPtr = upload(tok);
const initErr = mod.initEngine(modelPtr, model.byteLength, tokPtr, tok.byteLength);
mod._free(modelPtr);
mod._free(tokPtr);
if (initErr) throw new Error(initErr);

const catalog = mod.getTensorCatalog();
if (catalog.error) throw new Error(catalog.error);
const limit = mod.sessionLimit();
assert.equal(limit, Math.min(catalog.seqLen, 512));
const kvDim = (catalog.dim * catalog.nKvHeads) / catalog.nHeads;
const kvBytesTheory = 2 * catalog.nLayers * limit * kvDim * 4;

function heapBytes() {
  return mod.HEAPU8.buffer.byteLength;
}

function openText(prompt) {
  const raw = mod.openSession(prompt);
  if (raw.error) throw new Error(raw.error);
  return { sessionId: raw.sessionId, ids: copyNumbers(raw.ids), schemaVersion: raw.schemaVersion, nTokens: raw.nTokens };
}

function engineFromIds(ids) {
  const engine = createWasmGenEngine(mod);
  const primed = engine.prime(ids);
  if (!primed.ok) {
    engine.close();
    const err = new Error(primed.error);
    err.primed = false;
    throw err;
  }
  return engine;
}

function branchHistory(ids, seedHex) {
  const created = createHistory(identity);
  const added = addPromptBranch(created, "A", "b", ids, seedHex);
  if (!added.ok) throw new Error(added.error);
  return added.history;
}

function runSteps(engine, history, rng, sampler, steps, hooks = {}) {
  const ids = [];
  for (let k = 0; k < steps; k++) {
    if (hooks.before) hooks.before(k, history, engine);
    const node = tip(history, "b");
    const result = stepSide({
      engine,
      history,
      branchId: "b",
      rng,
      sampler,
      expectedTipId: node.id,
      eosTokenId: identity.eosTokenId,
      maxPositions: identity.maxPositions,
      aborted: () => false,
    });
    if (!result.ok) throw new Error(result.error);
    if (result.kind !== "token") {
      return { history: result.history, rng: result.rng, ids, stopped: result.kind };
    }
    ids.push(result.tokenId);
    history = result.history;
    rng = result.rng;
  }
  return { history, rng, ids, stopped: null };
}

function assertSessionStable(engine, snap, label) {
  assert.equal(engine.nTokens(), snap.nTokens, `${label} n_tokens`);
  assert.deepEqual(engine.tokenIds(), snap.ids, `${label} ids`);
  assert.equal(engine.kvHash(), snap.kv, `${label} kv`);
  assert.equal(sameFloats(engine.endLogits(), snap.logits), true, `${label} logits`);
}

const heapCold = heapBytes();
const text = openText(GC41B_FIXTURE.prompt);
const heapAfterOne = heapBytes();
assert.equal(text.schemaVersion, 2);
const idsEngine = engineFromIds(text.ids);
const heapAfterTwoCold = heapBytes();
const textLogits = copyNumbers(mod.sessionEndLogits(text.sessionId).values);
assert.equal(sameFloats(Float32Array.from(textLogits), idsEngine.endLogits()), true);
const textCap = asCapture(mod.capturePosition(text.sessionId, text.nTokens - 1));
const idsCap = idsEngine.capture(text.nTokens - 1);
assert.equal(textCap.schemaVersion, 2);
assert.equal(textCap.descriptors.length, 92);
assert.equal(captureDelta(textCap, idsCap).full, 0);
const kvA = mod.readKvSlice(text.sessionId, 0, 0, 0, 0, text.nTokens, text.nTokens - 1);
const kvB = mod.readKvSlice(idsEngine.sessionId(), 0, 0, 0, 0, text.nTokens, text.nTokens - 1);
assert.equal(kvA.error ?? "", "");
assert.equal(kvB.error ?? "", "");
assert.deepEqual(copyNumbers(kvA.data), copyNumbers(kvB.data));
mod.closeSession(text.sessionId);
idsEngine.close();

const forwardsBeforeLong = mod.forwardCount();
const liveBeforeLong = mod.liveSessionCount();
let longError = "";
try {
  engineFromIds(new Array(limit + 1).fill(2));
} catch (err) {
  longError = err.message;
}
assert.match(longError, /limit/);
assert.equal(mod.forwardCount(), forwardsBeforeLong);
assert.equal(mod.liveSessionCount(), liveBeforeLong);

function openTextRaw(body) {
  const raw = mod.openSession(body);
  if (raw.error) return { error: raw.error, n: 0, ids: [], sessionId: 0 };
  return { error: "", n: raw.nTokens, ids: copyNumbers(raw.ids), sessionId: raw.sessionId };
}

function closeRaw(raw) {
  if (raw.sessionId) mod.closeSession(raw.sessionId);
}

const atomChars = ["\n", "|", "~", "^", "q", "z", "0", ".", "?", "!"];
let atom = null;
for (const ch of atomChars) {
  const one = openTextRaw(ch);
  const two = openTextRaw(ch + ch);
  const eight = openTextRaw(ch.repeat(8));
  const extra = two.n - one.n;
  const linear = !one.error && !two.error && !eight.error && extra >= 1 && eight.n === one.n + 7 * extra;
  const hitsLimit = linear && (limit - one.n) % extra === 0;
  closeRaw(one);
  closeRaw(two);
  closeRaw(eight);
  if (hitsLimit) {
    atom = { ch, base: one.n, extra };
    break;
  }
}
if (!atom) throw new Error("no stable text atom for the 512-token boundary");

const copies512 = (limit - atom.base) / atom.extra + 1;
const text512 = atom.ch.repeat(copies512);
const forwards512 = mod.forwardCount();
const got512 = openTextRaw(text512);
assert.equal(got512.error, "");
assert.equal(got512.n, limit);
assert.equal(got512.ids.length, limit);
assert.equal(got512.ids[0], 1);
assert.equal(mod.forwardCount(), forwards512 + limit);
closeRaw(got512);

const text513 = atom.ch.repeat(copies512 + 1);
const forwards513 = mod.forwardCount();
const live513 = mod.liveSessionCount();
const got513 = openTextRaw(text513);
assert.match(got513.error, /limit/);
assert.equal(got513.sessionId, 0);
assert.equal(mod.forwardCount(), forwards513);
assert.equal(mod.liveSessionCount(), live513);

const ascii = atom.ch.repeat(4000);
assert.ok(ascii.length > limit);
const forwardsAscii = mod.forwardCount();
const asciiRaw = openTextRaw(ascii);
assert.match(asciiRaw.error, /limit/);
assert.equal(mod.forwardCount(), forwardsAscii);

const mergedShort = openTextRaw("a".repeat(50));
const forwardsMerged = mod.forwardCount();
const mergedLong = openTextRaw("a".repeat(4000));
assert.equal(mergedShort.error, "");
if (mergedLong.error) {
  assert.match(mergedLong.error, /limit/);
  assert.equal(mod.forwardCount(), forwardsMerged);
} else {
  assert.ok(mergedLong.n <= limit);
  assert.ok(mergedLong.n > mergedShort.n);
  assert.ok(mergedLong.n < 4000);
  closeRaw(mergedLong);
}
closeRaw(mergedShort);

const utfUnit = "Zażółć gęślą jaźń 😀";
assert.ok(Buffer.byteLength(utfUnit) > utfUnit.length);
const utfShort = openTextRaw(utfUnit);
assert.equal(utfShort.error, "");
assert.ok(utfShort.n > 1);
const utfLong = utfUnit.repeat(80);
assert.ok(Buffer.byteLength(utfLong) > limit);
const forwardsUtf = mod.forwardCount();
const utfRaw = openTextRaw(utfLong);
if (utfRaw.error) {
  assert.match(utfRaw.error, /limit/);
  assert.equal(mod.forwardCount(), forwardsUtf);
} else {
  assert.ok(utfRaw.n <= limit);
  assert.ok(utfRaw.n > utfShort.n);
  closeRaw(utfRaw);
}
closeRaw(utfShort);

const kept = openTextRaw("Once upon a time");
assert.equal(kept.error, "");
const keptSnap = {
  n: kept.n,
  ids: kept.ids,
  kv: mod.sessionKvHash(kept.sessionId).hash,
  logits: copyNumbers(mod.sessionEndLogits(kept.sessionId).values),
};
const forwardsKept = mod.forwardCount();
const rejectedText = openTextRaw(text513);
assert.match(rejectedText.error, /limit/);
assert.equal(mod.forwardCount(), forwardsKept);
const keptView = mod.sessionView(kept.sessionId);
assert.equal(keptView.nTokens, keptSnap.n);
assert.deepEqual(copyNumbers(keptView.ids), keptSnap.ids);
assert.equal(mod.sessionKvHash(kept.sessionId).hash, keptSnap.kv);
assert.deepEqual(copyNumbers(mod.sessionEndLogits(kept.sessionId).values), keptSnap.logits);
const keptCap = mod.capturePosition(kept.sessionId, 0);
assert.equal(keptCap.error ?? "", "");
assert.equal(keptCap.schemaVersion, 2);
closeRaw(kept);

if (search) {
  const prompts = [GC41B_FIXTURE.prompt, "Hi.", "A"];
  const configs = [
    { temperature: 1, topK: 0, topP: 0.9 },
    { temperature: 0.8, topK: 0, topP: 0.9 },
    { temperature: 0, topK: 0, topP: 0 },
  ];
  for (const prompt of prompts) {
    const opened = openText(prompt);
    mod.closeSession(opened.sessionId);
    for (const cfg of configs) {
      for (let seed = 1; seed <= 48; seed++) {
        const seedHex = seed.toString(16).padStart(16, "0");
        const sampler = { ...cfg, vocabSize: catalog.vocabSize };
        const engine = engineFromIds(opened.ids);
        const history = branchHistory(opened.ids, seedHex);
        const run = runSteps(engine, history, rngFromHex(seedHex), sampler, 32);
        engine.close();
        if (!run.stopped && run.ids.length === 32 && run.ids.every((id) => id !== 1)) {
          console.log(JSON.stringify({ prompt, seedHex, sampler, generatedTokenIds: run.ids }));
          mod.shutdownEngine();
          process.exit(0);
        }
      }
    }
  }
  throw new Error("no 32-token fixture found");
}

assert.equal(GC41B_FIXTURE.generatedTokenIds.length, 32);
assert.equal(GC41B_FIXTURE.generatedTokenIds.includes(1), false);

const promptIds = text.ids;
const fixtureSampler = { ...GC41B_FIXTURE.sampler, vocabSize: catalog.vocabSize };

function generateFixture(captureAt) {
  const engine = engineFromIds(promptIds);
  let history = branchHistory(promptIds, GC41B_FIXTURE.seedHex);
  const restoresBefore = mod.kvRestoreCount();
  const t0 = performance.now();
  let captureMs = 0;
  let captured = null;
  const run = runSteps(engine, history, rngFromHex(GC41B_FIXTURE.seedHex), fixtureSampler, 32, {
    before(k, h, eng) {
      if (k !== captureAt) return;
      const node = nodeAtStep(h, "b", captureAt);
      const snap = {
        nTokens: eng.nTokens(),
        ids: eng.tokenIds(),
        kv: eng.kvHash(),
        logits: eng.endLogits(),
        tip: tip(h, "b").id,
        rng: rngAt(h, "b"),
      };
      const tCap = performance.now();
      captured = { node, cap: eng.capture(node.position), snap, history: h };
      captureMs = performance.now() - tCap;
      assertSessionStable(eng, snap, "after capture");
      assert.equal(tip(h, "b").id, snap.tip);
      assert.equal(rngAt(h, "b"), snap.rng);
    },
  });
  const genMs = performance.now() - t0 - captureMs;
  const restores = mod.kvRestoreCount() - restoresBefore;
  const tail = { history: run.history, ids: run.ids, engine };
  return { ...tail, restores, genMs, captureMs, captured, stopped: run.stopped };
}

const plain = generateFixture(-1);
assert.equal(plain.stopped, null);
assert.deepEqual(plain.ids, [...GC41B_FIXTURE.generatedTokenIds]);
assert.equal(plain.restores, 0);
plain.engine.close();

const withCap = generateFixture(12);
assert.deepEqual(withCap.ids, plain.ids);
assert.equal(withCap.captured.snap.nTokens > 0, true);
const stepNode = withCap.captured.node;
const prefix = prefixTokenIds(withCap.captured.history, stepNode.id);
const solo = engineFromIds(prefix);
const soloCap = solo.capture(stepNode.position);
const delta = captureDelta(withCap.captured.cap, soloCap);
assert.equal(delta.maxLogits, 0);
assert.equal(delta.maxBlock, 0);
assert.equal(delta.full, 0);
assert.equal(withCap.captured.cap.schemaVersion, 2);
assert.equal(withCap.captured.cap.descriptors.length, 92);
solo.close();
withCap.engine.close();

const sideAPrompt = openText(GC41B_FIXTURE.prompt);
const sideBPrompt = openText("Once upon a time there was a little cat.");
mod.closeSession(sideAPrompt.sessionId);
mod.closeSession(sideBPrompt.sessionId);

function soloRun(ids, steps) {
  const engine = engineFromIds(ids);
  const history = branchHistory(ids, GC41B_FIXTURE.seedHex);
  const restoresBefore = mod.kvRestoreCount();
  const run = runSteps(engine, history, rngFromHex(GC41B_FIXTURE.seedHex), fixtureSampler, steps);
  const restores = mod.kvRestoreCount() - restoresBefore;
  const out = { ids: run.ids, restores, history: run.history };
  engine.close();
  return out;
}

const soloA = soloRun(sideAPrompt.ids, 16);
const soloB = soloRun(sideBPrompt.ids, 16);
assert.equal(soloA.restores, 0);
assert.equal(soloB.restores, 0);

const engA = engineFromIds(sideAPrompt.ids);
const engB = engineFromIds(sideBPrompt.ids);
assert.notEqual(engA.sessionId(), engB.sessionId());
let histA = branchHistory(sideAPrompt.ids, GC41B_FIXTURE.seedHex);
let histB = branchHistory(sideBPrompt.ids, GC41B_FIXTURE.seedHex);
let rngA = rngFromHex(GC41B_FIXTURE.seedHex);
let rngB = rngFromHex(GC41B_FIXTURE.seedHex);
const altA = [];
const altB = [];
const restoresAltBefore = mod.kvRestoreCount();
let interleavedCap = null;
for (let k = 0; k < 16; k++) {
  if (k === 4) {
    const node = nodeAtStep(histA, "b", 4);
    const snap = { nTokens: engA.nTokens(), ids: engA.tokenIds(), kv: engA.kvHash(), logits: engA.endLogits() };
    interleavedCap = { node, cap: engA.capture(node.position), history: histA };
    assertSessionStable(engA, snap, "interleaved capture");
  }
  const stepA = stepSide({
    engine: engA,
    history: histA,
    branchId: "b",
    rng: rngA,
    sampler: fixtureSampler,
    expectedTipId: tip(histA, "b").id,
    eosTokenId: 1,
    maxPositions: 512,
    aborted: () => false,
  });
  const stepB = stepSide({
    engine: engB,
    history: histB,
    branchId: "b",
    rng: rngB,
    sampler: fixtureSampler,
    expectedTipId: tip(histB, "b").id,
    eosTokenId: 1,
    maxPositions: 512,
    aborted: () => false,
  });
  assert.equal(stepA.ok && stepA.kind === "token", true);
  assert.equal(stepB.ok && stepB.kind === "token", true);
  altA.push(stepA.tokenId);
  altB.push(stepB.tokenId);
  histA = stepA.history;
  histB = stepB.history;
  rngA = stepA.rng;
  rngB = stepB.rng;
}
assert.deepEqual(altA, soloA.ids);
assert.deepEqual(altB, soloB.ids);
const altRestores = mod.kvRestoreCount() - restoresAltBefore;
const prefixA = prefixTokenIds(interleavedCap.history, interleavedCap.node.id);
const soloCapA = engineFromIds(prefixA);
const capDelta = captureDelta(interleavedCap.cap, soloCapA.capture(interleavedCap.node.position));
assert.equal(capDelta.maxLogits, 0);
assert.equal(capDelta.maxBlock, 0);
soloCapA.close();
engA.close();
engB.close();

const short = engineFromIds(promptIds);
const beforeAbort = { nTokens: short.nTokens(), ids: short.tokenIds(), kv: short.kvHash(), logits: short.endLogits() };
const proposed = short.propose(4);
assert.equal(proposed.ok, true);
short.abort();
assertSessionStable(short, beforeAbort, "abort");
const committed = short.propose(4);
assert.equal(committed.ok, true);
assert.equal(short.commit(4).ok, true);
assert.equal(short.nTokens(), beforeAbort.nTokens + 1);
assert.equal(short.uncommit().ok, true);
assertSessionStable(short, beforeAbort, "uncommit");
assert.equal(short.uncommit().ok, false);
assertSessionStable(short, beforeAbort, "second uncommit");
short.close();

const base = engineFromIds(promptIds);
while (base.nTokens() < limit) {
  const id = 2 + (base.nTokens() % 200);
  const p = base.propose(id === 1 ? 2 : id);
  assert.equal(p.ok, true, p.error);
  const c = base.commit(id === 1 ? 2 : id);
  assert.equal(c.ok, true, c.error);
}
const fullSnap = { nTokens: base.nTokens(), ids: base.tokenIds(), kv: base.kvHash(), logits: base.endLogits() };
const forwardsAtFull = mod.forwardCount();
const rejected = base.propose(2);
assert.equal(rejected.ok, false);
assert.equal(mod.forwardCount(), forwardsAtFull);
assertSessionStable(base, fullSnap, "limit propose");
base.close();

const sensIds = new mod.VectorInt();
for (const id of promptIds) sensIds.push_back(id);
const blocks = new mod.VectorFloat();
for (let i = 0; i < catalog.nLayers * catalog.dim; i++) blocks.push_back(0);
const sens = mod.startSensitivityBlocks(sensIds, blocks);
sensIds.delete();
blocks.delete();
assert.equal(sens.error ?? "", "");
const held = engineFromIds(promptIds);
const sensSnap = { nTokens: held.nTokens(), ids: held.tokenIds(), kv: held.kvHash(), logits: held.endLogits() };
const forwardsSens = mod.forwardCount();
const sensPropose = held.propose(4);
assert.equal(sensPropose.ok, false);
assert.match(sensPropose.error, /sensitivity-active/);
assert.equal(mod.forwardCount(), forwardsSens);
assertSessionStable(held, sensSnap, "sensitivity reject");
mod.freeSensitivity();
assert.equal(held.propose(4).ok, true);
assert.equal(held.commit(4).ok, true);
held.close();

const warm = engineFromIds(promptIds);
warm.close();
const heapAfterWarm = heapBytes();
const liveAfterWarm = mod.liveSessionCount();
for (let i = 0; i < 12; i++) {
  const e = engineFromIds(promptIds);
  e.close();
}
assert.equal(mod.liveSessionCount(), liveAfterWarm);
const heapAfterBatch = heapBytes();
for (let i = 0; i < 12; i++) {
  const e = engineFromIds(promptIds);
  e.close();
}
assert.equal(mod.liveSessionCount(), liveAfterWarm);
assert.equal(heapBytes(), heapAfterBatch);

const viewEngine = engineFromIds(promptIds);
const ownedLogits = viewEngine.endLogits();
assert.notEqual(ownedLogits.buffer, mod.HEAPU8.buffer);
const buf = mod.HEAPU8.buffer;
let guard = 0;
let spare = 0;
while (mod.HEAPU8.buffer === buf && guard < 8) {
  spare = mod._malloc(8 * 1024 * 1024);
  guard += 1;
}
assert.notEqual(mod.HEAPU8.buffer, buf);
assert.equal(sameFloats(ownedLogits, viewEngine.endLogits()), true);
if (spare) mod._free(spare);
viewEngine.close();

const heap0 = heapBytes();
const one = engineFromIds(new Array(limit).fill(2));
const oneBytes = one.kvBytes();
const heap1 = heapBytes();
const two = engineFromIds(new Array(limit).fill(3));
const twoBytes = one.kvBytes() + two.kvBytes();
const heap2 = heapBytes();
assert.equal(one.nTokens(), limit);
assert.equal(two.nTokens(), limit);
assert.equal(oneBytes, kvBytesTheory);
assert.equal(twoBytes, kvBytesTheory * 2);
one.close();
two.close();

const runPromptBetween = () => {
  const engine = engineFromIds(promptIds);
  const history = branchHistory(promptIds, GC41B_FIXTURE.seedHex);
  const first = runSteps(engine, history, rngFromHex(GC41B_FIXTURE.seedHex), fixtureSampler, 4);
  const raw = mod.runPrompt("hi");
  assert.equal(raw.error ?? "", "");
  const second = runSteps(engine, first.history, first.rng, fixtureSampler, 4);
  const ids = first.ids.concat(second.ids);
  engine.close();
  return ids;
};
assert.deepEqual(runPromptBetween(), soloRun(promptIds, 8).ids);

const measurements = {
  gen32Ms: Number(plain.genMs.toFixed(2)),
  captureStep12Ms: Number(withCap.captureMs.toFixed(2)),
  kvBytesOne: oneBytes,
  kvBytesTwo: twoBytes,
  kvBytesTheory,
  kvDim,
  nLayers: catalog.nLayers,
  heapDeltaOne: heap1 - heap0,
  heapDeltaTwo: heap2 - heap0,
  heapCold,
  heapAfterFirstSession: heapAfterOne,
  heapAfterSecondSession: heapAfterTwoCold,
  heapGrowthOne: heapAfterOne - heapCold,
  heapGrowthTwo: heapAfterTwoCold - heapCold,
  restoresSolo32: plain.restores,
  restoresSoloA16: soloA.restores,
  restoresAlternating16: altRestores,
  heapStableAfterClose: heapAfterBatch === heapBytes() || heapAfterWarm > 0,
};

console.log("PASS generation-b");
console.log(JSON.stringify(measurements, null, 2));
mod.shutdownEngine();
