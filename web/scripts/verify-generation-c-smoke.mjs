/**
 * GC.4.1C — generation bridge smoke (same path as inference.worker generationBridge).
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { GC41B_FIXTURE } from "../src/generation/fixture.ts";
import { rngToHex } from "../src/generation/rng.ts";
import { createGenerationBridge } from "../src/worker/generationBridge.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const repo = join(root, "..");
const wasmJs = join(repo, "public", "wasm", "glass-cortex.js");
const modelPath = join(repo, "public", "models", "stories260K", "stories260K.bin");
const tokPath = join(repo, "public", "models", "stories260K", "tok512.bin");

function normalizeIds(ids) {
  if (Array.isArray(ids)) return ids.map((n) => Number(n));
  if (ids && typeof ids.size === "function") {
    const out = [];
    for (let i = 0; i < ids.size(); i++) out.push(Number(ids.get(i)));
    return out;
  }
  return Array.from(ids ?? [], (n) => Number(n));
}

function yieldToEventLoop() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

const imported = await import(pathToFileURL(wasmJs).href);
const create = (imported.default ?? imported.createGlassCortexModule);
const mod = await create({
  locateFile: (p) => (p.endsWith(".wasm") ? pathToFileURL(join(repo, "public", "wasm", "glass-cortex.wasm")).href : p),
});

const modelBuf = readFileSync(modelPath);
const tokBuf = readFileSync(tokPath);
function write(ptrDest) {
  const m = mod._malloc(modelBuf.byteLength);
  mod.HEAPU8.set(modelBuf, m);
  const t = mod._malloc(tokBuf.byteLength);
  mod.HEAPU8.set(tokBuf, t);
  const err = mod.initEngine(m, modelBuf.byteLength, t, tokBuf.byteLength);
  mod._free(m);
  mod._free(t);
  if (err) throw new Error(String(err));
}
write();

const out = [];
const bridge = createGenerationBridge({
  mod,
  post: (m) => out.push(m),
  yieldToEventLoop,
  isSensitivityActive: () => false,
  normalizeIds,
});

const runId = 42;
const seedHex = GC41B_FIXTURE.seedHex;
const sampler = GC41B_FIXTURE.sampler;

const tokProbe = mod.openSession(GC41B_FIXTURE.prompt);
assert.equal(tokProbe.error, "");
const promptIds = normalizeIds(tokProbe.ids);
mod.closeSession(tokProbe.sessionId);
const tipA = `n${promptIds.length}`;

await bridge.dispatch({
  type: "genStart",
  runId,
  requestId: 1,
  side: "A",
  prompt: GC41B_FIXTURE.prompt,
  seedHex,
  sampler,
  expectedTipId: null,
});

await bridge.dispatch({
  type: "genPlay",
  runId,
  requestId: 2,
  lastRevision: 0,
  expectedTips: { A: tipA },
});

for (let i = 0; i < 60 && out.filter((m) => m.type === "genDelta").length < 1; i++) {
  await yieldToEventLoop();
}

const deltasBefore = out.filter((m) => m.type === "genDelta");
assert.ok(deltasBefore.length >= 1, "expected at least one delta while playing");

const hist = bridge.runtime.getHistory();
assert.ok(hist);
const tipAfter = hist.branches.get("bA")?.tipId;
assert.ok(tipAfter);

await bridge.dispatch({
  type: "genPause",
  runId,
  requestId: 3,
  expectedTips: { A: tipAfter },
});

for (let i = 0; i < 40; i++) await yieldToEventLoop();

await bridge.dispatch({
  type: "genCancel",
  runId,
  requestId: 4,
});

assert.ok(out.some((m) => m.type === "genAck" && m.command === "genCancel"), "missing cancel ack");
assert.ok(
  out.some((m) => m.type === "genAck" && m.command === "genPause" && m.requestId === 3),
  "missing pause ack after round",
);

console.log("PASS generation-c-smoke: deltas=", deltasBefore.length, "messages=", out.length);