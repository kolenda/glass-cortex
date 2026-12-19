import test from "node:test";
import assert from "node:assert/strict";
import { rngFromHex, rngFromSeed, rngStep, rngToHex } from "./rng.ts";
import { SAMPLER_VERSION, sampleToken } from "./sampler.ts";

const REFERENCE = [
  { hex: "0000000002000001", u32: 0x47e4ce4b },
  { hex: "0004004000802801", u32: 0xabcfa6a8 },
  { hex: "000d004003202803", u32: 0xb9d10d8f },
];

test("xorshift64* reference sequence for seed 1", () => {
  let state = rngFromSeed(1n);
  for (const row of REFERENCE) {
    const step = rngStep(state);
    assert.equal(rngToHex(step.state), row.hex);
    assert.equal(step.u32, row.u32);
    state = step.state;
  }
});

test("rng rejects zero seed", () => {
  assert.throws(() => rngFromSeed(0n), /non-zero/);
});

test("greedy argmax breaks ties by smaller token id", () => {
  const logits = new Float32Array([1, 1, 0.5]);
  const cfg = { temperature: 0, topK: 0, topP: 0, vocabSize: 3 };
  const r = sampleToken(logits, rngFromSeed(1n), cfg);
  assert.equal(r.tokenId, 0);
  assert.equal(r.source, "greedy");
  assert.equal(r.drew, false);
});

test("temperature zero leaves rng hex unchanged", () => {
  const logits = new Float32Array([0, 2, 1]);
  const rng = rngFromSeed(99n);
  const hexBefore = rngToHex(rng);
  const r = sampleToken(logits, rng, { temperature: 0, topK: 0, topP: 0, vocabSize: 3 });
  assert.equal(rngToHex(r.rngAfter), hexBefore);
});

test("positive temperature advances rng by one step", () => {
  const logits = new Float32Array([0, 1, 2]);
  const rng = rngFromSeed(1n);
  const stepped = rngStep(rng);
  const r = sampleToken(logits, rng, { temperature: 1, topK: 0, topP: 0, vocabSize: 3 });
  assert.equal(rngToHex(r.rngAfter), rngToHex(stepped.state));
  assert.equal(r.drew, true);
});

test("sampleToken does not mutate input logits", () => {
  const logits = new Float32Array([3, 1, 4]);
  const snapshot = Float32Array.from(logits);
  sampleToken(logits, rngFromSeed(2n), { temperature: 1, topK: 0, topP: 0, vocabSize: 3 });
  for (let i = 0; i < logits.length; i++) {
    assert.equal(logits[i], snapshot[i]);
  }
});

test("deterministic sampling for identical logits and rng", () => {
  const cfg = { temperature: 1, topK: 0, topP: 0, vocabSize: 4 };
  const a = new Float32Array([0.1, 2, 0.5, -1]);
  const b = new Float32Array([0.1, 2, 0.5, -1]);
  const r1 = sampleToken(a, rngFromSeed(42n), cfg);
  const r2 = sampleToken(b, rngFromSeed(42n), cfg);
  assert.equal(r1.tokenId, r2.tokenId);
  assert.equal(rngToHex(r1.rngAfter), rngToHex(r2.rngAfter));
});

test("top-p equal masses prefer smaller id at same probability mass", () => {
  const logits = new Float32Array([0, 0]);
  const cfg = { temperature: 1, topK: 0, topP: 0.5, vocabSize: 2 };
  const rng = rngFromSeed(1n);
  const stepped = rngStep(rng);
  const coin = (stepped.u32 >>> 8) / 16777216;
  assert.ok(coin < 0.5);
  const r = sampleToken(logits, rng, cfg);
  assert.equal(r.tokenId, 0);
});

test("topK === 1 consumes rng coin", () => {
  const logits = new Float32Array([-5, 10, -5]);
  const rng = rngFromSeed(1n);
  const stepped = rngStep(rng);
  const r = sampleToken(logits, rng, { temperature: 1, topK: 1, topP: 0, vocabSize: 3 });
  assert.equal(rngToHex(r.rngAfter), rngToHex(stepped.state));
});

test("very small top-p still leaves at least one candidate", () => {
  const logits = new Float32Array(8).fill(-20);
  logits[7] = 5;
  const cfg = { temperature: 1, topK: 0, topP: 1e-12, vocabSize: 8 };
  assert.doesNotThrow(() => sampleToken(logits, rngFromSeed(5n), cfg));
  const r = sampleToken(logits, rngFromSeed(5n), cfg);
  assert.ok(r.tokenId >= 0 && r.tokenId < 8);
});

test("invalid temperature rejects without rng change", () => {
  const logits = new Float32Array([1, 2]);
  const rng = rngFromSeed(3n);
  const hex = rngToHex(rng);
  assert.throws(
    () => sampleToken(logits, rng, { temperature: -1, topK: 0, topP: 0, vocabSize: 2 }),
    /temperature/,
  );
  assert.throws(
    () => sampleToken(logits, rng, { temperature: Number.NaN, topK: 0, topP: 0, vocabSize: 2 }),
    /temperature/,
  );
  assert.equal(rngToHex(rng), hex);
});

test("sampler records version and frozen config on result", () => {
  const cfg = { temperature: 1, topK: 2, topP: 0.9, vocabSize: 3 };
  const r = sampleToken(new Float32Array([1, 2, 3]), rngFromSeed(4n), cfg);
  assert.equal(r.samplerVersion, SAMPLER_VERSION);
  assert.equal(r.samplerConfig.temperature, 1);
  assert.equal(r.samplerConfig.topK, 2);
  assert.throws(() => {
    r.samplerConfig.temperature = 0;
  });
});

test("independent rng on A and B from same seed", () => {
  const cfg = { temperature: 1, topK: 0, topP: 0, vocabSize: 3 };
  const logitsA = new Float32Array([1, 0, 0]);
  const logitsB = new Float32Array([0, 1, 0]);
  const rngA = rngFromSeed(1n);
  const rngB = rngFromSeed(1n);
  assert.equal(rngToHex(rngA), rngToHex(rngB));
  const a = sampleToken(logitsA, rngA, cfg);
  assert.equal(rngToHex(rngB), rngToHex(rngFromSeed(1n)));
  const b = sampleToken(logitsB, rngB, cfg);
  assert.equal(rngToHex(a.rngAfter), rngToHex(b.rngAfter));
  const a2 = sampleToken(logitsA, rngA, cfg);
  const b2 = sampleToken(logitsB, rngB, cfg);
  assert.equal(rngToHex(a2.rngAfter), rngToHex(b2.rngAfter));
});