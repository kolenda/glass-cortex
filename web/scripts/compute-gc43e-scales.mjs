/**
 * GC.4.3E — one-shot P99.5 scale profile from independent WASM capture.
 * Deterministic dog/cat reference set: short prompt prefixes and generated k.
 * Writes .gc/GC.4.3E-SCALES.json. Not used on the Play path.
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createWasmGenEngine } from "../src/generation/engine.ts";
import { rngFromHex } from "../src/generation/rng.ts";
import { sampleToken } from "../src/generation/sampler.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const repo = join(root, "..");
const wasmJs = join(repo, "public", "wasm", "glass-cortex.js");
const modelPath = join(repo, "public", "models", "stories260K", "stories260K.bin");
const tokPath = join(repo, "public", "models", "stories260K", "tok512.bin");
const outPath = join(repo, ".gc", "GC.4.3E-SCALES.json");

const DOG = "Once upon a time there was a little dog.";
const CAT = "Once upon a time there was a little cat.";
const SEED = "0000000000000001";
const SAMPLER = { temperature: 0.8, topK: 0, topP: 0.9, vocabSize: 512 };
const GEN_STEPS = 48;
const HEADS = 8;
const DIM = 64;
const LAYERS = 5;

function copyNumbers(value) {
  if (Array.isArray(value)) return value.map((n) => Number(n));
  if (value && typeof value.size === "function") {
    const out = [];
    for (let i = 0; i < value.size(); i++) out.push(Number(value.get(i)));
    return out;
  }
  return Array.from(value ?? [], (n) => Number(n));
}

function percentileAbs(samples, p) {
  const vals = samples.filter((v) => Number.isFinite(v)).map((v) => Math.abs(v)).sort((a, b) => a - b);
  if (vals.length === 0) return 1;
  const idx = Math.min(vals.length - 1, Math.max(0, Math.ceil(p * vals.length) - 1));
  return Math.max(vals[idx], 1e-8);
}

function rms(buf) {
  if (!buf || buf.length === 0) return 0;
  let s = 0;
  for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
  return Math.sqrt(s / buf.length);
}

function maxAbs(buf) {
  let m = 0;
  for (let i = 0; i < buf.length; i++) m = Math.max(m, Math.abs(buf[i]));
  return m;
}

function softmaxMax(logits) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  let denom = 0;
  const exp = new Float64Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    exp[i] = Math.exp(logits[i] - max);
    denom += exp[i];
  }
  let pmax = 0;
  for (let i = 0; i < logits.length; i++) pmax = Math.max(pmax, exp[i] / denom);
  return pmax;
}

function sliceDesc(cap, layer, stage, head = -1) {
  const d =
    cap.descriptors.find((x) => x.layer === layer && x.stage === stage && x.head === head) ??
    cap.descriptors.find((x) => x.layer === layer && x.stage === stage && (head < 0 || x.head < 0));
  if (!d) return null;
  if (head >= 0 && d.head < 0 && (stage === 7 || stage === 8)) {
    const w = d.cols;
    return cap.values.subarray(d.offsetFloats + head * w, d.offsetFloats + head * w + w);
  }
  return cap.values.subarray(d.offsetFloats, d.offsetFloats + d.rows * d.cols);
}

const imported = await import(pathToFileURL(wasmJs).href);
const create = imported.default ?? imported.createGlassCortexModule;
const mod = await create({
  locateFile: (p) => (p.endsWith(".wasm") ? pathToFileURL(join(repo, "public", "wasm", "glass-cortex.wasm")).href : p),
});
const modelBuf = readFileSync(modelPath);
const tokBuf = readFileSync(tokPath);
{
  const m = mod._malloc(modelBuf.byteLength);
  const t = mod._malloc(tokBuf.byteLength);
  mod.HEAPU8.set(modelBuf, m);
  mod.HEAPU8.set(tokBuf, t);
  const err = mod.initEngine(m, modelBuf.byteLength, t, tokBuf.byteLength);
  mod._free(m);
  mod._free(t);
  if (err) throw new Error(String(err));
}

function tokenize(text) {
  const opened = mod.openSession(text);
  if (opened.error) throw new Error(opened.error);
  const ids = copyNumbers(opened.ids);
  mod.closeSession(opened.sessionId);
  return ids;
}

function captureAll(engine) {
  const n = engine.nTokens();
  const frames = [];
  for (let p = 0; p < n; p++) frames.push(engine.capture(p));
  return frames;
}

function generateSide(prompt) {
  const engine = createWasmGenEngine(mod);
  const ids = tokenize(prompt);
  const primed = engine.prime(ids);
  if (!primed.ok) throw new Error(primed.error);
  let rng = rngFromHex(SEED);
  const generated = [];
  for (let k = 0; k < GEN_STEPS; k++) {
    const logits = engine.endLogits();
    const draw = sampleToken(logits, rng, SAMPLER);
    rng = draw.rngAfter;
    if (draw.tokenId === 1) break;
    const proposed = engine.propose(draw.tokenId);
    if (!proposed.ok) throw new Error(proposed.error);
    const committed = engine.commit(draw.tokenId);
    if (!committed.ok) throw new Error(committed.error);
    generated.push(draw.tokenId);
  }
  const frames = captureAll(engine);
  engine.close();
  return { promptIds: ids, generated, frames };
}

const pops = {
  residualSigned: [],
  residualDelta: [],
  residualRms: [],
  residualDeltaRms: [],
  blockDeltaRms: [],
  embeddingRms: [],
  embeddingDeltaRms: [],
  finalRms: [],
  finalDeltaRms: [],
  predictionMax: [],
  predictionDelta: [],
  stageRms: Object.fromEntries([...Array(18).keys()].map((s) => [String(s), []])),
  stageDeltaRms: Object.fromEntries([...Array(18).keys()].map((s) => [String(s), []])),
  scoresRowRms: [],
  scoresDeltaRms: [],
  probsRowMax: [],
  probsDelta: [],
  contrib: [],
  contribDelta: [],
  prefix: [],
  prefixDelta: [],
};

function pushStagePops(capA, capB) {
  for (let L = 0; L < LAYERS; L++) {
    const xA = sliceDesc(capA, L, 17);
    const xB = capB ? sliceDesc(capB, L, 17) : null;
    const inA = sliceDesc(capA, L, 0);
    const inB = capB ? sliceDesc(capB, L, 0) : null;
    if (xA) {
      for (let i = 0; i < xA.length; i++) pops.residualSigned.push(xA[i]);
      pops.residualRms.push(rms(xA));
      if (inA && inA.length === xA.length) {
        const diff = new Float32Array(xA.length);
        for (let i = 0; i < xA.length; i++) diff[i] = xA[i] - inA[i];
        pops.blockDeltaRms.push(rms(diff));
      }
    }
    if (xA && xB && xA.length === xB.length) {
      for (let i = 0; i < xA.length; i++) {
        pops.residualSigned.push(xB[i]);
        pops.residualDelta.push(xB[i] - xA[i]);
      }
      pops.residualRms.push(rms(xB));
      pops.residualDeltaRms.push(rms(xB) - rms(xA));
      if (inA && inB) {
        const dA = new Float32Array(xA.length);
        const dB = new Float32Array(xB.length);
        for (let i = 0; i < xA.length; i++) {
          dA[i] = xA[i] - inA[i];
          dB[i] = xB[i] - inB[i];
        }
        pops.blockDeltaRms.push(rms(dB) - rms(dA));
      }
    }
    for (let stage = 0; stage <= 17; stage++) {
      if (stage === 7 || stage === 8) continue;
      const a = sliceDesc(capA, L, stage);
      const b = capB ? sliceDesc(capB, L, stage) : null;
      if (a) pops.stageRms[String(stage)].push(rms(a));
      if (a && b) {
        pops.stageRms[String(stage)].push(rms(b));
        pops.stageDeltaRms[String(stage)].push(rms(b) - rms(a));
      }
    }
    for (let h = 0; h < HEADS; h++) {
      const sA = sliceDesc(capA, L, 7, h);
      const pA = sliceDesc(capA, L, 8, h);
      const sB = capB ? sliceDesc(capB, L, 7, h) : null;
      const pB = capB ? sliceDesc(capB, L, 8, h) : null;
      if (sA) pops.scoresRowRms.push(rms(sA));
      if (pA) pops.probsRowMax.push(maxAbs(pA));
      if (sA && sB) {
        pops.scoresRowRms.push(rms(sB));
        pops.scoresDeltaRms.push(rms(sB) - rms(sA));
      }
      if (pA && pB) {
        pops.probsRowMax.push(maxAbs(pB));
        pops.probsDelta.push(maxAbs(pB) - maxAbs(pA));
      }
    }
    const woA = sliceDesc(capA, L, 10);
    const xWoA = sliceDesc(capA, L, 9);
    const woB = capB ? sliceDesc(capB, L, 10) : null;
    const xWoB = capB ? sliceDesc(capB, L, 9) : null;
    if (woA && xWoA) {
      const tile = mod.readWeightTile(6, L, 0, 64, 0, 64);
      const W = copyNumbers(tile.data);
      for (let j = 0; j < 64; j++) {
        let prefix = 0;
        for (let i = 0; i < 64; i++) {
          const c = Math.fround(Math.fround(xWoA[i]) * Math.fround(W[j * 64 + i]));
          pops.contrib.push(c);
          prefix = Math.fround(prefix + c);
          pops.prefix.push(prefix);
        }
      }
      if (woB && xWoB) {
        for (let j = 0; j < 64; j++) {
          let prefixA = 0;
          let prefixB = 0;
          for (let i = 0; i < 64; i++) {
            const cA = Math.fround(Math.fround(xWoA[i]) * Math.fround(W[j * 64 + i]));
            const cB = Math.fround(Math.fround(xWoB[i]) * Math.fround(W[j * 64 + i]));
            pops.contrib.push(cB);
            pops.contribDelta.push(cB - cA);
            prefixA = Math.fround(prefixA + cA);
            prefixB = Math.fround(prefixB + cB);
            pops.prefix.push(prefixB);
            pops.prefixDelta.push(prefixB - prefixA);
          }
        }
      }
    }
  }
  const embA = sliceDesc(capA, 0, 0);
  const embB = capB ? sliceDesc(capB, 0, 0) : null;
  if (embA) pops.embeddingRms.push(rms(embA));
  if (embA && embB) {
    pops.embeddingRms.push(rms(embB));
    pops.embeddingDeltaRms.push(rms(embB) - rms(embA));
  }
  const finA = sliceDesc(capA, -1, 18) ?? sliceDesc(capA, 4, 17);
  const finB = capB ? sliceDesc(capB, -1, 18) ?? sliceDesc(capB, 4, 17) : null;
  if (finA) pops.finalRms.push(rms(finA));
  if (finA && finB) {
    pops.finalRms.push(rms(finB));
    pops.finalDeltaRms.push(rms(finB) - rms(finA));
  }
  const logA = sliceDesc(capA, -1, 19);
  const logB = capB ? sliceDesc(capB, -1, 19) : null;
  if (logA) pops.predictionMax.push(softmaxMax(logA));
  if (logA && logB) {
    pops.predictionMax.push(softmaxMax(logB));
    pops.predictionDelta.push(softmaxMax(logB) - softmaxMax(logA));
  }
}

const dog = generateSide(DOG);
const cat = generateSide(CAT);
const n = Math.min(dog.frames.length, cat.frames.length);
for (let p = 0; p < n; p++) pushStagePops(dog.frames[p], cat.frames[p]);
for (let p = n; p < dog.frames.length; p++) pushStagePops(dog.frames[p], null);
for (let p = n; p < cat.frames.length; p++) pushStagePops(cat.frames[p], null);

const weightMax = {};
  const weightIds = [
  [0, "embed", 0, 512, 64],
  [2, "rmsAtt", 0, 64, 1],
  [3, "wq", 0, 64, 64],
  [4, "wk", 0, 32, 64],
  [5, "wv", 0, 32, 64],
  [6, "wo", 0, 64, 64],
  [7, "rmsFfn", 0, 64, 1],
  [8, "w1", 0, 172, 64],
  [9, "w2", 0, 64, 172],
  [10, "w3", 0, 172, 64],
  [11, "rmsFinal", 0, 64, 1],
];
for (const [id, name, r0, r1, cols] of weightIds) {
  let m = 0;
  const layers = id === 0 || id === 11 ? [0] : [0, 1, 2, 3, 4];
  for (const L of layers) {
    const tile = mod.readWeightTile(id, L, r0, r1, 0, cols);
    if (tile.error) continue;
    m = Math.max(m, maxAbs(copyNumbers(tile.data)));
  }
  weightMax[name] = m;
}

const P = 0.995;
const residualSignedM = percentileAbs([...pops.residualSigned, ...pops.residualDelta], P);
const profile = {
  version: 1,
  model: "stories260K",
  schemaVersion: 2,
  method: {
    percentile: 99.5,
    statistic: "P99.5 of absolute values",
    mapping: "u=log1p(40*min(1,|v|/max(M,1e-8)))/log(41)",
    reference: {
      prompts: [DOG, CAT],
      seedHex: SEED,
      sampler: SAMPLER,
      generatedSteps: GEN_STEPS,
      capture: "independent WASM capturePosition at every prefix p of prompt and generated tokens",
      pairing: "A/B/Δ share M; Δ included in the same population",
    },
    fallbackM: 1,
  },
  counts: {
    dogTokens: dog.frames.length,
    catTokens: cat.frames.length,
    dogGenerated: dog.generated.length,
    catGenerated: cat.generated.length,
    residualSigned: pops.residualSigned.length,
    residualDelta: pops.residualDelta.length,
  },
  M: {
    residualSigned: residualSignedM,
    residualRms: percentileAbs([...pops.residualRms, ...pops.residualDeltaRms], P),
    blockDeltaRms: percentileAbs(pops.blockDeltaRms, P),
    embeddingRms: percentileAbs([...pops.embeddingRms, ...pops.embeddingDeltaRms], P),
    finalRms: percentileAbs([...pops.finalRms, ...pops.finalDeltaRms], P),
    predictionMax: 1,
    predictionDelta: 1,
    scoresRowRms: percentileAbs([...pops.scoresRowRms, ...pops.scoresDeltaRms], P),
    probsRowMax: 1,
    contrib: percentileAbs([...pops.contrib, ...pops.contribDelta], P),
    prefix: percentileAbs([...pops.prefix, ...pops.prefixDelta], P),
    stageRms: Object.fromEntries(
      Object.keys(pops.stageRms).map((s) => [
        s,
        percentileAbs([...pops.stageRms[s], ...pops.stageDeltaRms[s]], P),
      ]),
    ),
    weights: weightMax,
  },
  units: {
    residualSigned: "activation",
    residualRms: "RMS",
    blockDeltaRms: "RMS(stage17-stage0)",
    embeddingRms: "RMS",
    finalRms: "RMS",
    predictionMax: "probability",
    predictionDelta: "probability points",
    scoresRowRms: "RMS",
    probsRowMax: "probability",
    contrib: "FP32 x*W",
    prefix: "FP32 prefix sum",
    stageRms: "RMS",
    weights: "parameter",
  },
};

mkdirSync(dirname(outPath), { recursive: true });
writeFileSync(outPath, JSON.stringify(profile, null, 2));
console.log(JSON.stringify({ outPath, M: profile.M, counts: profile.counts }, null, 2));
