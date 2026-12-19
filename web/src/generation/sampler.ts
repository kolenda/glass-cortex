import { randomF32, type RngState } from "./rng.ts";
import type { SamplerConfig } from "./types.ts";

export const SAMPLER_VERSION = 1;

export type { SamplerConfig };

export interface SampleResult {
  readonly tokenId: number;
  readonly rngAfter: RngState;
  readonly source: "greedy" | "sample";
  readonly drew: boolean;
  readonly samplerVersion: number;
  readonly samplerConfig: Readonly<SamplerConfig>;
}

interface ProbIndex {
  prob: number;
  index: number;
}

function validateConfig(config: SamplerConfig, logits: Float32Array): void {
  if (config.vocabSize !== logits.length) {
    throw new Error(`vocabSize ${config.vocabSize} does not match logits length ${logits.length}`);
  }
  const t = config.temperature;
  if (t === 0) {
    return;
  }
  if (!(t > 0) || Number.isNaN(t)) {
    throw new Error(`invalid temperature: ${config.temperature}`);
  }
}

function softmaxF32(scaled: Float32Array): void {
  const n = scaled.length;
  let maxVal = scaled[0];
  for (let i = 1; i < n; i++) {
    if (scaled[i] > maxVal) {
      maxVal = scaled[i];
    }
  }
  let sum = 0;
  for (let i = 0; i < n; i++) {
    scaled[i] = Math.fround(Math.exp(scaled[i] - maxVal));
    sum += scaled[i];
  }
  if (sum <= 0) {
    const uni = n > 0 ? Math.fround(1 / n) : 0;
    for (let i = 0; i < n; i++) {
      scaled[i] = uni;
    }
    return;
  }
  for (let i = 0; i < n; i++) {
    scaled[i] = Math.fround(scaled[i] / sum);
  }
}

function argmaxStrict(probs: Float32Array): number {
  let best = 0;
  let bestP = probs[0];
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > bestP) {
      best = i;
      bestP = probs[i];
    }
  }
  return best;
}

function sortProbIndices(indices: ProbIndex[]): void {
  indices.sort((a, b) => {
    if (a.prob > b.prob) {
      return -1;
    }
    if (a.prob < b.prob) {
      return 1;
    }
    return a.index - b.index;
  });
}

function sampleMult(probs: Float32Array, coin: number): number {
  const n = probs.length;
  let cdf = 0;
  for (let i = 0; i < n; i++) {
    cdf += probs[i];
    if (coin < cdf) {
      return i;
    }
  }
  return n - 1;
}

function applyTopK(probs: Float32Array, topK: number): Float32Array {
  const n = probs.length;
  const entries: ProbIndex[] = [];
  for (let i = 0; i < n; i++) {
    entries.push({ prob: probs[i], index: i });
  }
  sortProbIndices(entries);
  const kept = entries.slice(0, topK);
  const out = new Float32Array(n);
  let sum = 0;
  for (const { prob, index } of kept) {
    out[index] = prob;
    sum += prob;
  }
  if (sum <= 0) {
    const uni = Math.fround(1 / kept.length);
    for (const { index } of kept) {
      out[index] = uni;
    }
    return out;
  }
  for (const { index } of kept) {
    out[index] = Math.fround(out[index] / sum);
  }
  return out;
}

function applyTopP(probs: Float32Array, topP: number, coin: number): number {
  const n = probs.length;
  const cutoff = (1 - topP) / (n - 1);
  const candidates: ProbIndex[] = [];
  for (let i = 0; i < n; i++) {
    if (probs[i] >= cutoff) {
      candidates.push({ prob: probs[i], index: i });
    }
  }
  if (candidates.length === 0) {
    let best = 0;
    let bestP = probs[0];
    for (let i = 1; i < n; i++) {
      if (probs[i] > bestP) {
        best = i;
        bestP = probs[i];
      }
    }
    candidates.push({ prob: bestP, index: best });
  }
  if (candidates.length === 1) {
    return candidates[0].index;
  }
  sortProbIndices(candidates);
  let cumulativeProb = 0;
  let lastIdx = candidates.length - 1;
  for (let i = 0; i < candidates.length; i++) {
    cumulativeProb += candidates[i].prob;
    if (cumulativeProb > topP) {
      lastIdx = i;
      break;
    }
  }
  const r = coin * cumulativeProb;
  let cdf = 0;
  for (let i = 0; i <= lastIdx; i++) {
    cdf += candidates[i].prob;
    if (r < cdf) {
      return candidates[i].index;
    }
  }
  return candidates[lastIdx].index;
}

export function sampleToken(
  logits: Float32Array,
  rng: RngState,
  config: SamplerConfig,
): SampleResult {
  validateConfig(config, logits);
  const frozenConfig = Object.freeze({ ...config });
  if (config.temperature === 0) {
    const tokenId = argmaxStrict(logits);
    return {
      tokenId,
      rngAfter: rng,
      source: "greedy",
      drew: false,
      samplerVersion: SAMPLER_VERSION,
      samplerConfig: frozenConfig,
    };
  }

  const scaled = logits.slice();
  for (let i = 0; i < scaled.length; i++) {
    scaled[i] = Math.fround(scaled[i] / config.temperature);
  }
  softmaxF32(scaled);

  let probs = scaled;
  const { topK, topP, vocabSize } = config;
  if (topK > 0 && topK < vocabSize) {
    probs = applyTopK(scaled, topK);
  }

  const { state: rngAfter, coin } = randomF32(rng);

  let tokenId: number;
  if (topP > 0 && topP < 1 && probs.length >= 2) {
    tokenId = applyTopP(probs, topP, coin);
  } else {
    tokenId = sampleMult(probs, coin);
  }

  return {
    tokenId,
    rngAfter,
    source: "sample",
    drew: true,
    samplerVersion: SAMPLER_VERSION,
    samplerConfig: frozenConfig,
  };
}