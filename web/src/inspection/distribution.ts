/** Stable full-vocab softmax (FP64); separate from sampler temperature. */

export type SoftmaxDistribution = {
  max: number;
  logits: Float64Array;
  expShifted: Float64Array;
  denom: number;
  probs: Float64Array;
};

export function softmaxDistribution(logits: ArrayLike<number>): SoftmaxDistribution {
  const n = logits.length;
  let max = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = Number(logits[i]);
    if (v > max) max = v;
  }
  const expShifted = new Float64Array(n);
  let denom = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(Number(logits[i]) - max);
    expShifted[i] = e;
    denom += e;
  }
  const probs = new Float64Array(n);
  for (let i = 0; i < n; i++) probs[i] = expShifted[i] / denom;
  return { max, logits: Float64Array.from(logits, Number), expShifted, denom, probs };
}

export function top5FromDistribution(
  dist: SoftmaxDistribution,
  decode: (id: number) => string,
): { id: number; prob: number; label: string }[] {
  const idx = [...dist.probs.keys()].sort((a, b) => dist.probs[b] - dist.probs[a]).slice(0, 5);
  return idx.map((id) => ({
    id,
    prob: dist.probs[id],
    label: decode(id),
  }));
}

export function softmaxTop5FromLogits(
  logits: ArrayLike<number>,
  decode: (id: number) => string,
): { id: number; prob: number; label: string }[] {
  return top5FromDistribution(softmaxDistribution(logits), decode);
}