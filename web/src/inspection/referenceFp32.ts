/**
 * Independent FP32 reference kernels for verification scripts only.
 * Do not import from operationTrace.ts (UI path).
 */

export function r32(x: number): number {
  return Math.fround(x);
}

export function refLinearRow(Wrow: ArrayLike<number>, x: ArrayLike<number>): { terms: number[]; prefixes: number[]; sum: number } {
  const terms: number[] = [];
  const prefixes: number[] = [0];
  let sum = 0;
  for (let i = 0; i < x.length; i++) {
    const c = r32(r32(Wrow[i]) * r32(x[i]));
    terms.push(c);
    sum = r32(sum + c);
    prefixes.push(sum);
  }
  return { terms, prefixes, sum };
}

const EPS = 1e-5;

export function refRmsnormScalar(x: ArrayLike<number>, weight: ArrayLike<number>, j: number): number {
  let ss = 0;
  for (let i = 0; i < x.length; i++) ss = r32(ss + r32(x[i] * x[i]));
  ss = r32(ss / x.length);
  const r = r32(1 / Math.sqrt(r32(ss + EPS)));
  return r32(r32(weight[j]) * r32(r * r32(x[j])));
}

export function refRopePair(a: number, b: number, pos: number, headDim: number): [number, number] {
  const freq = r32(1 / Math.pow(10000, headDim / 8));
  const val = r32(pos * freq);
  const c = r32(Math.cos(val));
  const s = r32(Math.sin(val));
  return [r32(r32(a) * c - r32(b) * s), r32(r32(a) * s + r32(b) * c)];
}

export function refDot(q: ArrayLike<number>, k: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < q.length; i++) s = r32(s + r32(q[i] * k[i]));
  return r32(s / Math.sqrt(8));
}

export function refSoftmaxAt(scores: ArrayLike<number>, len: number, index: number): { prob: number; max: number; denom: number } {
  let max = scores[0];
  for (let i = 1; i < len; i++) if (scores[i] > max) max = scores[i];
  let denom = 0;
  const exps: number[] = [];
  for (let i = 0; i < len; i++) {
    const e = Math.exp(scores[i] - max);
    exps.push(e);
    denom += e;
  }
  if (denom <= 0) return { prob: 1 / len, max, denom: len };
  return { prob: exps[index] / denom, max, denom };
}

export function refSilu(g: number): number {
  const x = r32(g);
  const e = r32(Math.exp(-x));
  const sig = r32(1 / r32(1 + e));
  return r32(x * sig);
}

export function refAdd(a: number, b: number): number {
  return r32(r32(a) + r32(b));
}

export function refMultiply(a: number, b: number): number {
  return r32(r32(a) * r32(b));
}

export function kvHeadForQueryHead(h: number): number {
  return Math.floor(h / 2);
}

export function headFromFlatIndex(i: number): { h: number; d: number } {
  return { h: Math.floor(i / 8), d: i % 8 };
}

export function refHeadOutputSum(
  probs: ArrayLike<number>,
  h: number,
  w: number,
  p: number,
  vAtT: (t: number) => number,
  d: number,
): { terms: number[]; prefixes: number[]; sum: number } {
  const terms: number[] = [];
  const prefixes: number[] = [0];
  let sum = 0;
  for (let t = 0; t <= p; t++) {
    const term = refMultiply(probs[h * w + t], vAtT(t));
    terms.push(term);
    sum = r32(sum + term);
    prefixes.push(sum);
  }
  return { terms, prefixes, sum };
}

export function tolOk(a: number, b: number): boolean {
  return Math.abs(a - b) <= 1e-5 + 1e-5 * Math.abs(b);
}

export function tolWasmOk(a: number, b: number): boolean {
  return Math.abs(a - b) <= 1e-4 + 1e-4 * Math.abs(b);
}