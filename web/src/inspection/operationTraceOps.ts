import { f32, fp32Cos, fp32Exp, fp32Pow, fp32Sin, fp32Sqrt, linearTerm } from "./fp32";
import { softmaxDistribution } from "./distribution";
import { MODEL_DIMS } from "./operationGraph";
import {
  activationSlice,
  headFromFlatIndex,
  kvHeadForQueryHead,
  readScalar,
  type EvalContext,
  type KvSliceReader,
  type TensorRef,
  type WeightTileReader,
} from "./tensorResolver";
import type { OperationTrace, TraceOperand, TraceProvenance, TraceServices, TraceStep } from "./operationTrace";
import type { PositionSnapshot, SessionInfo } from "./types";
import { GC_WEIGHT_TOKEN_EMBED, GC_WEIGHT_W1, GC_WEIGHT_W2, GC_WEIGHT_W3, GC_WEIGHT_WK, GC_WEIGHT_WO, GC_WEIGHT_WQ, GC_WEIGHT_WV } from "./types";

const EPS = 1e-5;
const HEAD = 8;

/** K/V capture and WK/WV weights use kv-head layout (32 rows), not query flat h*8+d. */
export function physicalKvIndex(flatQueryIndex: number): number {
  const { h, d } = headFromFlatIndex(flatQueryIndex);
  return kvHeadForQueryHead(h) * HEAD + d;
}

function withPrecision(captured: number | null, reconstructed: number, ref: TensorRef): OperationTrace["precision"] {
  if (captured == null) return undefined;
  const absErr = Math.abs(f32(captured) - reconstructed);
  return { absErr, relErr: absErr / Math.max(1e-12, Math.abs(captured)) };
}

export function linearRowTrace(
  snap: PositionSnapshot,
  layer: number,
  inputStage: number,
  weightId: number,
  outRow: number,
  inDim: number,
  services: TraceServices,
  outStage: number,
  captureIndex?: number,
): OperationTrace {
  const x = activationSlice(snap, layer, inputStage);
  const capIdx = captureIndex ?? outRow;
  const readIdx = outStage === 3 || outStage === 4 ? physicalKvIndex(capIdx) : capIdx;
  const captured = readScalar(snap, layer, outStage, readIdx);
  const wTile = services.readWeight(weightId, layer, outRow, outRow + 1, 0, inDim);
  if ("error" in wTile) {
    return { resultRef: { layer, stage: outStage, index: outRow }, resultValue: NaN, operands: [], steps: [], error: wTile.error };
  }
  if (!x) {
    return { resultRef: { layer, stage: outStage, index: outRow }, resultValue: NaN, operands: [], steps: [], error: "missing input activation" };
  }
  const terms: number[] = [];
  const prefixes: number[] = [0];
  let sum = f32(0);
  const operands: TraceOperand[] = [];
  const steps: TraceStep[] = [];
  for (let i = 0; i < inDim; i++) {
    const prod = linearTerm(x[i], wTile[i]);
    terms.push(prod);
    sum = f32(sum + prod);
    prefixes.push(sum);
    operands.push({ label: `x[${i}]·W[${outRow},${i}]`, ref: { layer, stage: inputStage, index: i }, value: prod, provenance: "Derived" });
  }
  const xCopy = new Float32Array(inDim);
  const wCopy = new Float32Array(inDim);
  for (let i = 0; i < inDim; i++) {
    xCopy[i] = f32(x[i]);
    wCopy[i] = f32(wTile[i]);
  }
  return {
    resultRef: { layer, stage: outStage, index: capIdx },
    resultValue: captured ?? sum,
    captured: captured ?? undefined,
    reconstructed: sum,
    operands,
    steps,
    terms,
    prefixes,
    series: { x: xCopy, w: wCopy },
    precision: withPrecision(captured, sum, { layer, stage: outStage, index: capIdx }),
  };
}

export function headOutputTrace(snap: PositionSnapshot, layer: number, flatIndex: number, p: number, services: TraceServices): OperationTrace {
  const { h, d } = headFromFlatIndex(flatIndex);
  const kvH = kvHeadForQueryHead(h);
  const w = p + 1;
  const captured = readScalar(snap, layer, 9, flatIndex);
  const probs = activationSlice(snap, layer, 8);
  const vStage = activationSlice(snap, layer, 4);
  if (!probs || !vStage) {
    return { resultRef: { layer, stage: 9, index: flatIndex }, resultValue: NaN, operands: [], steps: [], error: "missing attention or value capture" };
  }
  const terms: number[] = [];
  const prefixes: number[] = [0];
  let sum = f32(0);
  const operands: TraceOperand[] = [];
  for (let t = 0; t <= p; t++) {
    const pht = f32(probs[h * w + t]);
    let vt: number;
    if (services.readKv) {
      const slice = services.readKv(layer, "V", kvH, t, t + 1, p);
      if ("error" in slice) {
        return { resultRef: { layer, stage: 9, index: flatIndex, t }, resultValue: NaN, operands: [], steps: [], error: slice.error };
      }
      vt = f32(slice[d]);
    } else if (t === p) {
      vt = f32(vStage[kvH * HEAD + d]);
    } else {
      return { resultRef: { layer, stage: 9, index: flatIndex, t }, resultValue: NaN, operands: [], steps: [], error: `V[t=${t}] requires KV read` };
    }
    const term = f32(pht * vt);
    terms.push(term);
    sum = f32(sum + term);
    prefixes.push(sum);
    operands.push({
      label: `P[h=${h},t=${t}]·V[t,kv=${kvH},d=${d}]`,
      ref: { layer, stage: 9, index: flatIndex, t },
      value: term,
      provenance: "Derived",
    });
  }
  return {
    resultRef: { layer, stage: 9, index: flatIndex },
    resultValue: captured ?? sum,
    captured: captured ?? undefined,
    reconstructed: sum,
    operands,
    steps: [],
    terms,
    prefixes,
    precision: withPrecision(captured, sum, { layer, stage: 9, index: flatIndex }),
  };
}

export function rmsnormTrace(snap: PositionSnapshot, layer: number, stage: number, outIndex: number, weightId: number, services: TraceServices): OperationTrace {
  const inputLayer = stage === 18 ? 4 : layer;
  const inputStage = stage === 1 ? 0 : stage === 12 ? 11 : stage === 18 ? 17 : 0;
  const scaleLayer = stage === 18 ? 0 : layer;
  const x = activationSlice(snap, inputLayer, inputStage);
  const scaleTile = services.readWeight(weightId, scaleLayer, outIndex, outIndex + 1, 0, 1);
  if ("error" in scaleTile) return { resultRef: { layer, stage, index: outIndex }, resultValue: NaN, operands: [], steps: [], error: scaleTile.error };
  if (!x) return { resultRef: { layer, stage, index: outIndex }, resultValue: NaN, operands: [], steps: [], error: "missing x" };
  let ss = 0;
  for (let i = 0; i < x.length; i++) ss = f32(ss + f32(x[i] * x[i]));
  ss = f32(ss / x.length);
  const r = f32(1 / fp32Sqrt(f32(ss + EPS)));
  const y = f32(scaleTile[0] * f32(r * x[outIndex]));
  const captured = readScalar(snap, layer, stage, outIndex);
  return {
    resultRef: { layer, stage, index: outIndex },
    resultValue: captured ?? y,
    captured: captured ?? undefined,
    reconstructed: y,
    operands: [{ label: `x[${outIndex}]`, ref: { layer: inputLayer, stage: inputStage, index: outIndex }, value: x[outIndex], provenance: "Captured" }],
    steps: [{ operator: "rmsnorm", label: `ss=${ss}, r=${r}`, value: r, provenance: "Derived" }],
    precision: withPrecision(captured, y, { layer, stage, index: outIndex }),
  };
}

export function rotatePairTrace(
  snap: PositionSnapshot,
  layer: number,
  preStage: number,
  postStage: number,
  flatIndex: number,
  pos: number,
  layout: "query" | "kv" = "query",
): OperationTrace {
  const { h, d } = headFromFlatIndex(flatIndex);
  const d0 = d % 2 === 0 ? d : d - 1;
  const pre = activationSlice(snap, layer, preStage);
  const phys = layout === "kv" ? physicalKvIndex(flatIndex) : h * HEAD + d;
  const base = layout === "kv" ? physicalKvIndex(h * HEAD + d0) : h * HEAD + d0;
  const captured = readScalar(snap, layer, postStage, phys);
  if (!pre) {
    return { resultRef: { layer, stage: postStage, index: flatIndex }, resultValue: NaN, operands: [], steps: [], error: "missing pre-RoPE" };
  }
  const a = f32(pre[base]);
  const b = f32(pre[base + 1]);
  const headDim = d0;
  const f = f32(1 / fp32Pow(10000, headDim / 8));
  const theta = f32(pos * f);
  const c = fp32Cos(theta);
  const s = fp32Sin(theta);
  const outEven = f32(f32(a) * c - f32(b) * s);
  const outOdd = f32(f32(a) * s + f32(b) * c);
  const reconstructed = d === d0 ? outEven : outOdd;
  return {
    resultRef: { layer, stage: postStage, index: flatIndex },
    resultValue: captured ?? reconstructed,
    captured: captured ?? undefined,
    reconstructed,
    operands: [
      { label: `a[d=${d0}]`, ref: { layer, stage: preStage, index: base }, value: a, provenance: "Captured" },
      { label: `b[d=${d0 + 1}]`, ref: { layer, stage: preStage, index: base + 1 }, value: b, provenance: "Captured" },
    ],
    steps: [{ operator: "rotatePair", label: `θ=${theta}`, provenance: "Derived" }],
    precision: withPrecision(captured, reconstructed, { layer, stage: postStage, index: flatIndex }),
  };
}

export function scoreAtTrace(snap: PositionSnapshot, layer: number, flatIndex: number, p: number, services: TraceServices): OperationTrace {
  const w = p + 1;
  const h = Math.floor(flatIndex / w);
  const t = flatIndex % w;
  const kvH = kvHeadForQueryHead(h);
  const q = activationSlice(snap, layer, 5);
  const captured = readScalar(snap, layer, 7, flatIndex);
  if (!q) return { resultRef: { layer, stage: 7, index: flatIndex }, resultValue: NaN, operands: [], steps: [], error: "missing Q" };
  if (t > p) return { resultRef: { layer, stage: 7, index: flatIndex }, resultValue: NaN, operands: [], steps: [], error: "t > p" };
  if (!services.readKv) return { resultRef: { layer, stage: 7, index: flatIndex }, resultValue: NaN, operands: [], steps: [], error: "KV required for scores" };
  const kSlice = services.readKv(layer, "K", kvH, t, t + 1, p);
  if ("error" in kSlice) return { resultRef: { layer, stage: 7, index: flatIndex }, resultValue: NaN, operands: [], steps: [], error: kSlice.error };
  const terms: number[] = [];
  const prefixes: number[] = [0];
  let sum = f32(0);
  const qOff = h * HEAD;
  for (let i = 0; i < HEAD; i++) {
    const term = f32(f32(q[qOff + i]) * f32(kSlice[i]));
    terms.push(term);
    sum = f32(sum + term);
    prefixes.push(sum);
  }
  const reconstructed = f32(sum / fp32Sqrt(HEAD));
  return {
    resultRef: { layer, stage: 7, index: flatIndex, t },
    resultValue: captured ?? reconstructed,
    captured: captured ?? undefined,
    reconstructed,
    operands: [],
    steps: [],
    terms,
    prefixes,
    precision: withPrecision(captured, reconstructed, { layer, stage: 7, index: flatIndex }),
  };
}

export function softmaxAtTrace(snap: PositionSnapshot, layer: number, flatIndex: number, p: number): OperationTrace {
  const w = p + 1;
  const h = Math.floor(flatIndex / w);
  const t = flatIndex % w;
  const scores = activationSlice(snap, layer, 7);
  const captured = readScalar(snap, layer, 8, flatIndex);
  if (!scores) return { resultRef: { layer, stage: 8, index: flatIndex }, resultValue: NaN, operands: [], steps: [], error: "missing scores" };
  const row: number[] = [];
  for (let ti = 0; ti < w; ti++) row.push(f32(scores[h * w + ti]));
  let max = row[0];
  for (let i = 1; i < w; i++) if (row[i] > max) max = row[i];
  let denom = 0;
  const exps: number[] = [];
  for (let i = 0; i < w; i++) {
    const e = fp32Exp(f32(row[i] - max));
    exps.push(e);
    denom = f32(denom + e);
  }
  let reconstructed: number;
  if (denom <= 0) reconstructed = f32(1 / w);
  else reconstructed = f32(exps[t] / denom);
  return {
    resultRef: { layer, stage: 8, index: flatIndex, t },
    resultValue: captured ?? reconstructed,
    captured: captured ?? undefined,
    reconstructed,
    operands: [{ label: `score[h=${h},t=${t}]`, ref: { layer, stage: 7, index: flatIndex }, value: row[t], provenance: "Captured" }],
    steps: [{ operator: "softmax", label: `denom=${denom}`, value: denom, provenance: "Derived" }],
    precision: withPrecision(captured, reconstructed, { layer, stage: 8, index: flatIndex }),
  };
}

export function addTrace(snap: PositionSnapshot, layer: number, stage: number, index: number): OperationTrace {
  const aStage = stage === 11 ? 0 : 11;
  const bStage = stage === 11 ? 10 : 16;
  const a = readScalar(snap, layer, aStage, index);
  const b = readScalar(snap, layer, bStage, index);
  const captured = readScalar(snap, layer, stage, index);
  if (a == null || b == null) {
    return { resultRef: { layer, stage, index }, resultValue: NaN, operands: [], steps: [], error: "missing addends" };
  }
  const reconstructed = f32(f32(a) + f32(b));
  return {
    resultRef: { layer, stage, index },
    resultValue: captured ?? reconstructed,
    captured: captured ?? undefined,
    reconstructed,
    operands: [
      { label: "residual", ref: { layer, stage: aStage, index }, value: a, provenance: "Captured" },
      { label: "branch", ref: { layer, stage: bStage, index }, value: b, provenance: "Captured" },
    ],
    steps: [{ operator: "add", label: "sum", value: reconstructed, provenance: "Derived" }],
    precision: withPrecision(captured, reconstructed, { layer, stage, index }),
  };
}

export function siluTrace(snap: PositionSnapshot, layer: number, gateIndex: number): OperationTrace {
  const g = readScalar(snap, layer, 13, gateIndex);
  if (g == null) return { resultRef: { layer, stage: 13, index: gateIndex }, resultValue: NaN, operands: [], steps: [], error: "missing gate" };
  const neg = f32(-g);
  const e = fp32Exp(neg);
  const sig = f32(1 / f32(1 + e));
  const silu = f32(f32(g) * sig);
  return {
    resultRef: { layer, stage: 13, index: gateIndex },
    resultValue: silu,
    reconstructed: silu,
    operands: [{ label: "gate", ref: { layer, stage: 13, index: gateIndex }, value: g, provenance: "Captured" }],
    steps: [
      { operator: "exp", label: `exp(-g)`, value: e, provenance: "Derived" },
      { operator: "sigmoid", label: "σ(g)", value: sig, provenance: "Derived" },
      { operator: "silu", label: "g·σ", value: silu, provenance: "Derived" },
    ],
  };
}

export function swigluTrace(snap: PositionSnapshot, layer: number, index: number): OperationTrace {
  const captured = readScalar(snap, layer, 15, index);
  const gate = readScalar(snap, layer, 13, index);
  const up = readScalar(snap, layer, 14, index);
  if (gate == null || up == null) {
    return { resultRef: { layer, stage: 15, index }, resultValue: NaN, operands: [], steps: [], error: "missing gate/up" };
  }
  const siluPart = siluTrace(snap, layer, index);
  const siluVal = siluPart.reconstructed ?? siluPart.resultValue;
  const reconstructed = f32(f32(siluVal) * f32(up));
  return {
    resultRef: { layer, stage: 15, index },
    resultValue: captured ?? reconstructed,
    captured: captured ?? undefined,
    reconstructed,
    operands: [
      { label: "SiLU(gate)", ref: { layer, stage: 13, index }, value: siluVal, provenance: "Derived" },
      { label: "up", ref: { layer, stage: 14, index }, value: up, provenance: "Captured" },
    ],
    steps: [{ operator: "multiply", label: "SiLU·Up", value: reconstructed, provenance: "Derived" }],
    precision: withPrecision(captured, reconstructed, { layer, stage: 15, index }),
  };
}

export function embeddingTrace(snap: PositionSnapshot, session: SessionInfo, p: number, dim: number): OperationTrace {
  const captured = readScalar(snap, 0, 0, dim);
  if (p < 0 || p >= session.ids.length) {
    return {
      resultRef: { layer: 0, stage: 0, index: dim },
      resultValue: NaN,
      operands: [],
      steps: [],
      error: "missing token id for embedding",
    };
  }
  const tokenId = session.ids[p];
  const label = session.tokenLabels[p] ?? `#${tokenId}`;
  return {
    resultRef: { layer: 0, stage: 0, index: dim },
    resultValue: captured ?? NaN,
    captured: captured ?? undefined,
    operands: [{ label: `ids[${p}]=${tokenId} (${label})`, ref: { layer: 0, stage: 0, index: dim }, value: tokenId, provenance: "Worker" }],
    steps: [{ operator: "gather", label: `E[${tokenId},${dim}]`, provenance: "Parameter" }],
    error: captured == null ? "no embedding capture" : undefined,
  };
}

export function logitTrace(snap: PositionSnapshot, logitId: number, services: TraceServices): OperationTrace {
  const x = activationSlice(snap, -1, 18);
  const captured = readScalar(snap, -1, 19, logitId);
  const wTile = services.readWeight(GC_WEIGHT_TOKEN_EMBED, 0, logitId, logitId + 1, 0, MODEL_DIMS.D);
  if ("error" in wTile) {
    return { resultRef: { layer: -1, stage: 19, index: logitId }, resultValue: NaN, operands: [], steps: [], error: wTile.error };
  }
  if (!x) {
    return { resultRef: { layer: -1, stage: 19, index: logitId }, resultValue: NaN, operands: [], steps: [], error: "missing final hidden" };
  }
  let sum = f32(0);
  const terms: number[] = [];
  const prefixes: number[] = [0];
  for (let i = 0; i < MODEL_DIMS.D; i++) {
    const c = f32(f32(wTile[i]) * f32(x[i]));
    terms.push(c);
    sum = f32(sum + c);
    prefixes.push(sum);
  }
  return {
    resultRef: { layer: -1, stage: 19, index: logitId },
    resultValue: captured ?? sum,
    captured: captured ?? undefined,
    reconstructed: sum,
    operands: [],
    steps: [],
    terms,
    prefixes,
    series: { x: x.slice(), w: Float32Array.from(wTile) },
    precision: withPrecision(captured, sum, { layer: -1, stage: 19, index: logitId }),
  };
}

export function probTrace(snap: PositionSnapshot, logitId: number): OperationTrace {
  const logits = activationSlice(snap, -1, 19) ?? activationSlice(snap, 4, 17);
  const desc = snap.descriptors.find((d) => d.stage === 19);
  const values = desc ? snap.values.subarray(desc.offsetFloats, desc.offsetFloats + 512) : logits;
  if (!values || values.length < 512) {
    return { resultRef: { layer: -1, stage: 19, index: logitId }, resultValue: NaN, operands: [], steps: [], error: "no logits" };
  }
  const dist = softmaxDistribution(values);
  const prob = dist.probs[logitId];
  let rank = 1;
  for (let i = 0; i < 512; i++) if (dist.probs[i] > prob) rank++;
  return {
    resultRef: { layer: -1, stage: 19, index: logitId },
    resultValue: prob,
    reconstructed: prob,
    operands: [{ label: `logit[${logitId}]`, ref: { layer: -1, stage: 19, index: logitId }, value: values[logitId], provenance: "Captured" }],
    steps: [
      { operator: "softmax", label: `max=${dist.max}`, value: dist.max, provenance: "Derived" },
      { operator: "rank", label: `rank=${rank}`, value: rank, provenance: "Derived" },
    ],
  };
}

export function dispatchTrace(
  snap: PositionSnapshot,
  session: SessionInfo,
  ctx: EvalContext,
  ref: TensorRef,
  services: TraceServices,
): OperationTrace {
  const layer = ref.layer;
  const stage = ref.stage;
  const idx = ref.index ?? 0;
  const p = ctx.p;

  if (ref.index != null && stage === 2) return linearRowTrace(snap, layer, 1, GC_WEIGHT_WQ, ref.index, MODEL_DIMS.D, services, 2);
  if (ref.index != null && stage === 3) {
    const wRow = physicalKvIndex(ref.index);
    return linearRowTrace(snap, layer, 1, GC_WEIGHT_WK, wRow, MODEL_DIMS.D, services, 3, ref.index);
  }
  if (ref.index != null && stage === 4) {
    const wRow = physicalKvIndex(ref.index);
    return linearRowTrace(snap, layer, 1, GC_WEIGHT_WV, wRow, MODEL_DIMS.D, services, 4, ref.index);
  }
  if (ref.index != null && stage === 10) return linearRowTrace(snap, layer, 9, GC_WEIGHT_WO, ref.index, MODEL_DIMS.D, services, 10);
  if (ref.index != null && stage === 13) return linearRowTrace(snap, layer, 12, GC_WEIGHT_W1, ref.index, MODEL_DIMS.D, services, 13);
  if (ref.index != null && stage === 14) return linearRowTrace(snap, layer, 12, GC_WEIGHT_W3, ref.index, MODEL_DIMS.D, services, 14);
  if (ref.index != null && stage === 16) return linearRowTrace(snap, layer, 15, GC_WEIGHT_W2, ref.index, MODEL_DIMS.F, services, 16);
  if (stage === 9 && ref.index != null) return headOutputTrace(snap, layer, ref.index, p, services);
  if (stage === 1 || stage === 12) return rmsnormTrace(snap, layer, stage, idx, stage === 1 ? 2 : 7, services);
  if (stage === 18) return rmsnormTrace(snap, -1, stage, idx, 11, services);
  if (stage === 5 && ref.index != null) return rotatePairTrace(snap, layer, 2, 5, ref.index, p);
  if (stage === 6 && ref.index != null) return rotatePairTrace(snap, layer, 3, 6, ref.index, p, "kv");
  if (stage === 7 && ref.index != null) return scoreAtTrace(snap, layer, ref.index, p, services);
  if (stage === 8 && ref.index != null) return softmaxAtTrace(snap, layer, ref.index, p);
  if (stage === 11 && ref.index != null) return addTrace(snap, layer, 11, ref.index);
  if (stage === 17 && ref.index != null) return addTrace(snap, layer, 17, ref.index);
  if (stage === 15 && ref.index != null) return swigluTrace(snap, layer, ref.index);
  if (stage === 0 && ref.index != null) return embeddingTrace(snap, session, p, ref.index);
  if (stage === 19 && ref.index != null && ref.index < 512) return logitTrace(snap, ref.index, services);

  const captured = readScalar(snap, layer, stage, idx);
  return {
    resultRef: ref,
    resultValue: captured ?? NaN,
    captured: captured ?? undefined,
    operands: [],
    steps: [{ operator: "capture", label: "direct", provenance: "Captured" }],
    error: captured == null ? "no capture for this address" : undefined,
  };
}