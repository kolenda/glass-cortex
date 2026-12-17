import { softmaxDistribution } from "./distribution";
import { physicalKvIndex } from "./operationTraceOps";
import type { OperationTrace } from "./operationTrace";
import {
  kvHeadForQueryHead,
  refAdd,
  refDot,
  refLinearRow,
  refMultiply,
  refRopePair,
  refSilu,
  refSoftmaxAt,
  r32,
  tolOk,
  tolWasmOk,
} from "./referenceFp32";
import { compareTraces } from "./traceCompare";
import { tilesAtBlockSize } from "./tensorTiles";
import type { KvSliceReader, WeightTileReader } from "./tensorResolver";
import type { PositionSnapshot } from "./types";
import { validateSnapshot } from "./validateSnapshot";
import {
  GC_WEIGHT_RMS_ATT,
  GC_WEIGHT_RMS_FFN,
  GC_WEIGHT_RMS_FINAL,
  GC_WEIGHT_TOKEN_EMBED,
  GC_WEIGHT_W1,
  GC_WEIGHT_W2,
  GC_WEIGHT_W3,
  GC_WEIGHT_WCLS,
  GC_WEIGHT_WK,
  GC_WEIGHT_WO,
  GC_WEIGHT_WQ,
  GC_WEIGHT_WV,
} from "./types";

const D = 64;
const F = 172;
const RMS_EPS = 1e-5;

export type VerifyMismatch = {
  op: string;
  label: string;
  kind: "capture" | "ref" | "term" | "prefix" | "assert";
  message: string;
  expected?: number;
  actual?: number;
};

export type VerifyCoverageRow = {
  cases: number;
  maxCapErr: number;
  maxRefErr: number;
  maxPrefixErr: number;
};

export type VerifyReport = {
  ok: boolean;
  totalCases: number;
  mismatchCount: number;
  mismatches: VerifyMismatch[];
  coverage: Record<string, VerifyCoverageRow>;
  globalMax: { capture: number; ref: number; prefix: number; term: number };
};

type TraceFn = (
  sessionId: number,
  position: number,
  layer: number,
  stage: number,
  outputIndex: number,
  side: "A" | "B",
) => OperationTrace;

type SuiteInput = {
  runId: number;
  sessionIdA: number;
  sessionIdB: number;
  posB: number;
  idsA: number[];
  idsB: number[];
  lenA: number;
  loadCapture: (sessionId: number, position: number) => PositionSnapshot | { error: string };
  trace: TraceFn;
  readWeight: WeightTileReader;
  readKv: (sessionId: number) => KvSliceReader;
};

function sliceStage(snap: PositionSnapshot, layer: number, stage: number): Float32Array | null {
  const d = snap.descriptors.find((x) => x.layer === layer && x.stage === stage);
  if (!d) return null;
  return snap.values.subarray(d.offsetFloats, d.offsetFloats + d.rows * d.cols);
}

function scalar(snap: PositionSnapshot, layer: number, stage: number, idx: number): number | null {
  const s = sliceStage(snap, layer, stage);
  return s && idx >= 0 && idx < s.length ? s[idx] : null;
}

function refRmsAt(x: ArrayLike<number>, scale0: number, j: number): number {
  let ss = 0;
  for (let i = 0; i < x.length; i++) ss = r32(ss + r32(x[i] * x[i]));
  ss = r32(ss / x.length);
  const r = r32(1 / Math.sqrt(r32(ss + RMS_EPS)));
  return r32(r32(scale0) * r32(r * r32(x[j])));
}

export function runVerifyOperationsSuite(input: SuiteInput): VerifyReport {
  const r = {
    coverage: {} as Record<string, VerifyCoverageRow>,
    totalCases: 0,
    globalMax: { capture: 0, ref: 0, prefix: 0, term: 0 },
    mismatches: [] as VerifyMismatch[],
    mismatchCount: 0,
  };

  const fail = (op: string, label: string, kind: VerifyMismatch["kind"], message: string, expected?: number, actual?: number) => {
    r.mismatchCount++;
    if (r.mismatches.length < 80) r.mismatches.push({ op, label, kind, message, expected, actual });
  };

  const bump = (op: string, capErr = 0, refErr = 0, preErr = 0) => {
    if (!r.coverage[op]) r.coverage[op] = { cases: 0, maxCapErr: 0, maxRefErr: 0, maxPrefixErr: 0 };
    r.coverage[op].cases++;
    r.totalCases++;
    const row = r.coverage[op];
    row.maxCapErr = Math.max(row.maxCapErr, capErr);
    row.maxRefErr = Math.max(row.maxRefErr, refErr);
    row.maxPrefixErr = Math.max(row.maxPrefixErr, preErr);
    r.globalMax.capture = Math.max(r.globalMax.capture, capErr);
    r.globalMax.ref = Math.max(r.globalMax.ref, refErr);
    r.globalMax.prefix = Math.max(r.globalMax.prefix, preErr);
  };

  const checkCap = (trace: OperationTrace, op: string, label: string) => {
    if (trace.captured == null || trace.reconstructed == null) {
      fail(op, label, "capture", "missing captured/reconstructed");
      return;
    }
    const capErr = Math.abs(trace.captured - trace.reconstructed);
    if (!tolWasmOk(trace.captured, trace.reconstructed)) {
      fail(op, label, "capture", `cap≠recon err=${capErr}`, trace.captured, trace.reconstructed);
    }
    bump(op, capErr, 0, 0);
  };

  const checkTerms = (trace: OperationTrace, refTerms: number[], op: string, label: string) => {
    if (!trace.terms || trace.terms.length !== refTerms.length) {
      fail(op, label, "term", `term count ${trace.terms?.length} vs ${refTerms.length}`);
      return;
    }
    for (let i = 0; i < refTerms.length; i++) {
      const e = Math.abs(trace.terms[i] - refTerms[i]);
      r.globalMax.term = Math.max(r.globalMax.term, e);
      if (!tolOk(trace.terms[i], refTerms[i])) {
        fail(op, label, "term", `term[${i}]`, refTerms[i], trace.terms[i]);
      }
    }
    if (trace.prefixes) {
      let sum = 0;
      for (let i = 0; i < refTerms.length; i++) {
        sum = r32(sum + refTerms[i]);
        const pe = Math.abs(trace.prefixes[i + 1] - sum);
        bump(op, 0, 0, pe);
        if (!tolOk(trace.prefixes[i + 1], sum)) {
          fail(op, label, "prefix", `prefix[${i + 1}]`, sum, trace.prefixes[i + 1]);
        }
      }
    }
    bump(op, 0, 0, 0);
  };

  const snapCache = new Map<string, PositionSnapshot>();
  const capture = (sessionId: number, position: number): PositionSnapshot => {
    const key = `${sessionId}:${position}`;
    if (snapCache.has(key)) return snapCache.get(key)!;
    const loaded = input.loadCapture(sessionId, position);
    if ("error" in loaded) throw new Error(loaded.error);
    const v = validateSnapshot(loaded);
    if (!v.ok) throw new Error(v.error);
    snapCache.set(key, loaded);
    return loaded;
  };

  const readW = input.readWeight;
  const kvFor = (sessionId: number) => input.readKv(sessionId);

  const pMid = Math.floor(input.lenA / 2);
  const positionsA = [0, pMid, input.lenA - 1];
  const layers = [0, 2, 4];
  const gqaHeads = [0, 1, 2, 3, 7];
  const dimsEdge = [0, 7];
  const linearIdx = [0, 28, 63];

  for (const p of positionsA) {
    const snap = capture(input.sessionIdA, p);
    for (const L of layers) {
      for (const stage of [1, 12] as const) {
        const inStage = stage === 1 ? 0 : 11;
        const wid = stage === 1 ? GC_WEIGHT_RMS_ATT : GC_WEIGHT_RMS_FFN;
        for (const j of [0, 31, 63]) {
          const trace = input.trace(input.sessionIdA, p, L, stage, j, "A");
          const x = sliceStage(snap, L, inStage);
          const scale = readW(wid, L, j, j + 1, 0, 1);
          if ("error" in scale) {
            fail("rmsnorm", `L${L}s${stage}`, "assert", scale.error);
            continue;
          }
          if (!x) {
            fail("rmsnorm", `L${L}`, "assert", "no x");
            continue;
          }
          const ref = refRmsAt(x, scale[0], j);
          if (!tolOk(ref, trace.reconstructed ?? NaN)) fail("rmsnorm", `j${j}`, "ref", "rms ref", ref, trace.reconstructed);
          checkCap(trace, "rmsnorm", `L${L}s${stage}j${j}`);
          bump("rmsnorm", 0, Math.abs(ref - (trace.reconstructed ?? 0)), 0);
        }
      }

      const linearOps = [
        { name: "linear_q", stage: 2, w: GC_WEIGHT_WQ, inStage: 1, inDim: D, rows: 64, pick: (h: number, d: number) => h * 8 + d },
        { name: "linear_k", stage: 3, w: GC_WEIGHT_WK, inStage: 1, inDim: D, rows: 32, pick: (h: number, d: number) => h * 8 + d },
        { name: "linear_v", stage: 4, w: GC_WEIGHT_WV, inStage: 1, inDim: D, rows: 32, pick: (h: number, d: number) => h * 8 + d },
        { name: "linear_wo", stage: 10, w: GC_WEIGHT_WO, inStage: 9, inDim: D, rows: 64, pick: (_h: number, j: number) => j },
        { name: "linear_gate", stage: 13, w: GC_WEIGHT_W1, inStage: 12, inDim: D, rows: F, pick: (_h: number, j: number) => j },
        { name: "linear_up", stage: 14, w: GC_WEIGHT_W3, inStage: 12, inDim: D, rows: F, pick: (_h: number, j: number) => j },
        { name: "linear_down", stage: 16, w: GC_WEIGHT_W2, inStage: 15, inDim: F, rows: 64, pick: (_h: number, j: number) => j },
      ];
      for (const op of linearOps) {
        const indices = [
          ...new Set(
            [...linearIdx, ...gqaHeads.flatMap((h) => dimsEdge.map((d) => op.pick(h, d))), op.rows - 1].filter(
              (i) => i >= 0 && i < op.rows,
            ),
          ),
        ];
        for (const idx of indices) {
          const trace = input.trace(input.sessionIdA, p, L, op.stage, idx, "A");
          const wRow = op.stage === 3 || op.stage === 4 ? physicalKvIndex(idx) : idx;
          const Wrow = readW(op.w, L, wRow, wRow + 1, 0, op.inDim);
          const x = sliceStage(snap, L, op.inStage);
          if ("error" in Wrow || !x) {
            fail(op.name, `i${idx}`, "assert", "weight/x");
            continue;
          }
          const ref = refLinearRow(Wrow, x);
          checkCap(trace, op.name, `L${L}p${p}i${idx}`);
          checkTerms(trace, ref.terms, op.name, `L${L}i${idx}`);
          bump(op.name, 0, Math.abs(ref.sum - (trace.reconstructed ?? 0)), 0);
        }
      }

      for (const stage of [11, 17] as const) {
        for (const j of [0, 28, 63]) {
          const trace = input.trace(input.sessionIdA, p, L, stage, j, "A");
          const aStage = stage === 11 ? 0 : 11;
          const bStage = stage === 11 ? 10 : 16;
          const ref = refAdd(scalar(snap, L, aStage, j) ?? 0, scalar(snap, L, bStage, j) ?? 0);
          checkCap(trace, "residual", `L${L}s${stage}j${j}`);
          bump("residual", 0, Math.abs(ref - (trace.reconstructed ?? 0)), 0);
        }
      }

      for (const j of [0, 86, 171]) {
        const trace = input.trace(input.sessionIdA, p, L, 15, j, "A");
        const gate = scalar(snap, L, 13, j);
        const up = scalar(snap, L, 14, j);
        if (gate == null || up == null) {
          fail("swiglu", `j${j}`, "assert", "gate/up");
          continue;
        }
        const ref = refMultiply(refSilu(gate), up);
        checkCap(trace, "swiglu", `L${L}j${j}`);
        bump("swiglu", 0, Math.abs(ref - (trace.reconstructed ?? 0)), 0);
        bump("silu", 0, 0, 0);
      }
    }

    for (const dim of [0, 63]) {
      const trace = input.trace(input.sessionIdA, p, 0, 0, dim, "A");
      const tokenId = input.idsA[p] ?? 0;
      const row = readW(GC_WEIGHT_TOKEN_EMBED, 0, tokenId, tokenId + 1, 0, D);
      if ("error" in row) {
        fail("embedding", `p${p}`, "assert", row.error);
        continue;
      }
      const ref = row[dim];
      if (trace.captured == null || !tolWasmOk(ref, trace.captured)) {
        fail("embedding", `p${p}d${dim}`, "ref", "E vs capture", ref, trace.captured ?? NaN);
      }
      bump("embedding", Math.abs(ref - (trace.captured ?? 0)), Math.abs(ref - (trace.captured ?? 0)), 0);
    }
  }

  {
    const snap = capture(input.sessionIdA, pMid);
    const w = pMid + 1;
    const readKv = kvFor(input.sessionIdA);
    for (const L of layers) {
      for (const h of gqaHeads) {
        for (const d of dimsEdge) {
          const flat = h * 8 + d;
          for (const [name, stage] of [
            ["rope_q", 5],
            ["rope_k", 6],
          ] as const) {
            const trace = input.trace(input.sessionIdA, pMid, L, stage, flat, "A");
            const preStage = stage === 5 ? 2 : 3;
            const pre = sliceStage(snap, L, preStage);
            if (!pre) {
              fail(name, `L${L}`, "assert", "no pre");
              continue;
            }
            const d0 = d % 2 === 0 ? d : d - 1;
            const base = stage === 6 ? physicalKvIndex(h * 8 + d0) : h * 8 + d0;
            const [re, ro] = refRopePair(pre[base], pre[base + 1], pMid, d0);
            const refVal = d === d0 ? re : ro;
            checkCap(trace, name, `L${L}H${h}d${d}`);
            bump(name, 0, Math.abs(refVal - (trace.reconstructed ?? 0)), 0);
            if (d === 0 && h === 2) {
              const snap0 = capture(input.sessionIdA, 0);
              const tr0 = input.trace(input.sessionIdA, 0, L, stage, flat, "A");
              const pre0 = sliceStage(snap0, L, preStage);
              if (pre0) {
                const id =
                  stage === 5 ? pre0[flat] : pre0[physicalKvIndex(flat)];
                if (!tolOk(tr0.reconstructed ?? NaN, id)) fail(name, "p0", "ref", "identity at p=0", id, tr0.reconstructed);
              }
            }
          }
        }
      }

      for (const h of [0, 2, 3, 7]) {
        for (const t of [0, pMid]) {
          const flat = h * w + t;
          const scoreTr = input.trace(input.sessionIdA, pMid, L, 7, flat, "A");
          const q = sliceStage(snap, L, 5);
          const kvH = kvHeadForQueryHead(h);
          const k = readKv(L, "K", kvH, t, t + 1, pMid);
          if ("error" in k || !q) {
            fail("attn_score", `L${L}`, "assert", "k/q");
            continue;
          }
          const qRow = q.subarray(h * 8, h * 8 + 8);
          const refScore = refDot(qRow, k);
          checkCap(scoreTr, "attn_score", `L${L}H${h}t${t}`);
          const scoreTerms: number[] = [];
          for (let i = 0; i < 8; i++) scoreTerms.push(r32(r32(qRow[i]) * r32(k[i])));
          checkTerms(scoreTr, scoreTerms, "attn_score", `terms`);
          bump("attn_score", 0, Math.abs(refScore - (scoreTr.reconstructed ?? 0)), 0);

          const smTr = input.trace(input.sessionIdA, pMid, L, 8, flat, "A");
          const scores = sliceStage(snap, L, 7);
          if (scores) {
            const row: number[] = [];
            for (let ti = 0; ti < w; ti++) row.push(scores[h * w + ti]);
            const refSm = refSoftmaxAt(row, w, t);
            checkCap(smTr, "attn_softmax", `L${L}H${h}t${t}`);
            bump("attn_softmax", 0, Math.abs(refSm.prob - (smTr.reconstructed ?? 0)), 0);
          }
        }
      }

      if (L === 2) {
        for (const h of [2, 3]) {
          const d = 3;
          const flat = h * 8 + d;
          const trace = input.trace(input.sessionIdA, pMid, L, 9, flat, "A");
          const probs = sliceStage(snap, L, 8);
          if (!probs) {
            fail("head_output", `H${h}`, "assert", "probs");
            continue;
          }
          const kvH = kvHeadForQueryHead(h);
          const terms: number[] = [];
          let sum = 0;
          for (let t = 0; t <= pMid; t++) {
            let vt: number;
            if (t === pMid) {
              const v = sliceStage(snap, L, 4);
              vt = v ? v[kvH * 8 + d] : 0;
            } else {
              const kv = readKv(L, "V", kvH, t, t + 1, pMid);
              if ("error" in kv) {
                fail("head_output", `t${t}`, "assert", kv.error);
                vt = 0;
              } else vt = kv[d];
            }
            const term = refMultiply(probs[h * w + t], vt);
            terms.push(term);
            sum = r32(sum + term);
          }
          checkCap(trace, "head_output", `H${h}`);
          checkTerms(trace, terms, "head_output", `H${h}`);
          bump("head_output", 0, Math.abs(sum - (trace.reconstructed ?? 0)), 0);
        }
      }
    }
  }

  for (const p of positionsA) {
    const snap = capture(input.sessionIdA, p);
    for (const j of [0, 28, 63]) {
      const trace = input.trace(input.sessionIdA, p, -1, 18, j, "A");
      const x = sliceStage(snap, 4, 17);
      const scale = readW(GC_WEIGHT_RMS_FINAL, 0, j, j + 1, 0, 1);
      if ("error" in scale || !x) {
        fail("rmsnorm_final", `j${j}`, "assert", "scale/x");
        continue;
      }
      const ref = refRmsAt(x, scale[0], j);
      checkCap(trace, "rmsnorm_final", `j${j}`);
      bump("rmsnorm_final", 0, Math.abs(ref - (trace.reconstructed ?? 0)), 0);
    }
    for (const logit of [0, 256, 511]) {
      const trace = input.trace(input.sessionIdA, p, -1, 19, logit, "A");
      const x = sliceStage(snap, -1, 18);
      const Wrow = readW(GC_WEIGHT_TOKEN_EMBED, 0, logit, logit + 1, 0, D);
      if ("error" in Wrow || !x) {
        fail("logit", `id${logit}`, "assert", "W/x");
        continue;
      }
      const ref = refLinearRow(Wrow, x);
      checkCap(trace, "logit", `id${logit}`);
      checkTerms(trace, ref.terms, "logit", `id${logit}`);
      bump("logit", 0, Math.abs(ref.sum - (trace.reconstructed ?? 0)), 0);
    }
    const logits = sliceStage(snap, -1, 19);
    if (logits) {
      const dist = softmaxDistribution(logits);
      let ps = 0;
      for (const v of dist.probs) ps += v;
      if (Math.abs(ps - 1) > 1e-5) fail("prob_distribution", `p${p}`, "ref", "sum probs", 1, ps);
      bump("prob_distribution", 0, Math.abs(ps - 1), 0);
    }
  }

  {
    const e0 = readW(GC_WEIGHT_TOKEN_EMBED, 0, 10, 11, 0, 4);
    const w0 = readW(GC_WEIGHT_WCLS, 0, 10, 11, 0, 4);
    if (!("error" in e0) && !("error" in w0)) {
      for (let i = 0; i < 4; i++) {
        if (e0[i] !== w0[i]) fail("weight_alias", `i${i}`, "assert", "E≠Wcls", e0[i], w0[i]);
      }
    }
    bump("weight_alias", 0, 0, 0);
    const corner = readW(GC_WEIGHT_WO, 2, 63, 64, 63, 64);
    if ("error" in corner || corner.length !== 1) fail("weight_index_corner", "Wo", "assert", "corner");
    bump("weight_index_corner", 0, 0, 0);
  }

  {
    const L = 2;
    const Wfull = readW(GC_WEIGHT_WO, L, 0, 64, 0, 64);
    if ("error" in Wfull || Wfull.length !== 4096) fail("lod3_wo_matrix", "full", "assert", "Wo 64×64");
    else {
      for (const flat of [0, 1, 63, 64, 4095, 28 * 64 + 19]) {
        const r = Math.floor(flat / 64);
        const c = flat % 64;
        const cell = readW(GC_WEIGHT_WO, L, r, r + 1, c, c + 1);
        if ("error" in cell || !tolWasmOk(cell[0], Wfull[flat])) fail("lod3_wo_matrix", `c${flat}`, "ref", "cell");
      }
      const finest = tilesAtBlockSize(Wfull, 64, 64, 1, 1);
      const seen = new Set<number>();
      for (const t of finest) seen.add(t.r0 * 64 + t.c0);
      if (finest.length !== 4096 || seen.size !== 4096) fail("lod3_wo_matrix", "tiles", "assert", "4096 cells");
      for (const block of [32, 16, 8, 4, 2, 1]) {
        const agg = tilesAtBlockSize(Wfull, 64, 64, block, block);
        const cells = agg.reduce((n, t) => n + (t.r1 - t.r0) * (t.c1 - t.c0), 0);
        if (cells !== 4096) fail("lod3_wo_matrix", `block${block}`, "assert", "cover");
      }
    }
    bump("lod3_wo_matrix", 0, 0, 0);
  }

  {
    const p = positionsA[1];
    const trace = input.trace(input.sessionIdA, p, 2, 10, 28, "A");
    if (trace.terms?.length !== 64) fail("lod4_wo28", "terms", "assert", `len ${trace.terms?.length}`);
    if (trace.prefixes?.length !== 65) fail("lod4_wo28", "prefixes", "assert", `len ${trace.prefixes?.length}`);
    if (trace.captured != null && trace.prefixes && !tolWasmOk(trace.captured, trace.prefixes[64])) {
      fail("lod4_wo28", "sum", "capture", "cap vs prefix sum", trace.captured, trace.prefixes[64]);
    }
    checkCap(trace, "lod4_wo28", "full");
  }

  {
    const p = positionsA[1];
    const kv = kvFor(input.sessionIdA)(0, "K", 0, p + 2, p + 3, p);
    if (!("error" in kv)) fail("kv_bounds", "t>p", "assert", "expected error");
    bump("kv_bounds", 0, 0, 0);
  }

  {
    const p = positionsA[1];
    const spec = { layer: 2, stage: 10, outputIndex: 28 };
    const t1 = input.trace(input.sessionIdA, p, spec.layer, spec.stage, spec.outputIndex, "A");
    const t2 = input.trace(input.sessionIdA, p, spec.layer, spec.stage, spec.outputIndex, "A");
    const d0 = compareTraces(t1, t2);
    if (d0.resultDelta !== 0) fail("delta_aa", "result", "assert", `Δ=${d0.resultDelta}`);
    for (const td of d0.termDeltas) if (td !== 0 && td !== "N/A") fail("delta_aa", "term", "assert", String(td));
    bump("delta_aa", 0, 0, 0);

    const tA = input.trace(input.sessionIdA, p, spec.layer, spec.stage, spec.outputIndex, "A");
    const tB = input.trace(input.sessionIdB, input.posB, spec.layer, spec.stage, spec.outputIndex, "B");
    const dAb = compareTraces(tA, tB);
    const tB2 = input.trace(input.sessionIdB, input.posB, spec.layer, spec.stage, spec.outputIndex, "B");
    const tA2 = input.trace(input.sessionIdA, p, spec.layer, spec.stage, spec.outputIndex, "A");
    const dBa = compareTraces(tB2, tA2);
    if (dAb.resultDelta != null && dBa.resultDelta != null && dAb.resultDelta !== 0) {
      if (Math.sign(dAb.resultDelta) !== -Math.sign(dBa.resultDelta)) fail("delta_ab_swap", "sign", "assert", "swap Δ");
    }
    bump("delta_ab_swap", 0, 0, 0);
  }

  {
    if (kvHeadForQueryHead(2) !== kvHeadForQueryHead(3)) fail("gqa_kv_share", "kv", "assert", "H2/H3");
    bump("gqa_kv_share", 0, 0, 0);
  }

  return {
    ok: r.mismatchCount === 0,
    totalCases: r.totalCases,
    mismatchCount: r.mismatchCount,
    mismatches: r.mismatches,
    coverage: r.coverage,
    globalMax: r.globalMax,
  };
}