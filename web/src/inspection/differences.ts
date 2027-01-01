import { softmaxDistribution } from "./distribution.ts";
import { linearTerm } from "./fp32.ts";

const W_EMBED = 0;
const WQ = 3;
const WK = 4;
const WV = 5;
const WO = 6;
const W1 = 8;
const W2 = 9;
const W3 = 10;

export type DiffSnap = {
  values: Float32Array;
  descriptors: { stage: number; layer: number; head: number; offsetFloats: number; rows: number; cols: number }[];
};

export type WeightRead = (
  weightId: number,
  layer: number,
  r0: number,
  r1: number,
  c0: number,
  c1: number,
) => Float32Array | { error: string };

function activationOf(snap: DiffSnap, layer: number, stage: number): Float32Array | null {
  const d = snap.descriptors.find((x) => x.layer === layer && x.stage === stage);
  if (!d) return null;
  return snap.values.subarray(d.offsetFloats, d.offsetFloats + d.rows * d.cols);
}

export type DiffMetric =
  | "signFlip"
  | "contribution"
  | "activation"
  | "attention"
  | "score"
  | "logit"
  | "probability";

export type DiffTarget = {
  ownerId: string;
  layer: number;
  stage: number;
  baseLod: 1 | 2 | 3 | 4;
  outputIndex?: number;
  termIndex?: number;
  flat?: number;
  head?: number;
  t?: number;
};

export type DiffHit = {
  metric: DiffMetric;
  groupKey: string;
  address: string;
  a: number;
  b: number;
  delta: number;
  score?: number;
  scale?: number;
  signFlip: boolean;
  token?: string;
  target: DiffTarget;
};

export type LinearSpec = {
  stage: number;
  inStage: number;
  weightId: number;
  rows: number;
  cols: number;
  layers: number[];
  owner: (layer: number) => string;
};

export const LINEAR_SPECS: LinearSpec[] = [
  spec(2, 1, WQ, 64, 64, "q"),
  spec(3, 1, WK, 32, 64, "k"),
  spec(4, 1, WV, 32, 64, "v"),
  spec(10, 9, WO, 64, 64, "wo"),
  spec(13, 12, W1, 172, 64, "gate"),
  spec(14, 12, W3, 172, 64, "up"),
  spec(16, 15, W2, 64, 172, "down"),
  {
    stage: 19,
    inStage: 18,
    weightId: W_EMBED,
    rows: 512,
    cols: 64,
    layers: [-1],
    owner: () => "output/projection",
  },
];

function spec(stage: number, inStage: number, weightId: number, rows: number, cols: number, _name: string): LinearSpec {
  return {
    stage,
    inStage,
    weightId,
    rows,
    cols,
    layers: [0, 1, 2, 3, 4],
    owner: (layer) => `block/${layer}/${stage}`,
  };
}

export function linearPairCount(): number {
  let n = 0;
  for (const s of LINEAR_SPECS) n += s.layers.length * s.rows * s.cols;
  return n;
}

export function isSignFlip(a: number, b: number): boolean {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return false;
  if (a === 0 || b === 0) return false;
  return (a < 0 && b > 0) || (a > 0 && b < 0);
}

type Filters = { minAbs?: number; row?: number; col?: number; signOnly?: boolean; relative?: boolean };

function keep(hit: DiffHit, filters: Filters): boolean {
  if (filters.signOnly && !hit.signFlip) return false;
  if (filters.minAbs != null && Math.abs(hit.delta) < filters.minAbs) return false;
  if (filters.row != null && (hit.target.outputIndex ?? hit.target.t) !== filters.row) return false;
  if (filters.col != null && hit.metric === "contribution" && hit.target.termIndex !== filters.col) return false;
  if (filters.col != null && hit.metric !== "contribution" && (hit.target.outputIndex ?? hit.target.t) !== filters.col) return false;
  return true;
}

function pushTop(heap: DiffHit[], hit: DiffHit, limit: number, byScore = false) {
  heap.push(hit);
  heap.sort((p, q) => {
    const pv = byScore ? (p.score ?? 0) : Math.abs(p.delta);
    const qv = byScore ? (q.score ?? 0) : Math.abs(q.delta);
    return qv - pv || p.address.localeCompare(q.address);
  });
  if (heap.length > limit) heap.length = limit;
}

const STAGE_NAME: Record<number, string> = {
  0: "Block input",
  1: "Attn RMSNorm",
  2: "Q",
  3: "K",
  4: "V",
  5: "Q RoPE",
  6: "K RoPE",
  7: "Scores",
  8: "Attention",
  9: "Head merge",
  10: "Wo",
  11: "Residual + attn",
  12: "FFN RMSNorm",
  13: "Gate",
  14: "Up",
  15: "SwiGLU",
  16: "Down",
  17: "Block output",
  18: "Final RMSNorm",
  19: "Logit",
};

const LINEAR_INPUT_STAGES = new Set([1, 9, 12, 15, 18]);

export function activationOwnerId(layer: number, stage: number): string {
  if (layer < 0 && stage === 19) return "output/logits";
  if (layer < 0 && stage === 18) return "output/final_rms";
  if (layer < 0) return "output/final_rms";
  if (stage === 17) return `block/${layer}`;
  return `block/${layer}/${stage}`;
}

export function isLogitHit(hit: DiffHit): boolean {
  return hit.metric === "logit" || (hit.target.layer < 0 && hit.target.stage === 19 && hit.metric !== "probability" && hit.metric !== "contribution" && hit.target.ownerId !== "output/softmax");
}

export function isProbabilityHit(hit: DiffHit): boolean {
  return hit.metric === "probability" || hit.target.ownerId === "output/softmax";
}

export function canUsedBy(hit: DiffHit): boolean {
  return (hit.metric === "signFlip" || hit.metric === "activation") && LINEAR_INPUT_STAGES.has(hit.target.stage);
}

export function describeHit(hit: DiffHit): { title: string; tip: string } {
  const tip = hit.address;
  const t = hit.target;
  const id = t.outputIndex ?? t.flat;
  if (isProbabilityHit(hit)) {
    const token = hit.token ? ` “${hit.token}”` : "";
    return { title: `Token probability${token} · id ${id ?? "?"}`, tip };
  }
  if (isLogitHit(hit)) {
    const token = hit.token ? ` “${hit.token}”` : "";
    return { title: `Logit${token} · id ${id ?? "?"}`, tip };
  }
  if (hit.metric === "contribution" && t.outputIndex != null && t.termIndex != null) {
    if (t.layer < 0) return { title: `Output projection · W[${t.outputIndex},${t.termIndex}]`, tip };
    const op = STAGE_NAME[t.stage] ?? `stage ${t.stage}`;
    return { title: `Block ${t.layer} · ${op}[${t.outputIndex},${t.termIndex}]`, tip };
  }
  const op = STAGE_NAME[t.stage] ?? `stage ${t.stage}`;
  if (t.stage === 7 || t.stage === 8 || hit.metric === "attention" || hit.metric === "score") {
    const head = t.head ?? 0;
    const tok = t.t ?? 0;
    return { title: `Block ${Math.max(0, t.layer)} · ${op} H${head} t${tok}`, tip };
  }
  if (t.layer < 0 && t.stage === 18) {
    return { title: `Final RMSNorm[${id ?? 0}]`, tip };
  }
  return { title: `Block ${Math.max(0, t.layer)} · ${op}[${id ?? 0}]`, tip };
}

export type DiffNavigation = {
  ownerId: string;
  layer: number | null;
  lod: 1 | 2;
  head: number | null;
  residual: { layer: number; dim: number } | null;
  operation: { outputIndex: number; termIndex?: number } | null;
};

export function navigationForHit(hit: DiffHit): DiffNavigation {
  const t = hit.target;
  if (isProbabilityHit(hit)) {
    return {
      ownerId: "output/softmax",
      layer: null,
      lod: 2,
      head: null,
      residual: null,
      operation: t.outputIndex != null ? { outputIndex: t.outputIndex } : null,
    };
  }
  if (isLogitHit(hit)) {
    return {
      ownerId: "output/logits",
      layer: null,
      lod: 2,
      head: null,
      residual: null,
      operation: { outputIndex: t.outputIndex ?? t.flat ?? 0 },
    };
  }
  if (hit.metric === "contribution" && t.outputIndex != null) {
    return {
      ownerId: t.layer < 0 ? "output/projection" : t.ownerId,
      layer: t.layer < 0 ? null : t.layer,
      lod: 2,
      head: null,
      residual: null,
      operation: { outputIndex: t.outputIndex, termIndex: t.termIndex },
    };
  }
  if (t.stage === 17 && t.layer >= 0) {
    return {
      ownerId: `block/${t.layer}`,
      layer: t.layer,
      lod: 1,
      head: null,
      residual: t.flat != null ? { layer: t.layer, dim: t.flat } : null,
      operation: null,
    };
  }
  return {
    ownerId: t.ownerId || activationOwnerId(t.layer, t.stage),
    layer: t.layer >= 0 ? t.layer : null,
    lod: t.layer >= 0 ? 2 : 2,
    head: t.head ?? null,
    residual: null,
    operation:
      (t.stage === 7 || t.stage === 8) && t.flat != null
        ? { outputIndex: t.flat }
        : t.outputIndex != null && t.stage !== 7 && t.stage !== 8
          ? { outputIndex: t.outputIndex }
          : null,
  };
}

export type DiffReport = {
  compared: number;
  skipped: number;
  linearPairs: number;
  hits: DiffHit[];
  nextCursor?: number;
  cancelled?: boolean;
};

export async function analyzeDifferences(args: {
  snapA: DiffSnap;
  snapB: DiffSnap;
  readWeight: WeightRead;
  metrics: DiffMetric[];
  filters?: Filters;
  limit?: number;
  cursor?: number;
  layer?: number;
  stage?: number;
  consumerOf?: { layer: number; stage: number };
  control?: { aborted?: () => boolean; tick?: () => Promise<void> };
}): Promise<DiffReport> {
  const limit = args.limit ?? 50;
  const cursor = args.cursor ?? 0;
  // One extra hit tells whether another page exists after the heap cap.
  const keepN = cursor + limit + 1;
  const filters = args.filters ?? {};
  let lastBeat = performance.now();
  const beat = async () => {
    if (args.control?.aborted?.()) return true;
    if (!args.control?.tick) return false;
    const now = performance.now();
    if (now - lastBeat < 6) return false;
    lastBeat = now;
    await args.control.tick();
    return args.control.aborted?.() ?? false;
  };
  const hits: DiffHit[] = [];
  const rms = new Map<string, { sum: number; n: number }>();
  let compared = 0;
  let skipped = 0;
  const want = new Set(args.metrics);
  // Non-contribution groups are small enough to collect before ranking; their
  // scale must use the whole group, not only the already truncated top hits.
  const relativeCandidates: DiffHit[] = [];
  const offer = (hit: DiffHit) => {
    if (!Number.isFinite(hit.a) || !Number.isFinite(hit.b)) { skipped++; return; }
    if (filters.relative) {
      const g = rms.get(hit.groupKey) ?? { sum: 0, n: 0 };
      g.sum += hit.a * hit.a + hit.b * hit.b;
      g.n++;
      rms.set(hit.groupKey, g);
      if (keep(hit, filters)) relativeCandidates.push(hit);
    } else if (keep(hit, filters)) pushTop(hits, hit, keepN);
  };

  if (want.has("signFlip") || want.has("activation")) {
    for (const d of args.snapA.descriptors) {
      if (args.layer != null && d.layer !== args.layer) continue;
      if (args.stage != null && d.stage !== args.stage) continue;
      const b = args.snapB.descriptors.find((x) => x.stage === d.stage && x.layer === d.layer && x.head === d.head);
      if ((d.stage === 7 || d.stage === 8) && b && d.rows === b.rows) {
        const wA = d.cols;
        const wB = b.cols;
        const tMax = Math.min(wA, wB);
        for (let h = 0; h < d.rows; h++) {
          for (let t = 0; t < tMax; t++) {
            const a = args.snapA.values[d.offsetFloats + h * wA + t];
            const bv = args.snapB.values[b.offsetFloats + h * wB + t];
            if (!Number.isFinite(a) || !Number.isFinite(bv)) {
              skipped++;
              continue;
            }
            compared++;
            const delta = bv - a;
            const flip = isSignFlip(a, bv);
            if (want.has("signFlip") && !flip) continue;
            const hit: DiffHit = {
              metric: flip && want.has("signFlip") ? "signFlip" : "activation",
              groupKey: `act:${d.layer}:${d.stage}`,
              address: `L${d.layer}/s${d.stage}/h=${h}/t=${t}`,
              a,
              b: bv,
              delta,
              signFlip: flip,
              target: {
                ownerId: `block/${d.layer}/${d.stage}`,
                layer: d.layer,
                stage: d.stage,
                baseLod: 3,
                head: h,
                t,
                flat: h * wA + t,
                outputIndex: t,
              },
            };
            if (want.has("signFlip") && hit.metric !== "signFlip") continue;
            offer(hit);
          }
        }
        skipped += d.rows * Math.abs(wA - wB);
        continue;
      }
      if (!b || b.rows !== d.rows || b.cols !== d.cols) {
        skipped += d.rows * d.cols;
        continue;
      }
      const n = d.rows * d.cols;
      const limitN = d.layer < 0 && d.stage === 19 ? Math.min(n, 512) : n;
      for (let i = 0; i < limitN; i++) {
        const a = args.snapA.values[d.offsetFloats + i];
        const bv = args.snapB.values[b.offsetFloats + i];
        if (!Number.isFinite(a) || !Number.isFinite(bv)) {
          skipped++;
          continue;
        }
        compared++;
        const delta = bv - a;
        const flip = isSignFlip(a, bv);
        if (want.has("signFlip") && !flip) continue;
        const ownerId = activationOwnerId(d.layer, d.stage);
        const address =
          d.layer < 0 && d.stage === 19 ? `logit/${i}` : `L${d.layer}/s${d.stage}[${i}]`;
        const hit: DiffHit = {
          metric: flip && want.has("signFlip") ? "signFlip" : "activation",
          groupKey: `act:${d.layer}:${d.stage}`,
          address,
          a,
          b: bv,
          delta,
          signFlip: flip,
          target: {
            ownerId,
            layer: d.layer,
            stage: d.stage,
            baseLod: d.stage === 17 ? 1 : 3,
            flat: i,
            outputIndex: i,
          },
        };
        if (want.has("signFlip") && hit.metric !== "signFlip") continue;
        offer(hit);
      }
    }
  }

  if (want.has("contribution")) {
    const passes = filters.relative ? (["rms", "rank"] as const) : (["rank"] as const);
    for (const pass of passes) {
    for (const spec of LINEAR_SPECS) {
      for (const layer of spec.layers) {
        if (args.layer != null && layer !== args.layer && !(args.layer < 0 && layer < 0)) continue;
        if (args.stage != null && spec.stage !== args.stage) continue;
        if (args.consumerOf && (layer !== args.consumerOf.layer || spec.inStage !== args.consumerOf.stage)) continue;
        const xA = activationOf(args.snapA, layer, spec.inStage);
        const xB = activationOf(args.snapB, layer, spec.inStage);
        if (!xA || !xB) {
          if (pass === "rank") skipped += spec.rows * spec.cols;
          continue;
        }
        for (let j = 0; j < spec.rows; j++) {
          if (await beat()) return { compared, skipped, linearPairs: linearPairCount(), hits: [], cancelled: true };
          if (pass === "rank" && filters.row != null && j !== filters.row) continue;
          const w = args.readWeight(spec.weightId, Math.max(0, layer), j, j + 1, 0, spec.cols);
          if ("error" in w) {
            if (pass === "rank") skipped += spec.cols;
            continue;
          }
          for (let i = 0; i < spec.cols; i++) {
            const xa = xA[i];
            const xb = xB[i];
            if (!Number.isFinite(xa) || !Number.isFinite(xb) || !Number.isFinite(w[i])) {
              if (pass === "rank") skipped++;
              continue;
            }
            if (pass === "rank") compared++;
            const cA = linearTerm(xa, w[i]);
            const cB = linearTerm(xb, w[i]);
            const delta = cB - cA;
            if (pass === "rms" || !filters.relative) {
              const key = `c:${layer}:${spec.stage}`;
              const g = rms.get(key) ?? { sum: 0, n: 0 };
              g.sum += cA * cA + cB * cB;
              g.n += 1;
              rms.set(key, g);
            }
            if (pass === "rms") continue;
            if (filters.col != null && i !== filters.col) continue;
            if (j < 0 || i < 0 || j >= spec.rows || i >= spec.cols) {
              skipped++;
              continue;
            }
            const hit: DiffHit = {
              metric: "contribution",
              groupKey: `c:${layer}:${spec.stage}`,
              address: `L${layer}/s${spec.stage}/j=${j}/i=${i}`,
              a: cA,
              b: cB,
              delta,
              signFlip: isSignFlip(cA, cB),
              target: {
                ownerId: spec.owner(layer),
                layer,
                stage: spec.stage,
                baseLod: 4,
                outputIndex: j,
                termIndex: i,
                flat: j * spec.cols + i,
              },
            };
            if (filters.relative) {
              const g = rms.get(hit.groupKey);
              const den = g && g.n > 0 ? Math.max(1e-8, Math.sqrt(g.sum / (2 * g.n))) : 1e-8;
              hit.score = Math.abs(hit.delta) / den;
              hit.scale = den;
            }
            if (!keep(hit, filters)) continue;
            pushTop(hits, hit, keepN, !!filters.relative);
          }
        }
      }
    }
    }
  }

  if (want.has("attention") && (args.stage == null || args.stage === 8)) {
    for (let L = 0; L < 5; L++) {
      if (args.layer != null && L !== args.layer) continue;
      const a = activationOf(args.snapA, L, 8);
      const b = activationOf(args.snapB, L, 8);
      if (!a || !b) continue;
      const wA = args.snapA.descriptors.find((x) => x.layer === L && x.stage === 8)?.cols ?? Math.floor(a.length / 8);
      const wB = args.snapB.descriptors.find((x) => x.layer === L && x.stage === 8)?.cols ?? Math.floor(b.length / 8);
      const tMax = Math.min(wA, wB);
      skipped += 8 * Math.abs(wA - wB);
      for (let h = 0; h < 8; h++) {
        for (let t = 0; t < tMax; t++) {
          const iA = h * wA + t;
          const iB = h * wB + t;
          if (h >= 8 || t >= wA || t >= wB || iA >= a.length || iB >= b.length) {
            skipped++;
            continue;
          }
          compared++;
          const delta = b[iB] - a[iA];
          const hit: DiffHit = {
            metric: "attention",
            groupKey: `P:${L}:${h}`,
            address: `L${L}/P/h=${h}/t=${t}`,
            a: a[iA],
            b: b[iB],
            delta,
            signFlip: isSignFlip(a[iA], b[iB]),
            target: { ownerId: `block/${L}/8`, layer: L, stage: 8, baseLod: 3, head: h, t, flat: iA },
          };
          offer(hit);
        }
      }
    }
  }

  if (want.has("score") && (args.stage == null || args.stage === 7)) {
    for (let L = 0; L < 5; L++) {
      if (args.layer != null && L !== args.layer) continue;
      const a = activationOf(args.snapA, L, 7);
      const b = activationOf(args.snapB, L, 7);
      if (!a || !b) continue;
      const wA = args.snapA.descriptors.find((x) => x.layer === L && x.stage === 7)?.cols ?? Math.floor(a.length / 8);
      const wB = args.snapB.descriptors.find((x) => x.layer === L && x.stage === 7)?.cols ?? Math.floor(b.length / 8);
      const tMax = Math.min(wA, wB);
      skipped += 8 * Math.abs(wA - wB);
      for (let h = 0; h < 8; h++) {
        for (let t = 0; t < tMax; t++) {
          const iA = h * wA + t;
          const iB = h * wB + t;
          if (h >= 8 || t >= wA || t >= wB || iA >= a.length || iB >= b.length) continue;
          compared++;
          const delta = b[iB] - a[iA];
          const hit: DiffHit = {
            metric: "score",
            groupKey: `S:${L}:${h}`,
            address: `L${L}/score/h=${h}/t=${t}`,
            a: a[iA],
            b: b[iB],
            delta,
            signFlip: isSignFlip(a[iA], b[iB]),
            target: { ownerId: `block/${L}/7`, layer: L, stage: 7, baseLod: 3, head: h, t, flat: iA },
          };
          offer(hit);
        }
      }
    }
  }

  if ((want.has("probability") || want.has("logit")) && (args.layer == null || args.layer === -1) && (args.stage == null || args.stage === 19)) {
    const a = activationOf(args.snapA, -1, 19);
    const b = activationOf(args.snapB, -1, 19);
    if (a && b) {
      const n = Math.min(a.length, b.length, 512);
      if (want.has("logit")) {
        for (let i = 0; i < n; i++) {
          if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) continue;
          compared++;
          const delta = b[i] - a[i];
          const hit: DiffHit = {
            metric: "logit",
            groupKey: "logit",
            address: `logit/${i}`,
            a: a[i],
            b: b[i],
            delta,
            signFlip: isSignFlip(a[i], b[i]),
            target: { ownerId: "output/logits", layer: -1, stage: 19, baseLod: 3, outputIndex: i, flat: i },
          };
          offer(hit);
        }
      }
      if (want.has("probability")) {
        const pa = softmaxDistribution(a);
        const pb = softmaxDistribution(b);
        for (let i = 0; i < n; i++) {
          compared++;
          const delta = pb.probs[i] - pa.probs[i];
          const hit: DiffHit = {
            metric: "probability",
            groupKey: "prob",
            address: `prob/${i}`,
            a: pa.probs[i],
            b: pb.probs[i],
            delta,
            signFlip: false,
            target: { ownerId: "output/softmax", layer: -1, stage: 19, baseLod: 3, outputIndex: i, flat: i },
          };
          offer(hit);
        }
      }
    }
  }

  if (filters.relative) {
    for (const hit of relativeCandidates) {
      const g = rms.get(hit.groupKey);
      if (!g || g.n === 0) continue;
      const den = Math.max(1e-8, Math.sqrt(g.sum / (2 * g.n)));
      hit.score = Math.abs(hit.delta) / den;
      hit.scale = den;
      pushTop(hits, hit, keepN, true);
    }
    hits.sort((p, q) => (q.score ?? 0) - (p.score ?? 0) || p.address.localeCompare(q.address));
  }
  const page = hits.slice(cursor, cursor + limit);
  return {
    compared,
    skipped,
    linearPairs: linearPairCount(),
    hits: page,
    nextCursor: hits.length > cursor + limit ? cursor + limit : undefined,
  };
}
