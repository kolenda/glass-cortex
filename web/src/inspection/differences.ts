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
  if (filters.row != null && hit.target.outputIndex !== filters.row && hit.address.indexOf(`j=${filters.row}`) < 0) {
    if (hit.target.outputIndex !== filters.row) return false;
  }
  if (filters.col != null && hit.target.termIndex !== filters.col) return false;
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
  2: "Q",
  3: "K",
  4: "V",
  7: "Scores",
  8: "Attention",
  9: "Head merge",
  10: "Wo",
  13: "Gate",
  14: "Up",
  16: "Down",
  17: "Block output",
  19: "Logit",
};

export function describeHit(hit: DiffHit): { title: string; tip: string } {
  const tip = hit.address;
  const id = hit.target.outputIndex ?? hit.target.flat;
  if (hit.metric === "probability" || hit.metric === "logit") {
    const token = hit.token ? ` “${hit.token}”` : "";
    const name = hit.metric === "probability" ? "Token probability" : "Logit";
    return { title: `${name}${token} · id ${id ?? "?"}`, tip };
  }
  if (hit.target.layer < 0 && hit.target.outputIndex != null && hit.target.termIndex != null) {
    return { title: `Output projection · W[${hit.target.outputIndex},${hit.target.termIndex}]`, tip };
  }
  const op = STAGE_NAME[hit.target.stage] ?? `stage ${hit.target.stage}`;
  if (hit.metric === "contribution" && hit.target.outputIndex != null && hit.target.termIndex != null) {
    return { title: `Block ${hit.target.layer} · ${op}[${hit.target.outputIndex},${hit.target.termIndex}]`, tip };
  }
  if (hit.metric === "attention" || hit.metric === "score") {
    return { title: `Block ${hit.target.layer} · ${op} H${hit.target.head ?? 0} t${hit.target.t ?? 0}`, tip };
  }
  return { title: `Block ${Math.max(0, hit.target.layer)} · ${op}[${id ?? 0}]`, tip };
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

  if (want.has("signFlip") || want.has("activation")) {
    for (const d of args.snapA.descriptors) {
      if (args.layer != null && d.layer !== args.layer) continue;
      if (args.stage != null && d.stage !== args.stage) continue;
      const b = args.snapB.descriptors.find((x) => x.stage === d.stage && x.layer === d.layer && x.head === d.head);
      if (!b || b.rows !== d.rows || b.cols !== d.cols) {
        skipped += d.rows * d.cols;
        continue;
      }
      const n = d.rows * d.cols;
      for (let i = 0; i < n; i++) {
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
        const hit: DiffHit = {
          metric: flip && want.has("signFlip") ? "signFlip" : "activation",
          groupKey: `act:${d.layer}:${d.stage}`,
          address: `L${d.layer}/s${d.stage}[${i}]`,
          a,
          b: bv,
          delta,
          signFlip: flip,
          target: {
            ownerId: d.layer < 0 ? "output/final_rms" : `block/${d.layer}/${d.stage}`,
            layer: d.layer,
            stage: d.stage,
            baseLod: d.stage === 17 ? 1 : 3,
            flat: i,
            termIndex: i,
            outputIndex: i,
          },
        };
        if (!keep(hit, filters)) continue;
        if (want.has("signFlip") && hit.metric !== "signFlip") continue;
        pushTop(hits, hit, keepN);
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
        const xA = activationOf(args.snapA, layer, spec.inStage);
        const xB = activationOf(args.snapB, layer, spec.inStage);
        if (!xA || !xB) {
          skipped += spec.rows * spec.cols;
          continue;
        }
        for (let j = 0; j < spec.rows; j++) {
          if (await beat()) return { compared, skipped, linearPairs: linearPairCount(), hits: [], cancelled: true };
          if (!filters.relative && filters.row != null && j !== filters.row) continue;
          const w = args.readWeight(spec.weightId, Math.max(0, layer), j, j + 1, 0, spec.cols);
          if ("error" in w) {
            skipped += spec.cols;
            continue;
          }
          for (let i = 0; i < spec.cols; i++) {
            const xa = xA[i];
            const xb = xB[i];
            if (!Number.isFinite(xa) || !Number.isFinite(xb) || !Number.isFinite(w[i])) {
              skipped++;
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

  if (want.has("attention")) {
    for (let L = 0; L < 5; L++) {
      if (args.layer != null && L !== args.layer) continue;
      const a = activationOf(args.snapA, L, 8);
      const b = activationOf(args.snapB, L, 8);
      if (!a || !b) continue;
      const width = Math.min(a.length, b.length) / 8;
      const w = Math.floor(width);
      for (let h = 0; h < 8; h++) {
        for (let t = 0; t < w; t++) {
          const i = h * w + t;
          if (i >= a.length || i >= b.length) {
            skipped++;
            continue;
          }
          compared++;
          const delta = b[i] - a[i];
          const hit: DiffHit = {
            metric: "attention",
            groupKey: `P:${L}:${h}`,
            address: `L${L}/P/h=${h}/t=${t}`,
            a: a[i],
            b: b[i],
            delta,
            signFlip: isSignFlip(a[i], b[i]),
            target: { ownerId: `block/${L}/8`, layer: L, stage: 8, baseLod: 3, head: h, t, flat: i },
          };
          if (keep(hit, filters)) pushTop(hits, hit, keepN);
        }
      }
    }
  }

  if (want.has("score")) {
    for (let L = 0; L < 5; L++) {
      if (args.layer != null && L !== args.layer) continue;
      const a = activationOf(args.snapA, L, 7);
      const b = activationOf(args.snapB, L, 7);
      if (!a || !b) continue;
      const width = Math.floor(Math.min(a.length, b.length) / 8);
      for (let h = 0; h < 8; h++) {
        for (let t = 0; t < width; t++) {
          const i = h * width + t;
          if (i >= a.length || i >= b.length) continue;
          compared++;
          const delta = b[i] - a[i];
          const hit: DiffHit = {
            metric: "score",
            groupKey: `S:${L}:${h}`,
            address: `L${L}/score/h=${h}/t=${t}`,
            a: a[i],
            b: b[i],
            delta,
            signFlip: isSignFlip(a[i], b[i]),
            target: { ownerId: `block/${L}/7`, layer: L, stage: 7, baseLod: 3, head: h, t, flat: i },
          };
          if (keep(hit, filters)) pushTop(hits, hit, keepN);
        }
      }
    }
  }

  if (want.has("probability") || want.has("logit")) {
    const a = activationOf(args.snapA, -1, 19);
    const b = activationOf(args.snapB, -1, 19);
    if (a && b) {
      const n = Math.min(a.length, b.length);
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
          if (keep(hit, filters)) pushTop(hits, hit, keepN);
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
          if (keep(hit, filters)) pushTop(hits, hit, keepN);
        }
      }
    }
  }

  if (filters.relative) {
    for (const hit of hits) {
      const g = rms.get(hit.groupKey);
      if (!g || g.n === 0) continue;
      const den = Math.max(1e-8, Math.sqrt(g.sum / (2 * g.n)));
      hit.score = Math.abs(hit.delta) / den;
      hit.scale = den;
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
