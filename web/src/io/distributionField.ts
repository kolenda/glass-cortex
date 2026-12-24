import { Color, Vector3 } from "three";
import { scaleIntensity, signedRgb, rmsRgb } from "../inspection/scaleMap.ts";
import type { Ranking } from "./ranking.ts";
import { vocabLocalPosition, vocabPanelCornerLocals, VOCAB_TOKEN_COUNT } from "./vocabularyGridLayout.ts";

export type DistStage = "logit" | "softmax" | "prediction";
export type DistSide = "A" | "B" | "diff";
export type DistView = "perspective" | "front" | "side";
export type DistVisualScale = "linear" | "sqrt";

export const DIST_HEIGHT = 2.05;

export const DIST_VIEWS: Record<DistView, { yaw: number; pitch: number; fov: number }> = {
  perspective: { yaw: 28, pitch: 16, fov: 28 },
  front: { yaw: 6, pitch: 12, fov: 26 },
  side: { yaw: 86, pitch: 6, fov: 28 },
};

const _c = new Color();

export function absMaxOf(values: ArrayLike<number> | null | undefined): number {
  if (!values || values.length === 0) return 0;
  let m = 0;
  for (let i = 0; i < values.length; i++) m = Math.max(m, Math.abs(Number(values[i])));
  return m;
}

export function sharedLogitAbsMax(a: Ranking | null, b: Ranking | null): number {
  return Math.max(1e-8, absMaxOf(a?.dist.logits), absMaxOf(b?.dist.logits));
}

export function sharedProbMax(a: Ranking | null, b: Ranking | null): number {
  return Math.max(1e-12, absMaxOf(a?.dist.probs), absMaxOf(b?.dist.probs));
}

export function probabilitySum(probs: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < probs.length; i++) s += Number(probs[i]);
  return s;
}

export function deltaProbSum(a: Ranking, b: Ranking): number {
  let s = 0;
  for (let i = 0; i < VOCAB_TOKEN_COUNT; i++) s += b.dist.probs[i] - a.dist.probs[i];
  return s;
}

export type DistributionField = {
  heights: Float32Array;
  values: Float64Array;
  scaleM: number;
  signed: boolean;
  unit: "logit" | "percent" | "pp";
  unavailable: string | null;
  argmax: number | null;
  topIds: number[];
  stage: DistStage;
  visualScale: DistVisualScale;
  rankById: number[] | null;
  topMass: number;
  restMass: number;
};

export function visualDisplacement(
  unitValue: number,
  referenceMax: number,
  signed: boolean,
  mode: DistVisualScale,
): number {
  if (!(referenceMax > 0) || !Number.isFinite(unitValue)) return 0;
  const t = unitValue / referenceMax;
  if (mode === "sqrt") {
    const mag = Math.sqrt(Math.min(1, Math.abs(t)));
    return (signed ? Math.sign(t) || 0 : 1) * mag * DIST_HEIGHT;
  }
  return t * DIST_HEIGHT;
}

function emptyField(
  stage: DistStage,
  visualScale: DistVisualScale,
  signed: boolean,
  unit: DistributionField["unit"],
  unavailable: string,
): DistributionField {
  return {
    heights: new Float32Array(VOCAB_TOKEN_COUNT),
    values: new Float64Array(VOCAB_TOKEN_COUNT),
    scaleM: 1,
    signed,
    unit,
    unavailable,
    argmax: null,
    topIds: [],
    stage,
    visualScale: stage === "logit" ? "linear" : visualScale,
    rankById: null,
    topMass: 0,
    restMass: 1,
  };
}

export function topKMass(ranking: Ranking, n: number): number {
  let s = 0;
  const limit = Math.min(n, ranking.order.length);
  for (let i = 0; i < limit; i++) s += ranking.dist.probs[ranking.order[i]];
  return s;
}

export function buildDistributionField(
  stage: DistStage,
  side: DistSide,
  a: Ranking | null,
  b: Ranking | null,
  deltaAvailable: boolean,
  topN: number,
  visualScale: DistVisualScale = "linear",
): DistributionField {
  const mode: DistVisualScale = stage === "logit" ? "linear" : visualScale;
  if (side === "diff" && (!deltaAvailable || !a || !b)) {
    return emptyField(stage, mode, true, stage === "logit" ? "logit" : "pp", "Delta requires complete logits on both A and B.");
  }
  const current = side === "B" ? b : a;
  if (side !== "diff" && !current) {
    return emptyField(stage, mode, stage === "logit", stage === "logit" ? "logit" : "percent", `Full logits unavailable for ${side}.`);
  }
  const heights = new Float32Array(VOCAB_TOKEN_COUNT);
  const values = new Float64Array(VOCAB_TOKEN_COUNT);
  const signed = stage === "logit" || side === "diff";
  const unit: DistributionField["unit"] = stage === "logit" ? "logit" : side === "diff" ? "pp" : "percent";
  let scaleM = 1;
  if (stage === "logit") {
    if (side === "diff" && a && b) {
      for (let i = 0; i < VOCAB_TOKEN_COUNT; i++) values[i] = b.dist.logits[i] - a.dist.logits[i];
      scaleM = Math.max(1e-8, absMaxOf(values));
    } else {
      const src = current!;
      for (let i = 0; i < VOCAB_TOKEN_COUNT; i++) values[i] = src.dist.logits[i];
      scaleM = sharedLogitAbsMax(a, b);
    }
  } else if (side === "diff" && a && b) {
    for (let i = 0; i < VOCAB_TOKEN_COUNT; i++) values[i] = (b.dist.probs[i] - a.dist.probs[i]) * 100;
    scaleM = Math.max(1e-8, absMaxOf(values));
  } else {
    const src = current!;
    for (let i = 0; i < VOCAB_TOKEN_COUNT; i++) values[i] = src.dist.probs[i] * 100;
    scaleM = sharedProbMax(a, b) * 100;
  }
  for (let i = 0; i < VOCAB_TOKEN_COUNT; i++) heights[i] = visualDisplacement(values[i], scaleM, signed, mode);
  const order =
    side === "diff" && a && b
      ? Array.from({ length: VOCAB_TOKEN_COUNT }, (_, id) => id).sort(
          (x, y) => Math.max(a.dist.probs[y], b.dist.probs[y]) - Math.max(a.dist.probs[x], b.dist.probs[x]) || x - y,
        )
      : current!.order.slice();
  const topIds = side === "diff" && a && b
    ? [...new Set([...a.order.slice(0, topN), ...b.order.slice(0, topN)])]
    : order.slice(0, topN);
  const massSrc = side === "diff" ? a : current;
  const topMass = massSrc ? topKMass(massSrc, topN) : 0;
  return {
    heights,
    values,
    scaleM,
    signed,
    unit,
    unavailable: null,
    argmax: side === "diff" ? null : current?.order[0] ?? null,
    topIds,
    stage,
    visualScale: mode,
    rankById: current?.rankById ?? null,
    topMass,
    restMass: 1 - topMass,
  };
}

export function formatDistValue(unit: DistributionField["unit"], value: number): string {
  if (!Number.isFinite(value)) return "—";
  if (unit === "percent") return `${value.toFixed(2)}%`;
  if (unit === "pp") return `${value >= 0 ? "+" : ""}${value.toFixed(3)} pp`;
  return `${value >= 0 ? "+" : ""}${value.toFixed(3)}`;
}

export function paintDistributionColor(
  field: DistributionField,
  id: number,
  emphasized: boolean,
  selected: boolean,
): Color {
  const v = field.values[id];
  if (field.signed) {
    const intensity = Math.max(emphasized ? 0.28 : 0.16, scaleIntensity(v, field.scaleM));
    const rgb = signedRgb(v, selected ? Math.min(1, intensity + 0.12) : intensity);
    _c.setRGB(rgb[0], rgb[1], rgb[2]);
  } else {
    const t = field.scaleM > 0 ? Math.abs(v) / field.scaleM : 0;
    const rgb = rmsRgb(Math.max(emphasized ? 0.35 : 0.12, t));
    _c.setRGB(rgb[0], rgb[1], rgb[2]);
  }
  if (!emphasized) _c.multiplyScalar(field.stage === "prediction" ? 0.22 : field.stage === "logit" ? 0.38 : 0.42);
  return _c;
}

export function distributionRadius(emphasized: boolean, selected: boolean, hovered: boolean, argmax: boolean): number {
  let r = emphasized ? 0.056 : 0.026;
  if (argmax) r *= 1.18;
  if (selected) r *= 1.22;
  else if (hovered) r *= 1.1;
  return r;
}

export function distributionStemRadius(emphasized: boolean, selected: boolean): number {
  if (selected) return 0.016;
  if (emphasized) return 0.012;
  return 0.0038;
}

export function vocabBasePosition(tokenId: number): [number, number, number] {
  const [x, y] = vocabLocalPosition(tokenId);
  return [x, y, 0];
}

export function distributionWorldPosition(tokenId: number, height: number): [number, number, number] {
  const [x, y] = vocabLocalPosition(tokenId);
  return [x, y, height];
}

export function distributionZRange(heights: Float32Array | null | undefined): { minZ: number; maxZ: number } {
  let minZ = 0;
  let maxZ = 0;
  if (heights) {
    for (let i = 0; i < heights.length; i++) {
      minZ = Math.min(minZ, heights[i]);
      maxZ = Math.max(maxZ, heights[i]);
    }
  }
  return { minZ, maxZ };
}

export function unionZRange(a: { minZ: number; maxZ: number }, b: { minZ: number; maxZ: number }): { minZ: number; maxZ: number } {
  return { minZ: Math.min(a.minZ, b.minZ), maxZ: Math.max(a.maxZ, b.maxZ) };
}

export function distributionFitCornersFromRange(minZ: number, maxZ: number): Vector3[] {
  const base = vocabPanelCornerLocals();
  const padZ = 0.05;
  const corners: Vector3[] = [];
  for (const p of base) {
    corners.push(p.clone().setZ(minZ - padZ));
    corners.push(p.clone().setZ(maxZ + padZ));
  }
  return corners;
}

export function distributionFitCorners(heights: Float32Array): Vector3[] {
  const { minZ, maxZ } = distributionZRange(heights);
  return distributionFitCornersFromRange(minZ, maxZ);
}

export function largestAbsDeltaIds(values: Float64Array, n: number): number[] {
  return Array.from({ length: values.length }, (_, id) => id)
    .sort((a, b) => Math.abs(values[b]) - Math.abs(values[a]) || a - b)
    .slice(0, n);
}
