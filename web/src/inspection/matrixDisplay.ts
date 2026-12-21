import { softmaxDistribution } from "./distribution.ts";
import { STAGE_LABELS } from "./stages.ts";
import type { PositionSnapshot } from "./types";
import type { ExplorerDetailPath } from "../scene/explorerNavTypes";

type Side = "A" | "B" | "diff";
type View = { values: Float32Array; rows: number; cols: number };
export type MatrixScale = {
  M: number;
  signed: boolean;
  quantity: string;
  unit: string;
  available: boolean;
};
export type MatrixDisplay = {
  view: View | null;
  base: Float32Array | null;
  scale: MatrixScale;
};

export function activationView(snap: PositionSnapshot | null, layer: number | undefined,
  stage: number | undefined, head: number, position: number, owner?: string | null): View | null {
  if (!snap || snap.position !== position || stage == null) return null;
  const d = snap.descriptors.find(x => x.stage === stage && (x.layer === layer || stage === 19));
  if (!d) return null;
  const attention = stage === 7 || stage === 8;
  const stride = d.cols || (attention ? position + 1 : 1);
  const cols = attention ? Math.min(stride, position + 1) : stride;
  const single = attention && head >= 0;
  const rows = single ? 1 : d.rows;
  const start = d.offsetFloats + (single ? head * stride : 0);
  if ((single && head >= d.rows) || start + rows * stride > snap.values.length) return null;
  // Drop masked padding by address, keeping genuine zero probabilities.
  const raw = cols === stride ? snap.values.subarray(start, start + rows * cols)
    : Float32Array.from({ length: rows * cols }, (_, i) => snap.values[start + Math.floor(i / cols) * stride + i % cols]);
  const values = isSoftmax(owner) ? Float32Array.from(softmaxDistribution(raw).probs) : raw;
  return { values, rows, cols };
}

function isSoftmax(owner?: string | null) {
  return owner === "output/softmax" || owner === "output/prediction";
}

function difference(a: View | null, b: View | null, attention: boolean): View | null {
  if (!a || !b || a.rows !== b.rows || (!attention && a.cols !== b.cols)) return null;
  const cols = Math.min(a.cols, b.cols);
  const values = new Float32Array(a.rows * cols);
  for (let r = 0; r < a.rows; r++) {
    for (let c = 0; c < cols; c++) values[r * cols + c] = b.values[r * b.cols + c] - a.values[r * a.cols + c];
  }
  return { rows: a.rows, cols, values };
}

export function tensorDisplay(a: View | null, b: View | null, side: Side, stage?: number,
  owner?: string | null, weight = false): MatrixDisplay {
  const delta = !weight && side === "diff";
  const probability = !weight && (stage === 8 || isSoftmax(owner));
  const signed = delta || !probability;
  const view = weight ? a : delta ? difference(a, b, stage === 7 || stage === 8) : side === "B" ? b : a;
  const name = weight ? "Weights W" : isSoftmax(owner) ? "Output probabilities" : STAGE_LABELS[stage ?? -1] ?? "Activation";
  let M = 0;
  let available = false;
  for (const source of delta || weight ? [view] : [a, b]) {
    if (!source) continue;
    for (const v of source.values) {
      if (!Number.isFinite(v) || (!signed && v < 0)) continue;
      if (source === view) available = true;
      M = Math.max(M, Math.abs(v));
    }
  }
  return { view, base: (side === "B" && !weight ? b : a)?.values ?? null,
    scale: { M, signed, available, quantity: (delta ? "Δ " : "") + name,
      unit: weight ? "parameter" : probability ? "probability" : stage === 7 ? "score" : "activation" } };
}

export function matrixDisplay(detail: ExplorerDetailPath | null, side: Side,
  a: PositionSnapshot | null, b: PositionSnapshot | null, posA: number, posB: number,
  weights: Float32Array | null, shape: {rows: number; cols: number} | null): MatrixDisplay | null {
  if (detail?.mode !== "matrix" || !detail.tensor) return null;
  const { layer, stage } = detail.tensor;
  if (detail.matrixSource === "weight") {
    const view = shape && weights && shape.rows === detail.rows && shape.cols === detail.cols &&
      weights.length === shape.rows * shape.cols ? { ...shape, values: weights } : null;
    return tensorDisplay(view, null, side, stage, detail.ownerId, true);
  }
  const read = (snap: PositionSnapshot | null, pos: number) =>
    activationView(snap, layer, stage, detail.attHead ?? -1, pos, detail.ownerId);
  const result = tensorDisplay(read(a, posA), read(b, posB), side, stage, detail.ownerId);
  const v = result.view;
  if (v && stage !== 7 && stage !== 8) {
    result.view = { ...v, rows: detail.rows ?? v.rows, cols: detail.cols ?? v.cols };
  }
  return result;
}

export function matrixIntensity(v: number, scale: MatrixScale) {
  return scale.M > 0 && Number.isFinite(v) ? Math.min(1, Math.abs(v) / scale.M) : 0;
}

// Interpolate in display sRGB. Three.Color.setHex converts once to linear working RGB.
export function matrixHex(v: number, scale: MatrixScale): number {
  if (!scale.available || !Number.isFinite(v) || (!scale.signed && v < 0)) return 0x737b85;
  const t = matrixIntensity(v, scale);
  const end = v < 0 ? 0xfbbf24 : 0x2dd4bf;
  const channel = (shift: number) => {
    const start = (0x1e293b >> shift) & 255;
    return Math.round(start + (((end >> shift) & 255) - start) * t);
  };
  return (channel(16) << 16) | (channel(8) << 8) | channel(0);
}

export function matrixCss(v: number, scale: MatrixScale) {
  return "#" + matrixHex(v, scale).toString(16).padStart(6, "0");
}

export function matrixGradient(scale: MatrixScale) {
  const at = (t: number) => matrixCss(t * scale.M, scale);
  if (!scale.available || !scale.M) return at(0);
  return "linear-gradient(90deg, " + (scale.signed ? [at(-1), at(0), at(1)] : [at(0), at(1)]).join(", ") + ")";
}
