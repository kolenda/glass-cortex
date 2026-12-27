import { activationSlice } from "../inspection/tensorResolver.ts";
import type { PositionSnapshot } from "../inspection/types.ts";
import type { VocabularyEntry } from "./vocabulary.ts";

/** Stories260K embedding table. Verify against model metadata at runtime. */
export const EMBED_VOCAB = 512;
export const EMBED_DIM = 64;
export const EMBED_WEIGHT_ID = 0;
/**
 * TOKEN_EMBED is not layered. C accepts layer <= 0 and rejects layer > 0.
 * Existing inspectTensor callers use layer 0 (`req.layer ?? 0`).
 */
export const EMBED_WEIGHT_LAYER = 0;
export const EMBED_MODEL_KEY = "stories260K";
export const EMBED_ASSET_VERSION = "stories260K-v1";
export const EMBED_VECTOR_COLS = 8;

export type EmbedSide = "A" | "B" | "diff";
export type L0Status = "captured" | "unavailable" | "mismatch-position";

export type PromptToken = {
  position: number;
  tokenId: number;
  text: string;
  tokenClass: VocabularyEntry["tokenClass"] | "unknown";
  special: boolean;
};

export function embedCacheKey(model = EMBED_MODEL_KEY, assetVersion = EMBED_ASSET_VERSION): string {
  return `${model}:${assetVersion}:w${EMBED_WEIGHT_ID}`;
}

export function assertEmbedAddress(tokenId: number, dim: number, vocab = EMBED_VOCAB, dimSize = EMBED_DIM): void {
  if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= vocab) {
    throw new RangeError(`tokenId ${tokenId}`);
  }
  if (!Number.isInteger(dim) || dim < 0 || dim >= dimSize) {
    throw new RangeError(`dim ${dim}`);
  }
}

/** Row-major: index = tokenId * dimSize + j. */
export function embedFlatIndex(tokenId: number, dim: number, dimSize = EMBED_DIM, vocab = EMBED_VOCAB): number {
  assertEmbedAddress(tokenId, dim, vocab, dimSize);
  return tokenId * dimSize + dim;
}

export function embedRowFromFlat(flat: number, dimSize = EMBED_DIM): number {
  return Math.floor(flat / dimSize);
}

export function embedColFromFlat(flat: number, dimSize = EMBED_DIM): number {
  return flat % dimSize;
}

/** Visual reshape of the 64-vector onto an 8×8 panel. Flat index is preserved. */
export function vectorPanelCell(dim: number, cols = EMBED_VECTOR_COLS): { row: number; col: number } {
  if (!Number.isInteger(dim) || dim < 0 || dim >= EMBED_DIM) throw new RangeError(`dim ${dim}`);
  return { row: Math.floor(dim / cols), col: dim % cols };
}

export function extractEmbedRow(
  matrix: Float32Array,
  tokenId: number,
  dimSize = EMBED_DIM,
  vocab = EMBED_VOCAB,
): Float32Array {
  if (tokenId < 0 || tokenId >= vocab) throw new RangeError(`tokenId ${tokenId}`);
  const start = tokenId * dimSize;
  if (start + dimSize > matrix.length) throw new RangeError("matrix too small");
  return matrix.subarray(start, start + dimSize);
}

export function copyEmbedRow(
  matrix: Float32Array,
  tokenId: number,
  dimSize = EMBED_DIM,
  vocab = EMBED_VOCAB,
): Float32Array {
  return new Float32Array(extractEmbedRow(matrix, tokenId, dimSize, vocab));
}

export function deltaVectors(b: ArrayLike<number> | null, a: ArrayLike<number> | null): Float32Array | null {
  if (!b || !a || b.length !== a.length) return null;
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = Number(b[i]) - Number(a[i]);
  return out;
}

export function maxAbsOf(values: ArrayLike<number> | null | undefined): number {
  if (!values || values.length === 0) return 0;
  let m = 0;
  for (let i = 0; i < values.length; i++) {
    const v = Math.abs(Number(values[i]));
    if (Number.isFinite(v) && v > m) m = v;
  }
  return m;
}

export function vectorsEqual(a: ArrayLike<number> | null, b: ArrayLike<number> | null): boolean {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export function maxAbsDiff(a: ArrayLike<number> | null, b: ArrayLike<number> | null): number | null {
  if (!a || !b || a.length !== b.length) return null;
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(Number(a[i]) - Number(b[i])));
  return m;
}

/**
 * Captured Block L0 input. Never substitutes embedding weights.
 * Snapshot position must match the selected prompt occurrence.
 */
export function capturedL0(
  snap: PositionSnapshot | null | undefined,
  expectedPosition: number | null,
): { values: Float32Array | null; status: L0Status } {
  if (expectedPosition == null) return { values: null, status: "unavailable" };
  if (!snap) return { values: null, status: "unavailable" };
  if (snap.position !== expectedPosition) return { values: null, status: "mismatch-position" };
  const slice = activationSlice(snap, 0, 0);
  if (!slice || slice.length < EMBED_DIM) return { values: null, status: "unavailable" };
  return { values: slice.subarray(0, EMBED_DIM), status: "captured" };
}

export function promptTokensFromIds(
  ids: readonly number[] | null | undefined,
  labels: readonly string[] | null | undefined,
  vocabulary: VocabularyEntry[] | null | undefined,
): PromptToken[] {
  if (!ids) return [];
  return ids.map((tokenId, position) => {
    const entry = vocabulary?.[tokenId];
    const label = labels?.[position];
    const text = entry?.display || (label === "" ? "␠" : label) || `#${tokenId}`;
    return {
      position,
      tokenId,
      text,
      tokenClass: entry?.tokenClass ?? "unknown",
      special: entry?.tokenClass === "special" || tokenId < 3,
    };
  });
}

export function occurrencesOf(ids: readonly number[] | null | undefined, tokenId: number): number[] {
  if (!ids) return [];
  const out: number[] = [];
  for (let i = 0; i < ids.length; i++) if (ids[i] === tokenId) out.push(i);
  return out;
}

/**
 * Keep an explicit occurrence. Do not invent a position for a vocabulary-only ID.
 * If the current inspect position already holds this ID, keep that occurrence.
 */
export function resolvePromptPosition(
  ids: readonly number[] | null | undefined,
  tokenId: number,
  preferred: number | null,
  inspectPosition: number | null,
): number | null {
  if (!ids) return preferred;
  if (preferred != null && preferred >= 0 && preferred < ids.length && ids[preferred] === tokenId) return preferred;
  if (inspectPosition != null && inspectPosition >= 0 && inspectPosition < ids.length && ids[inspectPosition] === tokenId) {
    return inspectPosition;
  }
  const hits = occurrencesOf(ids, tokenId);
  return hits.length === 1 ? hits[0] : null;
}

export function promptWindow(
  length: number,
  selected: number | null,
  maxVisible = 12,
): { start: number; end: number } {
  if (length <= maxVisible) return { start: 0, end: length };
  const focus = selected == null ? 0 : Math.max(0, Math.min(length - 1, selected));
  let start = Math.max(0, focus - Math.floor(maxVisible / 2));
  let end = start + maxVisible;
  if (end > length) {
    end = length;
    start = Math.max(0, end - maxVisible);
  }
  return { start, end };
}

export function sideTokenId(
  side: EmbedSide,
  idA: number | null,
  idB: number | null,
): { idA: number | null; idB: number | null; displayId: number | null } {
  if (side === "A") return { idA, idB, displayId: idA };
  if (side === "B") return { idA, idB, displayId: idB };
  return { idA, idB, displayId: idA ?? idB };
}

export function lookupFormula(tokenId: number, dim: number): string {
  return `embedding[${dim}] = W_embed[${tokenId}, ${dim}]`;
}

export function flatAddressFormula(tokenId: number, dim: number, dimSize = EMBED_DIM): string {
  const index = tokenId * dimSize + dim;
  return `index = ${tokenId} * ${dimSize} + ${dim} = ${index}`;
}
