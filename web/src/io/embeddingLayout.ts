import { Vector3 } from "three";
import { vocabLocalPosition } from "./vocabularyGridLayout.ts";
import { EMBED_DIM, EMBED_VECTOR_COLS, EMBED_VOCAB, vectorPanelCell } from "./embedding.ts";

export type EmbedStation = "prompt" | "vocab" | "matrix" | "vector" | "l0";
export type MatrixViewMode = "overview" | "detail";

export const EMBED_YAW_DEG = 24;
export const EMBED_PITCH_DEG = 16;
export const EMBED_FOV_DEG = 28;

export const STATION_ORIGIN: Record<EmbedStation, [number, number, number]> = {
  prompt: [-8.15, 1.92, 0.72],
  vocab: [-4.85, 0.02, 0],
  matrix: [0.18, 0.0, 0],
  vector: [3.95, 0.58, 0.2],
  l0: [6.62, 0.58, 0.2],
};

export const VOCAB_STATION_SCALE = 0.58;

export const MATRIX_OVERVIEW = { width: 2.72, height: 3.55 };
export const MATRIX_DETAIL = { width: 2.72, height: 4.25 };
export const MATRIX_DETAIL_ROWS = 48;

export const VECTOR_PANEL = { width: 1.68, height: 1.68 };
export const PROMPT_TILE = { width: 0.62, height: 0.46, depth: 0.1, gap: 0.12 };

export function matrixSize(mode: MatrixViewMode): { width: number; height: number } {
  return mode === "detail" ? MATRIX_DETAIL : MATRIX_OVERVIEW;
}

export function matrixRowWindow(
  mode: MatrixViewMode,
  selectedRow: number | null,
  rows = EMBED_VOCAB,
  selectedRowB: number | null = null,
): { r0: number; r1: number } {
  if (mode !== "detail" || selectedRow == null) return { r0: 0, r1: rows };
  const other = selectedRowB != null && selectedRowB !== selectedRow ? selectedRowB : null;
  if (other != null) {
    const lo = Math.min(selectedRow, other);
    const hi = Math.max(selectedRow, other);
    if (hi - lo + 1 > MATRIX_DETAIL_ROWS) return { r0: 0, r1: rows };
    const pad = Math.floor((MATRIX_DETAIL_ROWS - (hi - lo + 1)) / 2);
    let r0 = Math.max(0, lo - pad);
    let r1 = Math.min(rows, r0 + MATRIX_DETAIL_ROWS);
    r0 = Math.max(0, r1 - MATRIX_DETAIL_ROWS);
    return { r0, r1 };
  }
  const half = Math.floor(MATRIX_DETAIL_ROWS / 2);
  let r0 = Math.max(0, selectedRow - half);
  let r1 = Math.min(rows, r0 + MATRIX_DETAIL_ROWS);
  r0 = Math.max(0, r1 - MATRIX_DETAIL_ROWS);
  return { r0, r1 };
}

/** Local matrix coordinates. Row 0 at the top. Addressing stays exact. */
export function matrixLocalPosition(
  row: number,
  col: number,
  mode: MatrixViewMode,
  selectedRow: number | null,
  rows = EMBED_VOCAB,
  cols = EMBED_DIM,
  selectedRowB: number | null = null,
): [number, number, number] {
  const { width, height } = matrixSize(mode);
  const { r0, r1 } = matrixRowWindow(mode, selectedRow, rows, selectedRowB);
  const span = Math.max(1, r1 - r0);
  const x = ((col + 0.5) / cols - 0.5) * width;
  const y = (0.5 - (row - r0 + 0.5) / span) * height;
  return [x, y, 0.02];
}

export function matrixUvToCell(
  u: number,
  v: number,
  mode: MatrixViewMode,
  selectedRow: number | null,
  rows = EMBED_VOCAB,
  cols = EMBED_DIM,
  selectedRowB: number | null = null,
): { row: number; col: number } | null {
  if (u < 0 || u > 1 || v < 0 || v > 1) return null;
  const { r0, r1 } = matrixRowWindow(mode, selectedRow, rows, selectedRowB);
  const span = Math.max(1, r1 - r0);
  const col = Math.min(cols - 1, Math.max(0, Math.floor(u * cols)));
  const row = Math.min(r1 - 1, Math.max(r0, r0 + Math.floor((1 - v) * span)));
  return { row, col };
}

export function vocabStationWorld(tokenId: number): [number, number, number] {
  const [x, y, z] = vocabLocalPosition(tokenId);
  const o = STATION_ORIGIN.vocab;
  return [o[0] + x * VOCAB_STATION_SCALE, o[1] + y * VOCAB_STATION_SCALE, o[2] + z * VOCAB_STATION_SCALE];
}

export function matrixStationWorld(
  row: number,
  col: number,
  mode: MatrixViewMode,
  selectedRow: number | null,
  selectedRowB: number | null = null,
): [number, number, number] {
  const [x, y, z] = matrixLocalPosition(row, col, mode, selectedRow, EMBED_VOCAB, EMBED_DIM, selectedRowB);
  const o = STATION_ORIGIN.matrix;
  return [o[0] + x, o[1] + y, o[2] + z];
}

export function vectorLocalPosition(dim: number): [number, number, number] {
  const { row, col } = vectorPanelCell(dim);
  const x = ((col + 0.5) / EMBED_VECTOR_COLS - 0.5) * VECTOR_PANEL.width;
  const y = (0.5 - (row + 0.5) / EMBED_VECTOR_COLS) * VECTOR_PANEL.height;
  return [x, y, 0.08];
}

export function vectorStationWorld(dim: number, station: "vector" | "l0"): [number, number, number] {
  const [x, y, z] = vectorLocalPosition(dim);
  const o = STATION_ORIGIN[station];
  return [o[0] + x, o[1] + y, o[2] + z];
}

export function promptTileLocal(indexInWindow: number, visibleCount: number): [number, number, number] {
  const total = visibleCount * PROMPT_TILE.width + Math.max(0, visibleCount - 1) * PROMPT_TILE.gap;
  const x = -total / 2 + PROMPT_TILE.width / 2 + indexInWindow * (PROMPT_TILE.width + PROMPT_TILE.gap);
  return [x, 0, 0.06];
}

export function promptStationWorld(indexInWindow: number, visibleCount: number): [number, number, number] {
  const [x, y, z] = promptTileLocal(indexInWindow, visibleCount);
  const o = STATION_ORIGIN.prompt;
  return [o[0] + x, o[1] + y, o[2] + z];
}

function panelCorners(origin: [number, number, number], width: number, height: number, pad = 0.18): Vector3[] {
  const hw = width / 2 + pad;
  const hh = height / 2 + pad;
  const [ox, oy, oz] = origin;
  return [
    new Vector3(ox - hw, oy - hh, oz),
    new Vector3(ox + hw, oy - hh, oz),
    new Vector3(ox + hw, oy + hh, oz),
    new Vector3(ox - hw, oy + hh, oz),
  ];
}

export function stationCorners(station: EmbedStation, mode: MatrixViewMode = "overview"): Vector3[] {
  if (station === "prompt") return panelCorners(STATION_ORIGIN.prompt, 6.8, 0.95, 0.24);
  if (station === "vocab") {
    return panelCorners(STATION_ORIGIN.vocab, 2.8 * VOCAB_STATION_SCALE + 0.28, 5.6 * VOCAB_STATION_SCALE + 0.28, 0.18);
  }
  if (station === "matrix") {
    const size = matrixSize(mode);
    return panelCorners(STATION_ORIGIN.matrix, size.width, size.height, 0.28);
  }
  return panelCorners(STATION_ORIGIN[station], VECTOR_PANEL.width, VECTOR_PANEL.height, 0.22);
}

export function embeddingFitCorners(mode: MatrixViewMode = "overview"): Vector3[] {
  return (["prompt", "vocab", "matrix", "vector", "l0"] as EmbedStation[]).flatMap((s) => stationCorners(s, mode));
}

export function stationCenter(station: EmbedStation): Vector3 {
  const o = STATION_ORIGIN[station];
  return new Vector3(o[0], o[1], o[2]);
}
