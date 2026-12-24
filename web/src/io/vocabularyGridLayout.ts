import { Vector3 } from "three";
import { matrixExtent } from "../scene/detailLayout.ts";

/** Stories260K tokenizer grid — stable ID → cell mapping. */
export const VOCAB_GRID_COLS = 32;
export const VOCAB_GRID_ROWS = 16;
export const VOCAB_TOKEN_COUNT = 512;

export const vocabGridExtent = matrixExtent(VOCAB_GRID_ROWS, VOCAB_GRID_COLS);

export function vocabGridCell(tokenId: number): { col: number; row: number } {
  if (tokenId < 0 || tokenId >= VOCAB_TOKEN_COUNT) throw new RangeError(`tokenId ${tokenId}`);
  return { col: tokenId % VOCAB_GRID_COLS, row: Math.floor(tokenId / VOCAB_GRID_COLS) };
}

/** Local panel coordinates: rows grow downward, column 0 at left. */
export function vocabLocalPosition(tokenId: number): [number, number, number] {
  const { col, row } = vocabGridCell(tokenId);
  const { width, height } = vocabGridExtent;
  const x = ((col + 0.5) / VOCAB_GRID_COLS - 0.5) * width;
  const y = (0.5 - (row + 0.5) / VOCAB_GRID_ROWS) * height;
  return [x, y, 0.06];
}

export function vocabPanelCornerLocals(): Vector3[] {
  const { width, height } = vocabGridExtent;
  const z = 0;
  const hw = width / 2;
  const hh = height / 2;
  const pad = 0.1;
  return [
    new Vector3(-hw - pad, -hh - pad, z),
    new Vector3(hw + pad, -hh - pad, z),
    new Vector3(hw + pad, hh + pad, z),
    new Vector3(-hw - pad, hh + pad, z),
  ];
}

export function vocabCellSize(): { stepX: number; stepY: number } {
  const { width, height } = vocabGridExtent;
  return { stepX: width / VOCAB_GRID_COLS, stepY: height / VOCAB_GRID_ROWS };
}