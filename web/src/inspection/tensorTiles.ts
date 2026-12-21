import { stats1d } from "./tensorStats";

export type TensorTile = {
  id: string;
  r0: number;
  r1: number;
  c0: number;
  c1: number;
  count: number;
  min: number;
  max: number;
  mean: number;
  rms: number;
};

function tileStats(
  values: Float32Array,
  rows: number,
  cols: number,
  r0: number,
  r1: number,
  c0: number,
  c1: number,
): Omit<TensorTile, "id" | "r0" | "r1" | "c0" | "c1"> | null {
  const buf: number[] = [];
  for (let r = r0; r < r1; r++) {
    for (let c = c0; c < c1; c++) {
      const i = r * cols + c;
      if (i < values.length && Number.isFinite(values[i])) buf.push(values[i]);
    }
  }
  const s = stats1d(buf);
  if (!s) {
    // An unavailable cell keeps its address and missing color. Shape padding has no cell.
    if (r0 * cols + c0 >= values.length) return null;
    return { count: 0, min: NaN, max: NaN, mean: NaN, rms: NaN };
  }
  return { count: buf.length, min: s.min, max: s.max, mean: s.mean, rms: s.rms };
}

/** Build non-hierarchical tiles at a given power-of-two block size. */
export function tilesAtBlockSize(
  values: Float32Array,
  rows: number,
  cols: number,
  blockRows: number,
  blockCols: number,
  idPrefix = "t",
): TensorTile[] {
  const out: TensorTile[] = [];
  for (let r0 = 0; r0 < rows; r0 += blockRows) {
    const r1 = Math.min(rows, r0 + blockRows);
    for (let c0 = 0; c0 < cols; c0 += blockCols) {
      const c1 = Math.min(cols, c0 + blockCols);
      const st = tileStats(values, rows, cols, r0, r1, c0, c1);
      if (!st) continue;
      out.push({
        id: `${idPrefix}:${r0},${c0}`,
        r0,
        r1,
        c0,
        c1,
        ...st,
      });
    }
  }
  return out;
}

/**
 * Choose block size from approx cell size in px.
 * Split when children would be >=8px; merge aggregates when <5px.
 */
export function tilesForViewport(
  values: Float32Array,
  rows: number,
  cols: number,
  gridWidthPx: number,
  gridHeightPx: number,
  targetCellPx = 12,
): TensorTile[] {
  const cellW = gridWidthPx / cols;
  const cellH = gridHeightPx / rows;
  const cellPx = Math.min(cellW, cellH);
  let block = 1;
  while (block * 2 <= rows && block * 2 <= cols && cellPx * (block * 2) < targetCellPx) {
    block *= 2;
  }
  // Split when cells would be ≥8px at half block; keep coarse merge when full block <5px.
  while (block > 1 && cellPx * block >= 8 && cellPx * (block / 2) >= 8) {
    block = Math.max(1, block / 2);
  }
  if (cellPx * block < 5) {
    while (block * 2 <= rows && block * 2 <= cols && cellPx * (block * 2) < 5) block *= 2;
  }
  return tilesAtBlockSize(values, rows, cols, block, block);
}

export function flatIndex(rows: number, cols: number, r: number, c: number): number {
  return r * cols + c;
}

export function signedColor(mean: number, min: number, max: number): [number, number, number] {
  const span = Math.max(1e-8, Math.max(Math.abs(min), Math.abs(max)));
  const t = (mean / span + 1) * 0.5;
  const clamped = Math.max(0, Math.min(1, t));
  const r = clamped < 0.5 ? 0.2 + clamped * 1.2 : 1;
  const g = clamped < 0.5 ? 0.4 + clamped : 1.1 - clamped;
  const b = 0.35 + clamped * 0.5;
  return [r, g, b];
}