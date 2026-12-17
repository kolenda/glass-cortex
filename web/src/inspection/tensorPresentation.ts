/** Map capture shape to heatmap grid (presentation only). */
export function presentationGrid(
  rows: number,
  cols: number,
  length: number,
): { rows: number; cols: number } {
  if (length === 64 && rows * cols === 64) return { rows: 8, cols: 8 };
  if (length === 172) return { rows: 11, cols: 16 };
  if (length === 512) return { rows: 32, cols: 16 };
  if (rows > 1 && cols > 1) return { rows, cols };
  if (length <= 64) return { rows: 8, cols: 8 };
  if (length <= 172) return { rows: 11, cols: 16 };
  if (length <= 512) return { rows: 32, cols: 16 };
  const colsOut = Math.min(32, Math.max(8, Math.ceil(Math.sqrt(length))));
  const rowsOut = Math.ceil(length / colsOut);
  return { rows: rowsOut, cols: colsOut };
}