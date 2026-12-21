/** Attention matrices can have different token strides in the displayed capture. */
export function matrixToHeatIndex(flat: number, matrixCols: number, attentionCols?: number): number | null {
  if (attentionCols == null) return flat;
  const row = Math.floor(flat / matrixCols), col = flat % matrixCols;
  return col < attentionCols ? row * attentionCols + col : null;
}

export function heatToMatrixIndex(index: number, matrixCols: number, attentionCols?: number): number | null {
  if (attentionCols == null) return index;
  const row = Math.floor(index / attentionCols), col = index % attentionCols;
  return col < matrixCols ? row * matrixCols + col : null;
}
