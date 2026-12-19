export type MatrixLinkMode = "selected" | "row" | "column" | "filtered" | "all";

/** How many x·W connections a LOD3 mode draws. All is rows×cols, never a silent Top-K. */
export function matrixLinkCount(
  mode: MatrixLinkMode,
  rows: number,
  cols: number,
  row: number | null,
  col: number | null,
): number {
  if (mode === "selected") return row != null && col != null ? 1 : 0;
  if (mode === "row") return row != null ? cols : 0;
  if (mode === "column") return col != null ? rows : 0;
  if (mode === "filtered") {
    if (row != null) return cols;
    if (col != null) return rows;
    return 0;
  }
  return rows * cols;
}
