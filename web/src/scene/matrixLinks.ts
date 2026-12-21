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
import type { ExplorerDetailPath } from "./explorerNavTypes";

/** Only linear weight matrices have column inputs and row outputs. */
export function hasLinearMatrixOperands(detail: ExplorerDetailPath | null | undefined): boolean {
  if (detail?.mode !== "matrix" || detail.matrixSource !== "weight" || !detail.tensor) return false;
  const { layer, stage } = detail.tensor;
  if (detail.ownerId === "output/projection") return layer === -1 && stage === 19;
  return layer >= 0 && detail.ownerId === `block/${layer}/${stage}` && [2, 3, 4, 10, 13, 14, 16].includes(stage);
}
