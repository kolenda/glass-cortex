import { Vector3 } from "three";
import { stageWorld } from "./explorerLayout3d.ts";
import type { ExplorerDetailPath } from "./explorerNavTypes";
import type { OperationTrace } from "../inspection/operationTrace";

export type DetailPort = {
  id: string;
  label: string;
  role: "input" | "param" | "op" | "output";
  world: [number, number, number];
  half: [number, number, number];
  pickable: boolean;
};

export type DetailLayout = {
  revision: number;
  anchor: [number, number, number];
  ports: DetailPort[];
  bounds: { min: Vector3; max: Vector3 };
};

let detailRevision = 0;

const TILE_HALF: [number, number, number] = [0.55, 0.42, 0.04];
const PORT_HALF: [number, number, number] = [0.14, 0.12, 0.08];

/** Longer side of a YZ matrix, in world units. Rows run along Y, columns along Z. */
export const MATRIX_LONG = 5.6;
export const MATRIX_GAP = 0.85;

export function matrixExtent(rows: number, cols: number): { height: number; width: number } {
  const r = Math.max(1, rows);
  const c = Math.max(1, cols);
  if (c >= r) return { width: MATRIX_LONG, height: MATRIX_LONG * (r / c) };
  return { height: MATRIX_LONG, width: MATRIX_LONG * (c / r) };
}

/** Place a tall detail above the floor (y ≈ -1.83). */
export function detailCenterY(anchorY: number, height: number): number {
  const half = height / 2;
  return Math.max(anchorY, half - 1.45);
}

export function detailFocusAabb(
  anchor: Vector3,
  mode: "matrix" | "operation",
  rows: number,
  cols: number,
): { min: Vector3; max: Vector3 } {
  if (mode === "matrix") {
    const { height, width } = matrixExtent(rows, cols);
    const y = detailCenterY(anchor.y, height);
    const halfZ = width / 2 + 0.35;
    const halfY = height / 2 + 0.28;
    return {
      min: new Vector3(anchor.x - MATRIX_GAP - 0.35, y - halfY, anchor.z - halfZ),
      max: new Vector3(anchor.x + MATRIX_GAP + 0.55, y + halfY, anchor.z + halfZ),
    };
  }
  const n = Math.max(rows, cols, 8);
  const height = Math.min(MATRIX_LONG, Math.max(2.4, n * 0.07));
  const y = detailCenterY(anchor.y, height);
  return {
    min: new Vector3(anchor.x - 1.7, y - height / 2 - 0.25, anchor.z - 0.45),
    max: new Vector3(anchor.x + 2.4, y + height / 2 + 0.35, anchor.z + 0.45),
  };
}

/** YZ-facing detail subtree at owner stage anchor (plan §5.2). */
export function buildDetailLayout(
  cx: number,
  detail: ExplorerDetailPath,
  trace: OperationTrace | null,
): DetailLayout {
  const anchorV = stageWorld(stageFromOwner(detail.ownerId), cx);
  const anchor: [number, number, number] = [anchorV.x, anchorV.y, anchorV.z];
  const ports: DetailPort[] = [];
  const bounds = {
    min: new Vector3(Infinity, Infinity, Infinity),
    max: new Vector3(-Infinity, -Infinity, -Infinity),
  };
  const touch = (p: Vector3, half: [number, number, number]) => {
    bounds.min.min(new Vector3(p.x - half[0], p.y - half[1], p.z - half[2]));
    bounds.max.max(new Vector3(p.x + half[0], p.y + half[1], p.z + half[2]));
  };

  if (detail.mode === "matrix") {
    const p = new Vector3(anchor[0], anchor[1], anchor[2]);
    ports.push({
      id: "detail/matrix",
      label: "Matrix",
      role: "op",
      world: anchor,
      half: TILE_HALF,
      pickable: true,
    });
    touch(p, TILE_HALF);
  } else if (detail.mode === "operation" && trace) {
    const x0 = anchor[0] - 1.1;
    const x1 = anchor[0] + 1.1;
    const terms = trace.terms ?? [];
    const n = Math.min(terms.length, 12);
    const spanY = Math.max(0.5, n * 0.09);
    for (let i = 0; i < n; i++) {
      const y = anchor[1] + spanY / 2 - (i + 0.5) * (spanY / Math.max(1, n));
      const w: [number, number, number] = [x0, y, anchor[2]];
      ports.push({
        id: `detail/term:${i}`,
        label: `term ${i}`,
        role: "input",
        world: w,
        half: PORT_HALF,
        pickable: true,
      });
      touch(new Vector3(...w), PORT_HALF);
    }
    ports.push({
      id: "detail/op",
      label: "Σ",
      role: "op",
      world: [anchor[0], anchor[1], anchor[2]],
      half: PORT_HALF,
      pickable: false,
    });
    touch(new Vector3(anchor[0], anchor[1], anchor[2]), PORT_HALF);
    ports.push({
      id: "detail/result",
      label: "out",
      role: "output",
      world: [x1, anchor[1], anchor[2]],
      half: PORT_HALF,
      pickable: true,
    });
    touch(new Vector3(x1, anchor[1], anchor[2]), PORT_HALF);
  }

  if (!Number.isFinite(bounds.min.x)) {
    bounds.min.set(anchor[0] - 1, anchor[1] - 1, anchor[2] - 1);
    bounds.max.set(anchor[0] + 1, anchor[1] + 1, anchor[2] + 1);
  }

  detailRevision++;
  return { revision: detailRevision, anchor, ports, bounds };
}

function stageFromOwner(ownerId: string): number {
  const m = /^block\/\d+\/(\d+)$/.exec(ownerId);
  if (m) return Number(m[1]);
  if (ownerId === "embedding/table") return 0;
  if (ownerId.startsWith("output/")) return 19;
  return 10;
}

export function mergeDetailBounds(
  base: { min: Vector3; max: Vector3 },
  detail: DetailLayout | null,
): { min: Vector3; max: Vector3 } {
  if (!detail) return base;
  return {
    min: base.min.clone().min(detail.bounds.min),
    max: base.max.clone().max(detail.bounds.max),
  };
}