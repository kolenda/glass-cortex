import type { ExplorerLod } from "./explorerLayout";

export type ExplorerDetailMode = "none" | "matrix" | "operation";

export type ExplorerTensorAddress = {
  layer: number;
  stage: number;
  index?: number;
  head?: number;
  t?: number;
};

/** Detail context on top of LOD0–2 (plan §5.1). */
export type ExplorerDetailPath = {
  mode: ExplorerDetailMode;
  ownerId: string;
  opId?: string;
  tensor?: ExplorerTensorAddress;
  outputIndex?: number;
  termIndex?: number;
  /** Tile aggregation level (LOD3 zoom). */
  tileLevel?: number;
  attHead?: number;
  /** LOD3: show parameter matrix (weight) instead of activation slice. */
  matrixSource?: "activation" | "weight";
  /** Weight or activation shape for framing. rows = outputs, cols = inputs. */
  rows?: number;
  cols?: number;
};

export type ExplorerNavState = {
  lod: ExplorerLod;
  expandedLayer: number | null;
  detail: ExplorerDetailPath | null;
};

export type ExplorerNavFrame = ExplorerNavState & {
  selectedNodeId: string | null;
  camera: { position: [number, number, number]; target: [number, number, number] } | null;
};