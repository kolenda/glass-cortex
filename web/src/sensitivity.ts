export const DIM = 64;
export const LAYERS = 5;
export const PAIR_COUNT = 10;
export const SENS_FLOATS = PAIR_COUNT * DIM * DIM;

export function pairIndex(L: number, M: number): number {
  let idx = 0;
  for (let a = 0; a < LAYERS; a++) {
    for (let b = a + 1; b < LAYERS; b++) {
      if (a === L && b === M) return idx;
      idx++;
    }
  }
  return -1;
}

export function sensAt(
  data: Float32Array,
  L: number,
  M: number,
  i: number,
  j: number,
): number {
  const p = pairIndex(L, M);
  if (p < 0) return 0;
  return data[p * DIM * DIM + i * DIM + j];
}

export function gridPos(dimIndex: number): { row: number; col: number } {
  return { row: Math.floor(dimIndex / 8), col: dimIndex % 8 };
}

export type FiberEdge = {
  sourceLayer: number;
  sourceDim: number;
  targetLayer: number;
  targetDim: number;
  strength: number;
  intermediate: boolean;
};

export function buildFiberList(
  sens: Float32Array,
  opts: {
    adjacentOnly: boolean;
    topK: number;
    minAbs: number;
    highlightLayer?: number;
    highlightDim?: number;
    selectionMode?: "none" | "incoming" | "outgoing" | "both";
  },
): FiberEdge[] {
  const edges: FiberEdge[] = [];
  const pushPair = (L: number, M: number, limit: number) => {
    for (let i = 0; i < DIM; i++) {
      const candidates: FiberEdge[] = [];
      for (let j = 0; j < DIM; j++) {
        const s = sensAt(sens, L, M, i, j);
        if (!Number.isFinite(s) || Math.abs(s) < opts.minAbs) continue;
        candidates.push({
          sourceLayer: L,
          sourceDim: i,
          targetLayer: M,
          targetDim: j,
          strength: s,
          intermediate: M - L > 1,
        });
      }
      candidates.sort(
        (a, b) =>
          Math.abs(b.strength) - Math.abs(a.strength) ||
          a.targetDim - b.targetDim,
      );
      edges.push(...candidates.slice(0, limit));
    }
  };

  const selL = opts.highlightLayer;
  const selD = opts.highlightDim;
  if (selL !== undefined && selD !== undefined) {
    const topSel = Math.min(64, opts.topK);
    const rank = (
      list: FiberEdge[],
      L: number,
      M: number,
      fixSourceDim: number | null,
      fixTargetDim: number | null,
    ) => {
      const candidates: FiberEdge[] = [];
      for (let i = 0; i < DIM; i++) {
        for (let j = 0; j < DIM; j++) {
          if (fixSourceDim !== null && i !== fixSourceDim) continue;
          if (fixTargetDim !== null && j !== fixTargetDim) continue;
          const s = sensAt(sens, L, M, i, j);
          if (!Number.isFinite(s) || Math.abs(s) < opts.minAbs) continue;
          candidates.push({
            sourceLayer: L,
            sourceDim: i,
            targetLayer: M,
            targetDim: j,
            strength: s,
            intermediate: M - L > 1,
          });
        }
      }
      candidates.sort(
        (a, b) =>
          Math.abs(b.strength) - Math.abs(a.strength) ||
          a.sourceDim - b.sourceDim ||
          a.targetDim - b.targetDim,
      );
      list.push(...candidates.slice(0, topSel));
    };
    for (let L = 0; L < selL; L++) rank(edges, L, selL, null, selD);
    for (let M = selL + 1; M < LAYERS; M++) rank(edges, selL, M, selD, null);
    return edges;
  }

  for (let L = 0; L < LAYERS - 1; L++) {
    const Mmax = opts.adjacentOnly ? L + 2 : LAYERS;
    for (let M = L + 1; M < Mmax; M++) {
      pushPair(L, M, opts.topK);
    }
  }
  return edges;
}