import { Vector3 } from "three";
import { getRenderSettings } from "../render/renderSettingsStore.ts";
import { panelCornerPoints, panelOrigin } from "./layoutRuntime.ts";
import type { ExplorerLod } from "./explorerLayout.ts";
import type { ModelGraph, ModelEdge, ModelNode } from "../inspection/modelGraph.ts";
import { nodesForLod, nodeById } from "../inspection/modelGraph.ts";
import type { ExplorerDetailPath } from "./explorerNavTypes.ts";
import type { OperationTrace } from "../inspection/operationTrace.ts";
import { detailFocusAabb, MATRIX_GAP } from "./detailLayout.ts";

function detailStageFromOwner(ownerId: string): number {
  const m = /^block\/\d+\/(\d+)$/.exec(ownerId);
  if (m) return Number(m[1]);
  if (ownerId === "embedding/table") return 0;
  if (ownerId.startsWith("output/")) return 19;
  return 10;
}

export type ExplorerNav = {
  lod: ExplorerLod;
  expandedLayer: number | null;
  detail?: ExplorerDetailPath | null;
  operationTrace?: OperationTrace | null;
};

export type LayoutPickNode = {
  id: string;
  world: [number, number, number];
  pickable: boolean;
};

export type ExplorerLayout = {
  revision: number;
  spacingX: number;
  expandHalf: number;
  picks: LayoutPickNode[];
  routes: { from: string; to: string; role: ModelEdge["role"]; points: [number, number, number][] }[];
  sceneBounds: { min: Vector3; max: Vector3 };
  focusCenter: Vector3;
  panelLayers: number[];
  panelOffsets: number[];
  detailAnchor: [number, number, number] | null;
  detailOwnerHidden: string | null;
};

let revisionCounter = 0;

export const LOD0_CHAIN = [
  "input",
  "embedding",
  "block/0",
  "block/1",
  "block/2",
  "block/3",
  "block/4",
  "output",
] as const;

/** World half-extents of the solid that represents a pick. */
export const SOLID_HALF = {
  lod0: [0.4, 0.54, 0.28] as [number, number, number],
  lod1: [0.24, 0.18, 0.14] as [number, number, number],
  lod2: [0.22, 0.16, 0.13] as [number, number, number],
};

/** LOD2 schematic: columns along X, rows along Y. Residual sits on row 0. */
const COL_STEP = 0.68;
const ROW_STEP = 0.66;
const STAGE_SLOT: Record<number, { col: number; row: number }> = {
  0: { col: 0, row: 0 },
  1: { col: 1.15, row: 0 },
  2: { col: 2.45, row: 2.2 },
  3: { col: 2.45, row: 1.05 },
  4: { col: 2.45, row: 3.35 },
  5: { col: 3.85, row: 2.2 },
  6: { col: 3.85, row: 1.05 },
  7: { col: 5.4, row: 1.65 },
  8: { col: 6.7, row: 1.65 },
  9: { col: 8.05, row: 2.35 },
  10: { col: 9.3, row: 1.1 },
  11: { col: 10.6, row: 0 },
  12: { col: 11.85, row: 0 },
  13: { col: 13.05, row: -1.25 },
  14: { col: 13.7, row: -2.35 },
  15: { col: 14.85, row: -1.8 },
  16: { col: 16.05, row: -1.25 },
  17: { col: 17.3, row: 0 },
};

const STAGE_COLS = Object.values(STAGE_SLOT).map((s) => s.col);
const STAGE_COL_MID = (Math.min(...STAGE_COLS) + Math.max(...STAGE_COLS)) / 2;

function structureHalfWidth(): number {
  return ((Math.max(...STAGE_COLS) - Math.min(...STAGE_COLS)) * COL_STEP) / 2 + SOLID_HALF.lod2[0] + 0.5;
}

function expandHalfWidth(spacingX: number, nav: ExplorerNav): number {
  if (!(nav.lod >= 2 && nav.expandedLayer !== null)) return 0;
  return Math.max(spacingX * 1.35, structureHalfWidth() - spacingX);
}

export function shiftedPanelX(layer: number, spacingX: number, nav: ExplorerNav): number {
  const base = (layer - 2) * spacingX;
  const half = expandHalfWidth(spacingX, nav);
  if (half === 0 || nav.expandedLayer === null) return base;
  if (layer < nav.expandedLayer) return base - half;
  if (layer > nav.expandedLayer) return base + half;
  return base;
}

function lod0World(id: string, spacingX: number): Vector3 {
  const gap = Math.max(1.55, spacingX * 0.72, SOLID_HALF.lod0[0] * 2 + 0.7);
  switch (id) {
    case "input":
      return new Vector3(panelOrigin(0).x - gap * 2, 0, 0);
    case "embedding":
      return new Vector3(panelOrigin(0).x - gap, 0, 0);
    case "output":
      return new Vector3(panelOrigin(4).x + gap, 0, 0);
    default: {
      const m = /^block\/(\d)$/.exec(id);
      if (m) return panelOrigin(Number(m[1])).clone();
      return new Vector3(0, 0, 0);
    }
  }
}

export function stageWorld(stage: number, cx: number): Vector3 {
  const slot = STAGE_SLOT[stage] ?? { col: stage * 0.7, row: 0 };
  return new Vector3(cx + (slot.col - STAGE_COL_MID) * COL_STEP, slot.row * ROW_STEP, 0);
}

export function aabbCorners(min: Vector3, max: Vector3): Vector3[] {
  const corners: Vector3[] = [];
  for (const x of [min.x, max.x]) {
    for (const y of [min.y, max.y]) {
      for (const z of [min.z, max.z]) corners.push(new Vector3(x, y, z));
    }
  }
  return corners;
}

/** Panel corners in world space, shifted when a block is expanded. Skips the replaced parent. */
export function explorerPanelCorners(nav: ExplorerNav): Vector3[] {
  const spacingX = getRenderSettings().panels.spacingX;
  const corners: Vector3[] = [];
  for (let L = 0; L < 5; L++) {
    if (nav.lod >= 2 && nav.expandedLayer === L) continue;
    const shift = shiftedPanelX(L, spacingX, nav) - (L - 2) * spacingX;
    for (const p of panelCornerPoints(L)) corners.push(new Vector3(p.x + shift, p.y, p.z));
  }
  return corners;
}

export function buildExplorerLayout(graph: ModelGraph, nav: ExplorerNav): ExplorerLayout {
  const spacingX = getRenderSettings().panels.spacingX;
  const expandHalf = expandHalfWidth(spacingX, nav);
  const picks: LayoutPickNode[] = [];
  const routes: ExplorerLayout["routes"] = [];
  const bounds = { min: new Vector3(Infinity, Infinity, Infinity), max: new Vector3(-Infinity, -Infinity, -Infinity) };

  const touch = (p: Vector3) => {
    bounds.min.min(p);
    bounds.max.max(p);
  };

  const addPick = (
    id: string,
    p: Vector3,
    pickable: boolean,
    half?: [number, number, number],
    focus = true,
  ) => {
    picks.push({ id, world: [p.x, p.y, p.z], pickable });
    if (!focus) return;
    if (half) {
      touch(new Vector3(p.x - half[0], p.y - half[1], p.z - half[2]));
      touch(new Vector3(p.x + half[0], p.y + half[1], p.z + half[2]));
    } else {
      touch(p);
    }
  };

  if (nav.lod === 0) {
    for (const id of LOD0_CHAIN) {
      const p = lod0World(id, spacingX);
      addPick(id, p, true, SOLID_HALF.lod0);
    }
    for (let i = 0; i < LOD0_CHAIN.length - 1; i++) {
      const a = lod0World(LOD0_CHAIN[i], spacingX);
      const b = lod0World(LOD0_CHAIN[i + 1], spacingX);
      // Terminate at the glass instead of crossing the data plates.
      if (!LOD0_CHAIN[i].startsWith("block/")) a.x += SOLID_HALF.lod0[0];
      if (!LOD0_CHAIN[i+1].startsWith("block/")) b.x -= SOLID_HALF.lod0[0];
      routes.push({
        from: LOD0_CHAIN[i],
        to: LOD0_CHAIN[i + 1],
        role: "tensor",
        points: [
          [a.x, a.y, a.z],
          [b.x, b.y, b.z],
        ],
      });
    }
  } else if (nav.lod === 1) {
    const nodes = nodesForLod(graph, 1, nav.expandedLayer);
    for (const n of nodes) {
      if (n.kind === "group" && n.layer !== undefined) continue;
      const p = ioNodePosition(n, spacingX, nav);
      if(n.parentId && nav.detail?.ownerId!==n.id) addPick(n.id, p, true, SOLID_HALF.lod1);
    }
    for (const e of graph.edges) {
      if (!nodes.find((x) => x.id === e.from) || !nodes.find((x) => x.id === e.to)) continue;
      const a = ioNodePosition(nodeById(graph, e.from)!, spacingX, nav);
      const b = ioNodePosition(nodeById(graph, e.to)!, spacingX, nav);
      routes.push({ from: e.from, to: e.to, role: e.role, points: [[a.x, a.y, a.z], [b.x, b.y, b.z]] });
    }
    for (const p of explorerPanelCorners(nav)) touch(p);
  } else if (nav.lod === 2 && nav.expandedLayer !== null) {
    const L = nav.expandedLayer;
    const cx = shiftedPanelX(L, spacingX, nav);
    const stages = nodesForLod(graph, 2, L).filter((n) => n.stage !== undefined);
    const hideOwner = nav.detail?.ownerId ?? null;
    for (const n of stages) {
      if (hideOwner && n.id === hideOwner && nav.detail) continue;
      addPick(n.id, stageWorld(n.stage!, cx), true, SOLID_HALF.lod2);
    }
    for (const e of graph.edges) {
      const fa = nodeById(graph, e.from);
      const tb = nodeById(graph, e.to);
      if (fa?.stage === undefined || tb?.stage === undefined || fa.layer !== L || tb.layer !== L) continue;
      const pa = stageWorld(fa.stage, cx);
      const pb = stageWorld(tb.stage, cx);
      const mid = pa.clone().lerp(pb, 0.5);
      if (e.role === "residual") mid.z -= 0.42;
      else if (e.role === "branch") mid.y += 0.22;
      routes.push({
        from: e.from,
        to: e.to,
        role: e.role,
        points: [
          [pa.x, pa.y, pa.z],
          [mid.x, mid.y, mid.z],
          [pb.x, pb.y, pb.z],
        ],
      });
    }
  }

  if (!Number.isFinite(bounds.min.x)) {
    bounds.min.set(-4, -1, -1);
    bounds.max.set(4, 1, 1);
  }

  const panelOffsets = Array.from({ length: 5 }, (_, layer) =>
    shiftedPanelX(layer, spacingX, nav) - (layer - 2) * spacingX);
  let detailAnchor: [number, number, number] | null = null;
  if (nav.detail && nav.detail.mode !== "none") {
    const cx = shiftedPanelX(nav.expandedLayer ?? 2, spacingX, nav);
    const owner = nodeById(graph,nav.detail.ownerId);
    const anchorV = owner && owner.layer === undefined ? ioNodePosition(owner,spacingX,nav)
      : stageWorld(detailStageFromOwner(nav.detail.ownerId), cx);
    detailAnchor = [anchorV.x, anchorV.y, anchorV.z];
    const { mode, rows = 64, cols = mode === "operation" ? 1 : 64 } = nav.detail;
    const box = detailFocusAabb(anchorV, mode, rows, cols);
    const left = box.min.x;
    const right = box.max.x + (mode === "matrix" ? MATRIX_GAP + 0.14 : 0);
    const half = nav.lod === 2 ? SOLID_HALF.lod2[0] : SOLID_HALF.lod1[0];
    clearDetailVolume(picks, routes, left, right, anchorV.x, half);

    // Keep each bank of panels together, consuming existing slack first.
    const minX = Math.min(left, ...picks.map(p => p.world[0] - half));
    const maxX = Math.max(right, ...picks.map(p => p.world[0] + half));
    if (nav.lod === 2 && nav.expandedLayer !== null) {
      const L = nav.expandedLayer;
      const dxLeft = Math.min(0, minX - 0.5 - shiftedPanelX(L - 1, spacingX, nav));
      const dxRight = Math.max(0, maxX + 0.5 - shiftedPanelX(L + 1, spacingX, nav));
      for (let i = 0; i < panelOffsets.length; i++) {
        panelOffsets[i] += i < L ? dxLeft : i > L ? dxRight : 0;
      }
    } else {
      const dx = nav.detail.ownerId.startsWith("output/")
        ? Math.min(0, left - 0.5 - panelOrigin(4).x)
        : Math.max(0, right + 0.5 - panelOrigin(0).x);
      panelOffsets.fill(dx);
    }
    bounds.min.copy(box.min);
    bounds.max.copy(box.max);
  }

  const focusCenter = bounds.min.clone().add(bounds.max).multiplyScalar(0.5);
  revisionCounter++;

  return {
    revision: revisionCounter,
    spacingX,
    expandHalf,
    picks,
    routes,
    sceneBounds: { min: bounds.min, max: bounds.max },
    focusCenter,
    panelOffsets,
    panelLayers: nav.lod >= 1 ? [0, 1, 2, 3, 4] : [],
    detailAnchor,
    detailOwnerHidden: nav.detail?.ownerId ?? null,
  };
}

/** Translate whole groups, including their branch bends, without collapsing columns. */
function clearDetailVolume(
  picks: LayoutPickNode[],
  routes: ExplorerLayout["routes"],
  left: number,
  right: number,
  ownerX: number,
  half: number,
): void {
  const xs = picks.map(p => p.world[0]);
  const gap = half + 0.18;
  const dxLeft = Math.min(0, left - gap - Math.max(...xs.filter(x => x <= ownerX)));
  const dxRight = Math.max(0, right + gap - Math.min(...xs.filter(x => x > ownerX)));
  for (const pick of picks) pick.world[0] += pick.world[0] <= ownerX ? dxLeft : dxRight;
  for (const route of routes) {
    const a = route.points[0][0];
    const b = route.points[route.points.length - 1][0];
    // The owner is replaced by the detail. Suppress links through its face.
    if (a === ownerX || b === ownerX || (a < ownerX) !== (b < ownerX)) {
      route.points = [];
      continue;
    }
    for (const point of route.points) point[0] += a < ownerX ? dxLeft : dxRight;
  }
}

function ioNodePosition(n: ModelNode, spacingX: number, nav: ExplorerNav): Vector3 {
  if (n.parentId === "input") {
    const base = lod0World("input", spacingX);
    const idx = ["input/text", "input/tokenizer", "input/ids"].indexOf(n.id);
    return new Vector3(base.x + 0.35 * spacingX, (idx - 1) * 0.62, 0);
  }
  if (n.parentId === "embedding") return lod0World("embedding", spacingX).add(new Vector3(0, 0.15, 0));
  if (n.parentId === "output") {
    const base = lod0World("output", spacingX);
    const order = ["output/final_rms", "output/projection", "output/logits", "output/softmax", "output/prediction"];
    const i = order.indexOf(n.id);
    return new Vector3(base.x + 0.3 * spacingX, (2-i)*0.64, 0);
  }
  if (n.layer !== undefined) return new Vector3(shiftedPanelX(n.layer, spacingX, nav), 0, 0);
  return lod0World(n.id, spacingX);
}

export function worldForNodeId(layout: ExplorerLayout, id: string): [number, number, number] | null {
  const hit = layout.picks.find((p) => p.id === id);
  return hit ? hit.world : null;
}

/** @deprecated use buildExplorerLayout */
export function nodeWorldPosition(
  node: ModelNode,
  lod: ExplorerLod,
  expandedLayer: number | null,
): [number, number, number] {
  const layout = buildExplorerLayout({ nodes: [node], edges: [] } as ModelGraph, { lod, expandedLayer });
  const hit = layout.picks.find((p) => p.id === node.id);
  if (hit) return hit.world;
  const graph = { nodes: [node], edges: [] };
  void graph;
  const sx = getRenderSettings().panels.spacingX;
  if (lod === 0 && node.parentId === null) {
    const p = lod0World(node.id, sx);
    return [p.x, p.y, p.z];
  }
  return [0, 0, 0];
}

export function visibleExplorerNodes(graph: ModelGraph, lod: ExplorerLod, expandedLayer: number | null): ModelNode[] {
  return nodesForLod(graph, lod, expandedLayer);
}

export function visibleExplorerEdges(
  graph: ModelGraph,
  lod: ExplorerLod,
  expandedLayer: number | null,
  _visibleIds: Set<string>,
) {
  if (lod === 0) {
    const pairs: { from: string; to: string; role: ModelEdge["role"] }[] = [];
    for (let i = 0; i < LOD0_CHAIN.length - 1; i++) {
      pairs.push({ from: LOD0_CHAIN[i], to: LOD0_CHAIN[i + 1], role: "tensor" });
    }
    return pairs.map((p) => ({ id: `${p.from}->${p.to}`, ...p }));
  }
  const visible = new Set(nodesForLod(graph, lod, expandedLayer).map((n) => n.id));
  return graph.edges.filter((e) => visible.has(e.from) && visible.has(e.to));
}