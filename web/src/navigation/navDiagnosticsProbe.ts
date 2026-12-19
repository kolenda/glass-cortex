import { Box3, Vector3, type PerspectiveCamera } from "three";
import type { ExplorerDetailPath } from "../scene/explorerNavTypes";
import type { ExplorerLod } from "../scene/explorerLayout";
import { enterThreshold } from "../scene/semanticZoom";
import { navDiagnosticsStore } from "./navDiagnosticsStore";

function projectBoxCorners(
  box: Box3,
  project: (v: Vector3) => { sx: number; sy: number },
): [number, number][] {
  const c = new Vector3();
  const out: [number, number][] = [];
  for (let i = 0; i < 8; i++) {
    c.set(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z);
    const p = project(c);
    out.push([p.sx, p.sy]);
  }
  return out.length >= 4 ? out.slice(0, 4) : out;
}



export function publishNavProbe(args: {
  parts: ReadonlyMap<string,{obj:import("three").Object3D}>;
  camera: PerspectiveCamera;
  canvas: HTMLCanvasElement;
  lod: ExplorerLod;
  expandedLayer: number | null;
  detail: ExplorerDetailPath | null;
  selectedId: string | null;
  focusedId: string | null;
  acc: { sign: number; approach: number; qFit: number };
  hoverId: string;
  lastRaycast: NavDiagnosticsStoreRaycast | null;
  pivot: Vector3 | null;
  transition: { from: number; to: number; dir: number; t0: number } | null;
  matrixCellPx: number | null;
  contextQ: number;
  projectedQ: number | null;
  candidateId: string | null;
}): void {
  if (!navDiagnosticsStore.needsProbe() && !navDiagnosticsStore.anyActive()) return;

  const level =
    args.detail?.mode === "operation" ? 4 : args.detail?.mode === "matrix" ? 3 : args.lod;
  const context = contextLabel(args.lod, args.expandedLayer, args.detail);
  const ent = enterThreshold(level < 4 ? level : 2);
  const qFit = args.acc.qFit;
  const exitThr = qFit > 0 ? 0.68 * qFit : null;

  const project = (v: Vector3) => {
    const rect = args.canvas.getBoundingClientRect();
    const p = v.clone().project(args.camera);
    return {
      sx: rect.left + (p.x * 0.5 + 0.5) * rect.width,
      sy: rect.top + (1 - (p.y * 0.5 + 0.5)) * rect.height,
    };
  };

  const debugBounds: { id: string; cornersCanvas: [number, number][] }[] = [];
  let candidateBounds: typeof debugBounds[number] | null = null;
  for(const [id,part] of args.parts){
    if(id==="sensitivity")continue;
    const mesh=part.obj.getObjectByProperty("name","nav-pick-surface")??part.obj.children[0];
    if(!mesh||!mesh.visible)continue;
    const nav=mesh.userData.gcNav;
    if(!nav)continue;
    const bounds={id:nav.id??id,cornersCanvas:projectBoxCorners(new Box3().setFromObject(mesh),project)};
    debugBounds.push(bounds);
    if(bounds.id===args.candidateId)candidateBounds=bounds;
  }

  const tgt = args.pivot ?? args.camera.position;
  const dir = args.camera.getWorldDirection(new Vector3());
  const ctlTarget = args.pivot;

  navDiagnosticsStore.setSnapshot({
    lod: args.lod,
    semanticLevel: level,
    context,
    hoveredId: args.hoverId || null,
    selectedId: args.selectedId,
    focusedId: args.focusedId,
    parentId: null,
    canExpand: null,
    candidateTargetId: args.candidateId,
    projectedQ: args.projectedQ,
    contextQ: args.contextQ,
    qFit,
    enterThreshold: ent,
    exitThreshold: exitThr,
    wheelSign: args.acc.sign,
    wheelApproach: args.acc.approach,
    transition: args.transition
      ? {
          from: args.transition.from,
          to: args.transition.to,
          dir: args.transition.dir,
          progress: Math.min(1, (performance.now() - args.transition.t0) / 380),
        }
      : null,
    matrixCellPx: args.matrixCellPx,
    camera: {
      position: [args.camera.position.x, args.camera.position.y, args.camera.position.z],
      target: ctlTarget ? [ctlTarget.x, ctlTarget.y, ctlTarget.z] : [tgt.x, tgt.y, tgt.z],
      direction: [dir.x, dir.y, dir.z],
      distance: args.camera.position.distanceTo(ctlTarget ?? tgt),
    },
    pivot: ctlTarget ? [ctlTarget.x, ctlTarget.y, ctlTarget.z] : null,
    lastRaycast: args.lastRaycast,
    debugBounds,
    candidateBounds,
  });
  navDiagnosticsStore.noteHover(args.hoverId || null);
}

export type NavDiagnosticsStoreRaycast = {
  id: string;
  kind: string;
  point: [number, number, number];
  canvas: [number, number];
};

function contextLabel(
  lod: ExplorerLod,
  expandedLayer: number | null,
  detail: ExplorerDetailPath | null,
): string {
  if (detail?.mode === "operation") return `operation L${detail.tensor?.layer ?? "?"} stage ${detail.tensor?.stage ?? "?"}`;
  if (detail?.mode === "matrix") return `matrix L${detail.tensor?.layer ?? "?"} stage ${detail.tensor?.stage ?? "?"}`;
  if (lod === 2 && expandedLayer != null) return `block L${expandedLayer}`;
  if (lod === 1) return "layers";
  return "model";
}