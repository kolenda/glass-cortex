import { ioRoute } from "./ioNavigation.ts";
import {
  GC_WEIGHT_TOKEN_EMBED,
  GC_WEIGHT_W1,
  GC_WEIGHT_W2,
  GC_WEIGHT_W3,
  GC_WEIGHT_WK,
  GC_WEIGHT_WO,
  GC_WEIGHT_WQ,
  GC_WEIGHT_WV,
} from "../inspection/types.ts";

export const STAGE_WEIGHT_TILE: Record<number, { weightId: number; rows: number; cols: number }> = {
  2: { weightId: GC_WEIGHT_WQ, rows: 64, cols: 64 },
  3: { weightId: GC_WEIGHT_WK, rows: 32, cols: 64 },
  4: { weightId: GC_WEIGHT_WV, rows: 32, cols: 64 },
  10: { weightId: GC_WEIGHT_WO, rows: 64, cols: 64 },
  13: { weightId: GC_WEIGHT_W1, rows: 172, cols: 64 },
  14: { weightId: GC_WEIGHT_W3, rows: 172, cols: 64 },
  16: { weightId: GC_WEIGHT_W2, rows: 64, cols: 172 },
};


import type { ExplorerDetailPath } from "./explorerNavTypes";
import { GC_STAGE_BLOCK_OUTPUT } from "../inspection/stages.ts";
import type { ModelNode } from "../inspection/modelGraph.ts";

/** Resolve owner/stage for LOD3 matrix open (block groups → stage 17). */
export function matrixOpenTarget(n: ModelNode): { ownerId: string; layer: number; stage: number } | null {
  let stage = n.stage ?? globalStages[n.id];
  let ownerId = n.id;
  let layer = n.layer ?? -1;
  const blockGroup = /^block\/(\d+)$/.exec(n.id);
  if (stage == null && blockGroup) {
    stage = GC_STAGE_BLOCK_OUTPUT;
    ownerId = `${n.id}/${stage}`;
    layer = Number(blockGroup[1]);
  }
  const stageNode = /^block\/(\d+)\/(\d+)$/.exec(ownerId);
  if (stage == null && stageNode) {
    layer = Number(stageNode[1]);
    stage = Number(stageNode[2]);
  }
  if (stage == null) return null;
  return { ownerId, layer, stage };
}


export type NavigationMode = "Manual" | "Hybrid" | "Semantic";
const modes: NavigationMode[] = ["Manual","Hybrid","Semantic"];
const saved = typeof localStorage !== "undefined" ? localStorage.getItem("gc.navigation.mode") : null;
export const navigation = {
  mode: modes.find(m => m === saved) ?? "Hybrid",
  duration: 380, exitRatio: 0.68, cellPx: 18, speed: 1,
};
export const globalStages: Record<string,number> = {
  "embedding/table": 0, "output/final_rms": 18, "output/projection": 19,
  "output/logits": 19, "output/softmax": 19, "output/prediction": 19,
};
export function weightFor(owner: string, stage: number) {
  if (owner === "embedding/table" || owner === "output/projection")
    return { weightId:GC_WEIGHT_TOKEN_EMBED, rows:512, cols:64 };
  return STAGE_WEIGHT_TILE[stage];
}
export function tensorPath(ownerId:string, layer:number, stage:number, position:number): ExplorerDetailPath {
  const weight = weightFor(ownerId,stage);
  const attention = stage === 7 || stage === 8;
  const rows = weight?.rows ?? (stage===19 ? 32 : stage===15 ? 11 : stage===6 ? 4 : 8);
  const cols = weight?.cols ?? (attention ? position+1 : stage===19 || stage===15 ? 16 : 8);
  return {mode:"matrix", ownerId, tensor:{layer,stage}, matrixSource: weight?"weight":"activation",
    rows,cols,attHead:-1};
}
export function operationAddress(detail:ExplorerDetailPath,row:number,col:number) {
  const {stage} = detail.tensor!;
  const flat = row * detail.cols! + col;
  if(row<0 || col<0 || col>=detail.cols! || row>=detail.rows! || (stage===15 && flat>=172)) return null;
  if(detail.ownerId==="embedding/table") return {index:col, term:undefined};
  const index = detail.matrixSource === "weight" ? row : flat;
  return {index,term:detail.matrixSource==="weight"?col:undefined};
}
export function parentId(level:number, layer:number|null, owner?:string) {
  if(level===4) return owner ?? null;
  if(level===3) return layer==null ? owner?.split("/")[0] ?? "model" : "block/"+layer;
  return level===2?"layers":level===1?"model":null;
}
export function canEnter(level:number, id:string, stage:number|undefined, loaded:boolean) {
  if(level===1 && ioRoute(id)) return true;
  if(level===0) return !!id;
  if(level===1 && /^(panel|block)\//.test(id)) return true;
  if(level===3) return loaded && id.startsWith("matrix/");
  return level<3 && stage!=null && (loaded || !!weightFor(id,stage));
}

// The trace API consumes query-head indices. Matrix rows for K/V are physical KV rows.
export function traceAddress(owner:string,layer:number,stage:number,i:number){
  return {layer:owner==="embedding/table"?0:stage===0&&layer>0?layer-1:layer,
    stage:stage===0&&layer>0?17:stage,outputIndex:[3,4,6].includes(stage)?16*Math.floor(i/8)+i%8:i};
}
