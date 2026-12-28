import type { SourceRef } from "../inspection/sourceRef.ts";
import { INSPECTION_MODEL_KEY } from "../inspection/sourceRef.ts";
import { INSPECTION_SCHEMA_VERSION } from "../inspection/stages.ts";
import type { TimelineSnapshot } from "../generation/timelineTypes.ts";

export type Side="A"|"B";
export type Submission={runId:number;requestId:number;A:string;B:string};
export type Accepted=Submission & {sessions:Record<Side,number>;ids:Record<Side,readonly number[]>};
export type InputSource={key:string;side:Side;text:string;ids:readonly number[];length:number;p:number;end?:string};

export function inputSource(side:Side, ref:SourceRef|null|undefined, accepted:Accepted|null,
  timeline:TimelineSnapshot, epoch:number, prefix?:readonly number[]|null):InputSource|null {
  if(!ref||ref.side!==side||ref.model!==INSPECTION_MODEL_KEY||ref.schemaVersion!==INSPECTION_SCHEMA_VERSION)return null;
  const {kind,runId,p}=ref;
  const key=[epoch,kind,runId,side,ref.model,ref.schemaVersion,"tok512-v1"].join(":");
  if(kind==="compare"){
    if(!accepted||accepted.runId!==runId||accepted.sessions[side]!==ref.sessionId)return null;
    const ids=accepted.ids[side];
    if(ids[p]==null || (prefix && prefix[p]!==ids[p]))return null;
    return {key:key+":"+ref.sessionId,side,p,text:accepted[side],ids,length:ids.length};
  }
  const view=timeline.sides[side], config=timeline.activeConfig;
  if(!config||timeline.runId!==runId||!view||view.branchId!==ref.branchId||
    view.chips[p]?.address.nodeId!==ref.nodeId||view.promptLength>view.chips.length||
    view.chips.some(({position,address:a,tokenId},i)=>position!==i||a.side!==side||a.runId!==runId||
      a.branchId!==ref.branchId||(prefix && i<=p && prefix[i]!==tokenId)))return null;
  return {key:key+":"+ref.branchId,side,p,text:side==="A"?config.promptA:config.promptB,
    ids:view.chips.map(c=>c.tokenId),length:view.promptLength,end:view.termination?.limitCause??view.termination?.reason};
}
