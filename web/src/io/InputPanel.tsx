import { useMemo,useState,useEffect } from "react";
import type { DataSide } from "../scene/sceneTypes";
import { hex,mapPrompt,visible,type Span } from "./inputMapping";
import { count,label,layout,makeLane,pageSize,related,rows,stations,x,z,type Cell,type Lane,type Pick,type Point } from "./inputLayout";
import type { InputSource,Side } from "./inputSource";
import type { VocabularyEntry } from "./vocabulary";
import { alignment,pairedPosition } from "./inputCompare";
import "./input.css";

type View={detail:boolean;A:Pick|null;B:Pick|null;offset:Record<Side,number>;active:Side};
const initial:View={detail:false,A:null,B:null,offset:{A:0,B:0},active:"A"};
const range=(t:Span)=>"["+t.start+", "+t.end+")";
function useLane(src:InputSource|null,vocab:VocabularyEntry[]|null,view:View){
  const text=src?.text,ids=src?.ids.slice(0,src.length).join(",");
  const map=useMemo(()=>src?mapPrompt(src.text,src.ids.slice(0,src.length),vocab):null,[src?.key,text,ids,vocab]);
  return src&&map?makeLane(src,map,view[src.side],view.offset[src.side]):null;
}
type Jump=(target:"vocabulary"|"embedding",src:InputSource,index:number,other?:{src:InputSource;index:number})=>void;
export function useInputPanel(a:InputSource|null,b:InputSource|null,side:DataSide,vocab:VocabularyEntry[]|null,
  draftA:string,draftB:string,jump:Jump,remember:()=>void){
  const [view,setView]=useState(initial);
  const [command,setCommand]=useState<{serial:number;focus:Point|null}>({serial:0,focus:null});
  const A=useLane(a,vocab,view),B=useLane(b,vocab,view);
  const lanes=(side==="diff"?[A,B]:[side==="A"?A:B]).filter((l):l is Lane=>!!l);
  const dual=lanes.length===2,limit=pageSize(dual);
  const active=lanes.find(l=>l.src.side===view.active)??lanes[0];
  const geometry=useMemo(()=>layout(lanes,view.detail,vocab),[view,side,vocab,a?.key,b?.key,a?.p,b?.p,
    a?.ids.join(),b?.ids.join(),a?.text,b?.text]);
  const fit=(focus:Point|null=null)=>setCommand(c=>({serial:c.serial+1,focus}));
  function open(station:number,sourceA:InputSource|null,sourceB:InputSource|null,local=false){
    const seed=(s:InputSource|null)=>{
      if(!s)return null;
      if(station>=3)return {key:s.key,index:s.p,station};
      const l=s.side==="A"?A:B;
      if(!local||!l||l.src.key!==s.key)return null;
      const index=related({...l,pick:{key:s.key,index:s.p,station:4}},0)[0];
      return index==null?null:{key:s.key,index,station};
    };
    const next:View={...initial,A:seed(sourceA),B:seed(sourceB),active:side==="B"?"B":"A",offset:{A:0,B:0}};
    const prepared=lanes.map(l=>({...l,pick:next[l.src.side],offset:0}));
    if(local){
      for(const lane of prepared){
        if(!lane.pick)continue;
        const [start,end]=rows(lane,station,lane.pick.index);
        lane.offset=next.offset[lane.src.side]=Math.max(0,Math.min(lane.size-limit,Math.floor((start+end-limit)/2)));
        if(lane.size>limit+3)next.detail=true;
      }
    }
    setView(next);
    // Show the entire path on entry. Explicit Focus still frames the picked cell.
    fit();
  }
  function select(l:Lane,station:number,index:number,expand=false,toggle=true){
    if(index<0){station=3;index=1}
    if(index>=count(l,station))return;
    const {side,key}=l.src;
    const [start,end]=rows(l,station,index);
    const offset=Math.max(0,Math.min(l.size-limit,Math.floor((start+Math.min(end,start+limit)-limit)/2)));
    const same=l.pick?.station===station&&l.pick.index===index;
    if(expand&&!view.detail)remember();
    setView(v=>({...v,active:side,detail:expand||v.detail,
      [side]:same&&toggle&&!expand?null:{key,station,index},
      offset:{...v.offset,[side]:expand||!v.detail||start<v.offset[side]||end>v.offset[side]+limit?offset:v.offset[side]}}));
  }
  function go(l:Lane,p:number,target:"embedding"|"vocabulary"){
    const other=lanes.find(o=>o!==l),paired=other&&related(other,4);
    jump(target,l.src,p,other&&paired?.length===1?{src:other.src,index:paired[0]}:undefined);
  }
  function choose(c:Cell,expand:boolean){
    const l=lanes.find(l=>l.src.key===c.key);
    if(!l)return;
    if(view.detail&&expand&&c.station>=3)go(l,c.index,c.station===3?"vocabulary":"embedding");
    else select(l,c.station,c.index,expand||c.index!==c.last);
  }
  function detail(value:boolean){
    if(view.detail===value)return;
    if(value&&active?.pick)select(active,active.pick.station,active.pick.index,true);
    else {remember();setView({...view,detail:value})}
    fit();
  }
  function page(l:Lane,offset:number){
    if(!view.detail)remember();
    const s=l.src.side;
    setView(v=>({...v,active:s,detail:true,offset:{...v.offset,[s]:Math.min(Math.max(0,l.size-limit),Math.max(0,offset))}}));
  }
  const focusCell=geometry.columns.flat().find(c=>c.selected&&c.side===active?.src.side);
  function focus(){
    if(focusCell)fit([x(focusCell.station),focusCell.y,z(focusCell.station)]);
    else if(active?.pick)select(active,active.pick.station,active.pick.index,true);
  }
  const scene={...geometry,command,dual,choose,selected:lanes.some(l=>l.pick)};
  return {scene,view,setView,open,lanes,active,limit,detail,focus,fit,page,select,go,vocab,side,draftA,draftB};
}
type Panel=ReturnType<typeof useInputPanel>;
export function InputChrome({panel:t,lag}:{panel:Panel;lag?:string|null}){
  useEffect(()=>{
    function key(e:KeyboardEvent){
      const l=t.active;
      if(!l||e.altKey||e.ctrlKey||e.metaKey||(e.target as HTMLElement)?.closest?.("input,textarea,select,[contenteditable=true]"))return;
      const s=l.pick?.station??4,i=l.pick?.index??l.src.p;
      if(e.key==="Home"||e.key==="End"){
        e.preventDefault();e.stopImmediatePropagation();t.page(l,e.key==="Home"?0:l.size);return;
      }
      if(e.key==="Enter"&&!(e.target as HTMLElement)?.closest?.("button")){
        if(t.view.detail&&s>=3)t.go(l,i,s===3?"vocabulary":"embedding");else t.select(l,s,i,true);
      }
      if(!e.key.startsWith("Arrow"))return;
      e.preventDefault();
      if(e.key==="ArrowUp"||e.key==="ArrowDown")t.select(l,s,Math.max(0,i+(e.key==="ArrowUp"?-1:1)),false,false);
      else {
        const next=Math.min(5,Math.max(0,s+(e.key==="ArrowLeft"?-1:1)));
        const j=related(l,next)[0];if(j!=null)t.select(l,next,j,false,false);
      }
    }
    window.addEventListener("keydown",key,true);return ()=>window.removeEventListener("keydown",key,true);
  },[t]);
  return <div className="gc-vocab-chrome input-chrome" data-testid="input-chrome">
    <strong>Text 3D</strong>
    <button aria-pressed={!t.view.detail} onClick={()=>t.detail(false)}>Overview</button>
    <button aria-pressed={t.view.detail} onClick={()=>t.detail(true)}>Detail</button>
    <button onClick={()=>t.fit()}>Fit</button><button disabled={!t.active?.pick} onClick={t.focus}>Focus</button>
    <button onClick={()=>t.fit()}>Reset</button>
    <div>{t.lanes.map(l=><span key={l.src.side} className={"lane-"+l.src.side}>{l.src.side} · {l.map.groups.length} {l.map.segmented?"graphemes":"points"} · {l.map.bytes.length} B · {l.pieces.length} IDs　</span>)}
    {!t.lanes.length&&"No confirmed input on this side"}{lag}</div>
  </div>;
}
function LaneInspector({l,t}:{l:Lane;t:Panel}){
  const {src,map:m,pick}=l,s=src.side;
  const ps=related(l,4),p=ps.length===1?ps[0]:null;
  const piece=p==null?null:l.pieces[p],entry=piece&&t.vocab?.[piece.id];
  const bs=related(l,2),cs=related(l,1),gs=related(l,0);
  const first=m.scalars[cs[0]],last=m.scalars[cs[cs.length-1]];
  const start=Math.min(l.offset,Math.max(0,l.size-t.limit));
  const other=t.lanes.find(o=>o!==l);
  const same=other&&p!==null&&p<src.length?pairedPosition(m,other.map,p):null;
  const anchor=ps[0]??(t.view.detail?l.pieces.findIndex((_,i)=>rows(l,4,i)[1]>start):src.p);
  const base=Math.max(0,Math.min(l.pieces.length-32,anchor-12));
  return <section data-testid={"input-"+s}>
    <h3 className={"lane-"+s}>{s} · Run {src.key.split(":")[2]} · model p{src.p} {src.end&&" · "+src.end}</h3>
    <div className="input-text" dir="auto">{m.text||"∅"}</div>
    {src.text!==(s==="A"?t.draftA:t.draftB)&&<small>Draft changed · showing submitted text</small>}
    {m.error&&<p role="alert">{m.error}</p>}
    <div className="input-tools">
      <button onClick={()=>t.page(l,start-t.limit)} disabled={!start}>‹</button>
      <span>{t.view.detail?start+"–"+(Math.min(l.size,start+t.limit)-1):"All"} / {l.size} rows</span>
      <button disabled={start+t.limit>=l.size} onClick={()=>t.page(l,start+t.limit)}>›</button>
      {(["p","b"] as const).map((name,i)=><label key={name}>{name} <input aria-label={s+" "+name} type="number" min={0} max={count(l,i?2:4)-1} placeholder="↵"
        onKeyDown={e=>{if(e.key==="Enter"&&Number.isInteger(e.currentTarget.valueAsNumber)&&e.currentTarget.valueAsNumber>=0)t.select(l,i?2:4,e.currentTarget.valueAsNumber,true,false)}}/></label>)}
    </div>
    {pick&&<strong>{stations[pick.station]} · {label(l,pick.station,pick.index,t.vocab)}</strong>}
    {first&&<dl>
      <dt>Grapheme</dt><dd>{m.segmented?gs.join(", "):"Unavailable"}</dd>
      <dt>UTF-16</dt><dd>[{first.u}, {last.u+last.text.length}) · {Array.from(m.text.slice(first.u,last.u+last.text.length).split(""),v=>hex(v.charCodeAt(0),4)).join(" ")}</dd>
      <dt>Unicode</dt><dd>{cs.map(c=><button key={c} onClick={()=>t.select(l,1,c)}>c{c} {label(l,1,c,t.vocab)}</button>)}</dd>
      <dt>UTF-8</dt><dd>[{bs[0]}, {bs.at(-1)!+1}) {bs.map(b=><button key={b} onClick={()=>t.select(l,2,b)}>{hex(m.bytes[b])} · {m.bytes[b]}</button>)}</dd>
    </dl>}
    {l.pieces.length>32&&<small>Showing p{base}–{base+31} · jump to any p above</small>}
    <div className="input-ids">{l.pieces.slice(base,base+32).map((v,j)=>{const i=base+j;return <button key={i} data-p={i} aria-pressed={ps.includes(i)} className={i>src.p?"future":""}
      onClick={()=>t.select(l,4,i)}>{i===0?"BOS ":v.generated?"k"+(i-src.length+1)+" ":"p"+i+" "}{v.id}</button>})}</div>
    {piece&&p!==null&&<>
      <strong>{piece.generated?"Committed history":p===0?"Synthetic BOS":"Prompt"} · p{p} → E[{piece.id},:]</strong>
      {p>src.p&&<p>Outside the displayed prefix</p>}
      <dl><dt>Vocabulary</dt><dd>{entry?.display??"—"} · {entry?.tokenClass??"—"}</dd>
      <dt>Raw hex</dt><dd>{entry?Array.from(entry.bytes,v=>hex(v)).join(" "):"—"}</dd>
      <dt>Previous ID</dt><dd>{l.pieces[p-1]?.id??"—"}</dd>
      <dt>Input bytes</dt><dd>{piece.prefix&&"Synthetic +20 "}{piece.end>piece.start?range(piece):"—"}</dd>
      {!m.error&&p>0&&!piece.generated&&<><dt>With prefix</dt><dd>[{piece.prefix?0:piece.start+1}, {piece.end+1})</dd></>}
      {other&&<><dt>Alignment</dt><dd>{piece.generated?"k"+(p-src.length+1):same===null?"Changed / unpaired":"Same · "+other.src.side+" p"+same}</dd></>}
      </dl>
      <button onClick={()=>t.go(l,p,"vocabulary")}>Vocabulary ↗</button>
      <button onClick={()=>t.go(l,p,"embedding")}>Embedding ↗</button>
    </>}
  </section>;
}
export function InputInspector({panel:t}:{panel:Panel}){
  const [a,b]=t.lanes;
  const diff=b&&alignment(a.map,b.map);
  const selected=t.lanes.map(l=>related(l,4));
  return <div className="input-inspector" data-testid="input-inspector">
    <h3>Input representations</h3>
    <p>Submitted text · Derived Unicode / UTF-8<br/>Session IDs · {t.lanes.length&&t.lanes.every(l=>!l.map.error)?"Verified reconstruction":"Mapping unavailable"}</p>
    {diff&&<p>Shared ends · {diff.left} + {diff.right} groups<br/>{([a,b]).map(l=>{
      const r=diff[l.src.side];return <span key={l.src.side}>{l.src.side} · {range(r)} {visible(new TextDecoder().decode(l.map.bytes.slice(r.start,r.end)))||"—"}<br/></span>
    })}{selected.every(ps=>ps.length===1)&&(a.pieces[selected[0][0]].id===b.pieces[selected[1][0]].id?"Selected IDs equal":"Selected IDs differ")}</p>}
    {t.side==="diff"&&!b&&<p>Comparison unavailable · missing side</p>}
    {t.lanes.map(l=><LaneInspector l={l} t={t} key={l.src.key}/>)}
    <p>⎵ space · ↵ LF · ⇥ tab · +20 synthetic prefix. Pink marks generated IDs. Select a row, then use arrows or Enter. Jump by p or byte with Enter.</p>
  </div>;
}
