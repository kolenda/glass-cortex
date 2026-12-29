import {Color} from "three";
import {label, related, type Lane} from "../io/inputLayout";
import {activationSlice} from "../inspection/tensorResolver";
import {absMaxOf, buildDistributionField, DIST_HEIGHT} from "../io/distributionField";
import {outputSide,outputData,fmt} from "../io/output";
import {ioRoute} from "./ioNavigation";
import type {PreviewData} from "./IoPreview";

type Point=[number,number,number];
type Vector=ArrayLike<number>|null;
const gold="#ffda79",cyan="#66ffeb",ice="#daf3ff";
const range=(n:number)=>Array.from({length:n},(_,i)=>i);
const at=(i:number,n:number)=>.5-(i+.5)/n;
function windowOf(n:number,p:number,max:number){
  const first=Math.max(0,Math.min(n-max,p-Math.floor(max/2)));
  return range(Math.min(n,max)).map(i=>first+i);
}

// Coordinates in half-extents of the enclosing solid. Only text faces the eye.
export function spatialData(id:string,d:PreviewData){
  const boxes:{p:Point;size:Point;color:Color}[]=[],lines:number[]=[],colors:number[]=[];
  const tags:{p:Point;text:string;width:number;height:number;ink:string}[]=[];
  const route=ioRoute(id),diff=d.side==="diff",rank=d.side==="B"?d.rb:d.ra;
  const pick=d.candidate??rank?.order[0];
  const lane=(s:string)=>d.lanes.find(l=>l.src.side===s);
  const row=(s:string)=>{const src=lane(s)?.src;return src?.ids[src.p]};
  const rows=(diff?[row("A"),row("B")]:[row(d.side)]).filter((i):i is number=>i!=null);
  function tag(p:Point,text:string,width=1.6,height=.14,ink=ice){tags.push({p,text,width,height,ink})}
  function box(p:Point,size:Point,c:string|Color){boxes.push({p,size,color:new Color(c)})}
  function wire(a:Point,b:Point,c=cyan){
    const rgb=new Color(c).toArray();
    lines.push(...a,...b);colors.push(...rgb,...rgb);
  }
  function tone(v:number,m:number){
    return new Color(v<0?"#ffae39":"#18f2d5").multiplyScalar(.055+.945*Math.sqrt(Math.min(1,Math.abs(v)/(m||1))));
  }
  function input(l:Lane,base:number,k:number){
    const {src,map}=l,p=src.p,n=Math.min(src.ids.length,Math.max(src.length,p+1));
    const pieces=windowOf(n,p,diff?8:12);
    const hits=(station:number,index=p,from=4)=>related({...l,pick:{station:from,index,key:src.key}},station);
    const selected=hits(0),text=windowOf(map.groups.length,selected[0]??0,24);
    const caption=(text[0]>0?"…":"")+text.map(i=>map.groups[i].text).join("")+(map.groups.length>24&&text.at(-1)!<map.groups.length-1?"…":"");
    const prefix=src.side+" · ";
    const cell=(pos:Point,name:string,w:number,h:number,active:boolean)=>{
      box(pos,[w,h,.09],active?"#8e5814":"#114465");
      tag(pos,name,w*.97,h*.96,active?gold:ice);
    };
    if(route==="text"){
      tag([0,base+.78*k,-.48],prefix+(caption||"∅"),1.76,.2*k,cyan);
      const gs=windowOf(map.groups.length,selected[0]??0,diff?12:18);
      const cols=gs.length>12?3:2;
      gs.forEach((g,i)=>{
        const x=(i%cols-(cols-1)/2)*1.84/cols,y=base+k*(at(Math.floor(i/cols),Math.ceil(gs.length/cols))*1.5-.12);
        const codes=hits(1,g,0).map(j=>label(l,1,j,d.vocab)).join(" ");
        cell([x,y,-.54+i%cols*.54],label(l,0,g,d.vocab)+"  "+codes,1.67/cols,.19*k,selected.includes(g));
      });return;
    }
    const ids=route==="ids",overview=route==="children";
    tag([0,base+.8*k,-.45],prefix+(overview?caption:ids?"Position   ·   Piece   ·   ID":map.error?"Mapping unavailable":"UTF-8   →   Pieces"),1.8,.17*k,cyan);
    const piecePos=(i:number):Point=>[ids?0:overview?-.38:.52,base+k*(at(i,pieces.length)*1.52-.1),ids?0:overview?-.16:.56];
    const h=k*Math.min(overview?.15:.19,1.31/pieces.length);
    pieces.forEach((j,i)=>{
      const pos=piecePos(i),active=p===j,t=l.pieces[j];
      const name=(t.generated?"gen ":"")+label(l,3,j,d.vocab);
      cell(pos,name,ids?.58:overview?.7:.68,h,active);
      if(ids||overview){
        const end:Point=[.58,pos[1],.58];
        wire(pos,end,active?gold:cyan);
        cell(end,(overview?"p"+j+" · ":"")+src.ids[j],overview?.66:.43,h,active);
        if(ids){
          const start:Point=[-.59,pos[1],-.6];
          cell(start,t.generated?"k"+(j-src.length+1):"p"+j,.36,h,active);wire(start,pos);
        }
      }
    });
    if(ids||overview)return;
    const bytes=windowOf(map.bytes.length,hits(2)[0]??map.bytes.length-1,diff?12:18);
    if(l.pieces.some(t=>t.prefix)&&bytes[0]===0)bytes.unshift(-1);
    bytes.forEach((j,i)=>{
      const pos:Point=[-.58,base+k*(at(i,bytes.length)*1.54-.1),-.64];
      const targets=map.error?[]:pieces.filter(q=>{const t=l.pieces[q];return j<0?t.prefix:!t.generated&&q>0&&j>=t.start&&j<t.end});
      cell(pos,j<0?"+20":label(l,2,j,d.vocab),.33,k*Math.min(.16,1.42/bytes.length),targets.includes(p));
      targets.forEach(q=>wire(pos,piecePos(pieces.indexOf(q)),q===p?gold:cyan));
    });
  }
  function grid(v:Vector,x:number,y:number,z:number,w:number,h:number,name:string,m=absMaxOf(v)){
    tag([x,y+h/2+.1,z],name,w+.08,.14,cyan);
    const points:Point[]=[];
    if(!v){tag([x,y,z],"N/A",w);return points}
    for(let i=0;i<v.length;i++){
      const c=v.length===64?8:32,r=v.length/c;
      const pos:Point=[x-at(i%c,c)*w,y+at(Math.floor(i/c),r)*h,z];
      points.push(pos);
      box(pos,[w/c*.8,h/r*.8,.055],d.j===i&&c===8?gold:tone(v[i],m));
    }
    return points;
  }
  const combine=(a:Vector,b:Vector)=>diff?d.delta&&a&&b?Float64Array.from(a,(v,i)=>b[i]-v):null:d.side==="B"?b:a;
  const weight=(i?:number)=>i==null?null:d.matrix?.subarray(i*64,i*64+64)??null;
  const connect=(a:Point[],b:Point[])=>a.forEach((u,i)=>{if(b[i])wire(u,b[i],i===d.j?gold:cyan)});
  const unavailable=()=>tag([0,0,0],"Run / N/A");
  if(["ids","pieces","text","children"].includes(route??"")){
    (diff?["A","B"]:[d.side]).forEach((s,i)=>{
      const l=lane(s),base=diff?.49-i*.98:0;
      if(l)input(l,base,diff?.5:1);else tag([0,base,0],s+" · Run / N/A");
    });
  }else if(route==="table"){
    rows.forEach((r,i)=>{
      const y=rows.length===2?.37-i*.87:-.05;
      const cells=grid(weight(r),.57,y,.57,.67,rows.length===2?.59:.88,"W["+r+"]",1.32723);
      cells.forEach((c,j)=>wire([-.87+j/64*.87,.8-(r+.5)/512*1.6,-.54],c,j===d.j?gold:cyan));
    });
    tag([-.44,.91,-.54],"512 × 64",.9);
    if(!d.matrix)unavailable();
  }else if(route==="lookup"){
    const e=combine(weight(row("A")),weight(row("B")));
    const x=combine(d.a&&activationSlice(d.a,0,0),d.b&&activationSlice(d.b,0,0));
    const a=grid(e,-.43,.25,-.52,.83,.76,"E["+rows.join("/") +"]",1.32723);
    const b=grid(x,.43,-.33,.52,.83,.76,"L0",1.32723);
    connect(a,b);
  }else if(route==="logit"||route==="softmax"||route==="prediction"){
    const f=buildDistributionField(route,d.side,d.ra,d.rb,d.delta,5,"linear");
    const value=(i:number)=>fmt(f.values[i],3)+(f.unit==="percent"?"%":f.unit==="pp"?" pp":"");
    if(f.unavailable)unavailable();
    else if(route==="prediction"){
      tag([0,.84,-.35],diff?"A ∪ B · Top 5 · ΔP":"Top 5 · P",1.6,.16,cyan);
      f.topIds.forEach((j,i)=>{
        const y=at(i,f.topIds.length)*1.52-.1,z=.6*at(i,f.topIds.length);
        const w=f.heights[j]/DIST_HEIGHT*(diff?.8:1.55);
        if(w)box([(diff?0:-.78)+w/2,y-.065,z],[Math.abs(w),.052,.32],tone(w,1));
        tag([0,y+.045,z],j+"   "+(d.vocab?.[j].display??"")+"   "+value(j),1.6,diff?.094:.155,j===pick?gold:ice);
      });
    }else{
      tag([0,.86,0],(route==="logit"?"z":"P")+" · 512   |   "+pick+" · "+value(pick!),1.76,.15,gold);
      f.heights.forEach((v,i)=>{
        const x=-at(i%32,32)*1.84,y=at(Math.floor(i/32),16)*1.56-.075;
        const h=v/DIST_HEIGHT*(f.signed?.86:1.55),zero=f.signed?0:-.76;
        box([x,y,zero],[.027,.034,.012],"#45647b");
        if(h){
          const tip:Point=[x,y,zero+h];
          wire([x,y,zero],tip,i===pick?gold:v>0?cyan:"#ffae39");
          box(tip,i===pick?[.048,.072,.062]:[.022,.032,.025],i===pick?gold:tone(v,DIST_HEIGHT));
        }
      });
    }
  }else{
    const side=(s:"A"|"B")=>outputSide(s==="A"?d.a:d.b,s==="A"?d.ra:d.rb,d.matrix,d.scales,pick??0,d.j??0);
    const o=outputData(side("A"),side("B"),d.side,d.delta);
    if(route==="rms"){
      const h=grid(o.h,-.63,-.23,-.52,.55,.72,"h");
      const g=grid(d.scales,0,.39,0,.52,.53,"g");
      const x=grid(o.x,.63,-.23,.52,.55,.72,"x");
      const r:Point=[0,-.32,0];
      if(o.r!=null){
        box(r,[.115,.15,.18],gold);
        h.forEach(a=>wire(a,r));x.forEach(b=>wire(r,b,gold));connect(g,x);
        tag([0,-.78,0],(diff?"Δ":"")+"1/RMS · "+fmt(o.r),1.62,.135,gold);
      }
    }else if(route==="matrix"){
      const x=grid(o.x,-.62,.38,-.6,.56,.63,"x");
      const w=grid(weight(pick),-.62,-.52,-.6,.56,.63,"W["+ (pick??"—")+"]");
      const products=grid(o.terms,.13,0,.03,.54,.66,"x · Wᵢ");
      connect(x,products);connect(w,products);
      if(o.z!=null){
        const z:Point=[.75,0,.7];box(z,[.13,.16,.17],gold);
        products.forEach(a=>wire(a,z,gold));tag([.61,-.55,.65],"z = "+fmt(o.z,4),.83,.14,gold);
      }
    }else{
      const logits=combine(d.ra?.dist.logits??null,d.rb?.dist.logits??null);
      const probs=combine(d.ra?.dist.probs??null,d.rb?.dist.probs??null);
      const stages=[grid(o.h,-.55,.51,-.67,.61,.43,"L4"),grid(o.x,.44,.51,-.39,.61,.43,"RMS"),
        grid(weight(pick),0,-.09,0,.53,.39,"Wᵢ"),grid(logits,-.49,-.67,.27,.87,.39,"logits"),grid(probs,.49,-.67,.6,.87,.39,"P")];
      connect(stages[0],stages[1]);
      if(pick!=null&&logits&&probs){
        connect(stages[1],stages[2]);stages[2].forEach(a=>wire(a,stages[3][pick],gold));
        wire(stages[3][pick],stages[4][pick],gold);
      }
    }
  }
  return {boxes,lines,colors,tags,rows};
}
