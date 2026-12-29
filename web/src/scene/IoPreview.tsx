import {SpatialPreview} from "./SpatialPreview";
import {useEffect,useMemo,useRef,useState} from "react";
import {useFrame} from "@react-three/fiber";
import {CanvasTexture,SRGBColorSpace,Vector3,type Mesh} from "three";
import {label,related,type Lane} from "../io/inputLayout";
import type {VocabularyEntry} from "../io/vocabulary";
import type {Ranking} from "../io/ranking";
import type {PositionSnapshot} from "../inspection/types";
import {activationSlice} from "../inspection/tensorResolver";
import {buildDistributionField} from "../io/distributionField";
import {ioRoute} from "./ioNavigation";

export type PreviewData={
  lanes:Lane[]; vocab:VocabularyEntry[]|null; matrix:Float32Array|null;
  a:PositionSnapshot|null;b:PositionSnapshot|null;side:"A"|"B"|"diff";
  ra:Ranking|null;rb:Ranking|null; delta:boolean;candidate:number|null;generated:number|null;
  j:number|null;scales:Float32Array|null;
};
type Values=ArrayLike<number>|null;
function color(v:number,max:number){
  const t=Math.log1p(40*Math.min(1,Math.abs(v)/max))/Math.log(41);
  return v===0?"#364354":v>0?"rgba(45,235,210,"+(.15+.85*t)+")":"rgba(255,176,68,"+(.15+.85*t)+")";
}
function paint(ctx:CanvasRenderingContext2D,id:string,d:PreviewData,px:number){
  const r=ioRoute(id),diff=d.side==="diff",rank=d.side==="B"?d.rb:d.ra;
  const near=px>=168, far=px<56;
  const pick=d.candidate??rank?.order[0];
  const combine=(a:Values,b:Values)=>diff?d.delta&&a&&b?Float64Array.from(a,(v,i)=>b[i]-v):null:d.side==="B"?b:a;
  const slice=(l:number,s:number)=>combine(d.a&&activationSlice(d.a,l,s),d.b&&activationSlice(d.b,l,s));
  const size=Math.max(4,Math.min(52,Math.round(512*14/px)));
  ctx.fillStyle="#091a2b";ctx.fillRect(0,0,512,512);
  ctx.font="600 "+size+"px system-ui";ctx.textBaseline="middle";
  function text(str:string,y:number,ink="#d7f0ff",x=24){
    ctx.fillStyle=ink;
    const chars=Array.from(str);
    while(chars.length>1&&ctx.measureText(chars.join("")).width>460-x)chars.pop();
    ctx.fillText(chars.join("")+(chars.length<Array.from(str).length?"…":""),x,y);
  }
  function grid(v:Values,cols:number,x:number,y:number,w:number,h:number,m:number){
    if(!v)return;
    const cw=w/cols,ch=h*cols/v.length;
    for(let i=0;i<v.length;i++){
      ctx.fillStyle=color(v[i],m);
      ctx.fillRect(x+i%cols*cw,y+Math.floor(i/cols)*ch,cw*.92,ch*.92);
    }
  }
  if(r==="text"||r==="pieces"||r==="ids"||r==="children"){
    const sides=diff?["A","B"]:[d.side];
    sides.forEach((side,k)=>{
      const lane=d.lanes.find(l=>l.src.side===side),base=diff?k*246:0;
      if(!lane){text(side+" · Run / N/A",base+120);return}
      const {src,map}=lane,p=src.p,n=Math.max(1,Math.min(near?12:8,Math.floor((diff?172:380)/size)));
      const end=Math.min(src.ids.length,Math.max(src.length,p+1));
      const start=Math.max(0,Math.min(p-Math.floor(n/2),end-n));
      // Compact two-column readout at the parent Input frame.
      if(!diff&&!near&&r!=="children"){
        ctx.font="600 61px system-ui";
        const selected="#ffcf78";
        if(r==="text"){
          const str=map.groups.map(g=>g.text).join("");
          text(side+" · Text",65,"#60dfd0");
          ctx.fillText(Array.from(str).slice(0,20).join("")+(map.groups.length>20?"…":""),24,207,470);
          text(map.bytes.length+" bytes",380,selected);
        }else{
          text(r==="ids"?"p · ID":map.error?"No map":"Pieces",56,"#60dfd0");
          const offset=Math.max(0,Math.min(p-4,end-8));
          for(let i=offset;i<Math.min(end,offset+8);i++){
            ctx.fillStyle=i===p?selected:"#d7f0ff";
            ctx.fillText(label(lane,r==="ids"?4:3,i,d.vocab),12+250*((i-offset)%2),157+Math.floor((i-offset)/2)*93,234);
          }
        }
        return;
      }
      const indices=related({...lane,pick:{key:src.key,station:4,index:p}},0);
      if(r==="text"||r==="children"){
        const g=indices[0]??0,from=Math.max(0,Math.min(map.groups.length-Math.floor(740/size),g-Math.floor(370/size)));
        text(side+" · "+map.groups.length+" graphemes",base+45,"#60dfd0");
        text((from?"…":"")+map.groups.slice(from,from+48).map((_,i)=>label(lane,0,i+from,d.vocab)).join("")||"∅",base+125);
        text(r==="children"?src.length+" IDs · p"+p+" → "+src.ids[p]:indices.map(i=>label(lane,0,i,d.vocab)).join("")||"—",base+205,"#ffcf78");
        if(!diff&&near){
          text(r==="children"?src.ids.slice(start,Math.min(end,start+n)).join("  "):"UTF-8 · "+map.bytes.length+" B",310);
          text(map.error?"Mapping unavailable":indices.map(i=>label(lane,0,i,d.vocab)).join(""),385,"#60dfd0");
        }
      }else{
        text(side+" · "+(r==="ids"?"Session IDs":map.error?"No map":"Verified pieces"),base+40,"#60dfd0");
        for(let i=start;i<Math.min(start+n,end);i++){
          const piece=lane.pieces[i];
          const line=r==="ids"?label(lane,4,i,d.vocab):(piece.generated?"Generated":label(lane,3,i,d.vocab))+"  ·  "+piece.id;
          text(line,base+104+(i-start)*(diff?154:335)/n,i===p?"#ffcf78":"#d7f0ff");
        }
        if(!diff&&near&&r==="pieces"&&!map.error){
          const bytes=related({...lane,pick:{key:src.key,station:3,index:p}},2);
          text((lane.pieces[p]?.prefix?"+20 ":"")+bytes.map(i=>label(lane,2,i,d.vocab)).join(" "),464,"#60dfd0");
        }
      }
    });return;
  }
  const row=(s:string)=>{const a=d.lanes.find(l=>l.src.side===s)?.src;return a?.ids[a.p]};
  const e=(s:string)=>{const i=row(s);return i==null?null:d.matrix?.subarray(i*64,i*64+64)??null};
  if(r==="lookup"||r==="rms"){
    const a=r==="lookup"?combine(e("A"),e("B")):slice(4,17);
    const b=r==="lookup"?slice(0,0):slice(-1,18);
    text(r==="lookup"?"E → L0":"h → RMS → x",60);
    grid(a,8,22,130,220,220,r==="lookup"?1.32723:4);
    grid(b,8,270,130,220,220,r==="lookup"?1.32723:4);
    if(!a||!b)text("Run / N/A",390);
    else text(d.j==null?"64 dimensions":"j"+d.j+" · "+b[d.j].toPrecision(4),404,"#ffcf78");
    if(r==="rms")grid(d.scales,64,22,460,465,20,2);
    return;
  }
  if(r==="matrix"||r==="table"||r==="overview"){
    const w=d.matrix;
    if(!w){text("W · 512 × 64",245);return}
    const x=r==="table"?22:92,width=512-2*x;
    text(r==="overview"?"L4 → RMS → W → P":"Shared W · 512 × 64",48);
    const bands=far?16:near?128:48;
    for(let y=0;y<bands;y++)for(let j=0;j<64;j++){
      let total=0;const lo=Math.floor(y*512/bands),hi=Math.floor((y+1)*512/bands);
      for(let i=lo;i<hi;i++)total+=w[i*64+j];
      ctx.fillStyle=color(total/(hi-lo),1.32723);
      ctx.fillRect(x+j*width/64,100+y*310/bands,width/64+.5,310/bands+.5);
    }
    const ids=r==="table"?(diff?[row("A"),row("B")]:[row(d.side)]):[pick];
    for(const i of ids)if(i!=null){ctx.strokeStyle="white";ctx.lineWidth=3;ctx.strokeRect(x,100+i*310/512,width,4)}
    if(r!=="table"){
      grid(slice(-1,18),4,14,100,66,310,4);
      grid(combine(d.ra?.dist.logits??null,d.rb?.dist.logits??null),8,432,100,66,310,15);
    }
    if(d.j!=null){
      ctx.strokeStyle="#bfe7ff";ctx.lineWidth=2;
      ctx.strokeRect(x+d.j*width/64,100,width/64,310);
    }
    const rowId=ids[0];
    const value=rowId!=null&&d.j!=null?"  "+w[rowId*64+d.j].toPrecision(4):"";
    text("row "+ids.map(i=>i??"—").join(" / ")+(d.j!=null?" · j"+d.j:"")+value,460,"#ffcf78");return;
  }
  const logits=r==="logit",field=logits?"logits":"probs";
  const values=combine(d.ra?.dist[field]??null,d.rb?.dist[field]??null);
  if(!rank||!values){text("Run / N/A",255);return}
  const fmt=(i:number)=>logits?values[i].toFixed(3):(100*values[i]).toFixed(2)+(diff?" pp":"%");
  if(r==="prediction"&&!far){
    const ids=diff?[...new Set([...rank.order.slice(0,3),...(d.rb?.order.slice(0,3)??[])])]:rank.order.slice(0,near?5:3);
    text(diff?"A / B · ΔP":"Top "+ids.length,48,"#60dfd0");
    ids.forEach((i,k)=>text(i+" "+(d.vocab?.[i].display??"")+"  "+fmt(i),120+k*320/ids.length,k===0&&!diff?"#ffcf78":"white"));
    if(d.generated!=null&&!diff)text("Generated "+d.generated,460,"#ffcf78");
    else if(!diff)text("Mass "+(ids.reduce((sum,i)=>sum+values[i],0)*100).toFixed(2)+"%",460);
    return;
  }
  if(far)grid(values,32,18,80,476,332,logits?16:.25);
  else{
    const field=buildDistributionField(logits?"logit":"softmax",d.side,d.ra,d.rb,d.delta,5,"linear");
    const high=Math.max(1e-10,...field.heights.map(Math.abs));
    for(let i=0;i<512;i++){
      const x=22+i%32*14.9,y=91+Math.floor(i/32)*20.5;
      const h=field.heights[i]/high*9;
      ctx.fillStyle="#32465a";ctx.fillRect(x,y,12,1);
      ctx.fillStyle=color(values[i],logits?16:.25);ctx.fillRect(x,y,12,-h);
      if(i===pick){ctx.strokeStyle="white";ctx.lineWidth=2;ctx.strokeRect(x-1,y-10,14,20)}
    }
  }
  text(logits?"z · 512":"P · 512",42);
  if(pick!=null)text("ID "+pick+" · "+fmt(pick),460,"#ffcf78");
}

export function IoPreview({id,data,half,focus}:{id:string;data:PreviewData;half:number[];focus?:readonly number[]}){
  const [spatial,setSpatial]=useState(false);
  const ref=useRef<Mesh>(null),last=useRef("");
  const tex=useMemo(()=>{
    const c=document.createElement("canvas");c.width=c.height=512;
    const t=new CanvasTexture(c);t.colorSpace=SRGBColorSpace;return t;
  },[]);
  useEffect(()=>()=>tex.dispose(),[tex]);
  const pos=useMemo(()=>new Vector3(),[]);
  const anchor=useMemo(()=>new Vector3(),[]);
  const prev=useRef<PreviewData|null>(null);
  const band=useRef(0);
  useFrame(({camera,size})=>{
    const mesh=ref.current;if(!mesh)return;
    mesh.quaternion.copy(camera.quaternion);
    mesh.getWorldPosition(pos).applyMatrix4(camera.matrixWorldInverse);
    const scale=size.height*camera.projectionMatrix.elements[5]/(-2*pos.z);
    const extent=Math.min(half[0],half[1])*2*scale;
    const px=w*scale;
    let visible=scale>0&&Math.abs(pos.x)*scale<size.width/2+half[0]*scale&&Math.abs(pos.y)*scale<size.height/2+half[1]*scale;
    // Hide an intervening preview when orbiting a nearby selected solid.
    if(visible&&focus){
      anchor.fromArray(focus).applyMatrix4(camera.matrixWorldInverse);
      const k=size.height*camera.projectionMatrix.elements[5]/(-2*anchor.z);
      if(k*Math.min(half[0],half[1])*2>=140&&pos.z>anchor.z&&
        Math.abs(anchor.x*k-pos.x*scale)<half[0]*(k+scale)&&
        Math.abs(anchor.y*k-pos.y*scale)<half[1]*(k+scale))visible=false;
    }
    const close=visible&&extent>=(spatial?140:178);
    if(close!==spatial)setSpatial(close);
    mesh.visible=visible&&!spatial&&px>=6;
    if(!mesh.visible)return;
    band.current=px>=168||band.current===2&&px>=144?2:px>=56||band.current>=1&&px>=46?1:0;
    const step=Math.ceil(px/12)*12;
    const bucket=band.current===0?Math.min(step,55):band.current===1?Math.max(56,Math.min(167,step)):Math.max(168,step);
    const key=String(bucket);
    const old=prev.current;
    if(last.current!==key||!old||old.a!==data.a||old.b!==data.b||old.matrix!==data.matrix||
      old.side!==data.side||old.delta!==data.delta||old.vocab!==data.vocab||old.j!==data.j||
      old.candidate!==data.candidate||old.generated!==data.generated||old.scales!==data.scales||
      old.lanes.length!==data.lanes.length||data.lanes.some((l,i)=>old.lanes[i]?.map!==l.map||old.lanes[i]?.src.p!==l.src.p)){
      paint(tex.image.getContext("2d")!,id,data,bucket);
      tex.needsUpdate=true;last.current=key;prev.current=data;
    }
  });
  const w=Math.min(half[0],half[1])*1.8;
  return <group name={"preview/"+id} userData={{span:w}}><mesh ref={ref} raycast={()=>{}}><planeGeometry args={[id.startsWith('input/')?w*1.35:w,w]}/><meshBasicMaterial map={tex} toneMapped={false} fog={false}/></mesh>
    {spatial&&<SpatialPreview id={id} data={data} half={half}/>}
  </group>
}
