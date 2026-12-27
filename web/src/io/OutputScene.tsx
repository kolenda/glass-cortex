import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { Line } from "@react-three/drei";
import { Color, PerspectiveCamera, Vector3 } from "three";
import { explorerViewCamera } from "../scene/explorerZoom";
import { ComponentPanel, FiberLines, GlassPlate, TraceMarker, useSharedHeatmap } from "./EmbeddingLookup3D";
import { matrixLocalPosition, matrixUvToCell, vectorLocalPosition } from "./embeddingLayout";
import { maxAbsOf } from "./embedding";
import { paintSignedWeight } from "./embeddingVisual";
import { DistributionGrid3D } from "./DistributionGrid3D";
import { buildDistributionField, distributionWorldPosition } from "./distributionField";
import { frameOrientedPerspective, projectToCanvas, vocabOverlayInsets } from "./vocabularyCamera";
import { overlayReserved, placeVocabularyLabels, setVocabularyLabels } from "./vocabularyLabels";
import type { VocabularyEntry } from "./vocabulary";
import type { Ranking } from "./ranking";
import type { OutputPanelProps } from "./OutputPanel";
import { fmt, type OutputView } from "./output";

type Point=[number,number,number];
type Anchor={point:Point;text:string;sub:string};
export type OutputProps=OutputPanelProps & {
  matrix:Float32Array|null; rankingA:Ranking|null; rankingB:Ranking|null;
  entries:VocabularyEntry[]|null; fitToken:number;
};
const extent:Record<OutputView,number[]> = {
  overview:[8.5,2.7], dot:[5.95,3.15], matrix:[4.8,2.55], rms:[5.2,2.9], input:[1.7,1.43]
};
function offset([x,y,z]:Point,[u,v,w]:Point,scale=1):Point{return [x+u*scale,y+v*scale,z+w*scale]}
const cell=(p:Point)=>(j:number)=>offset(p,vectorLocalPosition(j));
function Camera({view,fitToken,labels}:{view:OutputView;fitToken:number;labels:Anchor[]}) {
  const {camera,controls,gl,size}=useThree();
  const cam=camera as PerspectiveCamera;
  const ctl=controls as {target:Vector3;update:()=>void}|null;
  const last=useRef("");
  const lastFrame=useRef("");
  const labelKey=labels.map(l=>l.text+l.sub+l.point).join();
  useEffect(()=>{
    if(!ctl)return;
    const frameKey=[view,fitToken,size.width,size.height].join("/");
    if(lastFrame.current===frameKey)return;
    lastFrame.current=frameKey;
    const restore=explorerViewCamera.restore;
    explorerViewCamera.restore=null;
    const [w,h]=extent[view];
    const corners=[-w,w].flatMap(x=>[-h,h].map(y=>new Vector3(x,y,0)));
    const bounds=vocabOverlayInsets(gl.domElement.getBoundingClientRect(),
      document.querySelector("[data-testid=output-chrome]")?.getBoundingClientRect()??null,14);
    const {look}=frameOrientedPerspective(cam,bounds,new Vector3(0,.27,0),corners,view==="matrix"?4:13,8,28,.98);
    ctl.target.copy(look);
    if(restore){cam.position.fromArray(restore.position);ctl.target.fromArray(restore.target)}
    ctl.update();
  },[cam,ctl,view,fitToken,size.width,size.height,gl]);
  useEffect(()=>{
    if(!ctl)return;
    const el=gl.domElement;
    const wheel=(ev:WheelEvent)=>{
      ev.preventDefault();
      const direction=cam.position.clone().sub(ctl.target);
      cam.position.copy(ctl.target).add(direction.setLength(Math.min(200,Math.max(1,direction.length()*Math.exp(ev.deltaY*.001)))));
      ctl.update();
    };
    el.addEventListener("wheel",wheel,{passive:false});
    return ()=>{el.removeEventListener("wheel",wheel);setVocabularyLabels([])};
  },[ctl,cam,gl]);
  useFrame(()=>{
    if(!ctl)return;
    const key=cam.matrixWorld.elements.join()+size.width+","+size.height+labelKey;
    if(key===last.current)return;
    last.current=key;
    explorerViewCamera.current={position:cam.position.toArray() as Point,target:ctl.target.toArray() as Point};
    const candidates=labels.flatMap(({point,text,sub},id)=>{
      const p=projectToCanvas(new Vector3(...point),cam,size.width,size.height);
      return p.visible?[{id:id+3000,text,sub,sx:p.x,sy:p.y,priority:1}]:[];
    });
    setVocabularyLabels(placeVocabularyLabels(candidates,overlayReserved(size.width,size.height),size));
  });
  return null;
}

function Panel({p,v,dim,pick}:{p:Point;v:Float32Array|null;dim:number|null;pick:OutputProps["pick"]}){
  const [hover,setHover]=useState<number|null>(null);
  return <group position={p}>
    <GlassPlate width={1.68} height={1.68} position={[0,0,0]}/>
    <ComponentPanel values={v} scaleM={maxAbsOf(v)} selected={dim} hover={hover} unavailable={!v}
      onSelect={j=>pick(j===dim?null:j)} onHover={setHover}/>
  </group>;
}
export function OutputScene(props:OutputProps) {
  const {view,data:d,dim,id,scales,row,matrix,select,pick,fitToken,rankingA,rankingB,entries}=props;
  const M=useMemo(()=>maxAbsOf(matrix),[matrix]);
  const heat=useSharedHeatmap(matrix,"overview",id,dim,M);
  const delta=d.side==="diff"?"Δ":"";
  const labels:Anchor[]=[], nodes:ReactNode[]=[];
  const label=(p:Point,text:string,sub:string,y=1)=>{
    labels.push({point:offset(p,[0,y,0]),text,sub});
  };
  function panel(p:Point,v:Float32Array|null,title:string,sub:string){
    label(p,title,v?sub:"N/A",view==="dot" && p[1] < -1 ? .69 : 1);
    nodes.push(<Panel key={title} p={p} v={v} dim={dim} pick={pick}/>);
  }
  function bundle(a:(j:number)=>Point,b:(j:number)=>Point,v:Float32Array|null,source=false){
    if(!v)return;
    const pairs=Array.from(v,(_,j)=>({a:a(j),b:b(j)}));
    nodes.push(<FiberLines key={"fiber"+nodes.length} pairs={pairs} values={v} scaleM={maxAbsOf(v)} selected={dim} source={source}/>);
  }
  function link(a:Point,b:Point,color="#a4d8ff"){
    nodes.push(<Line key={"path"+nodes.length} points={[a,b]} color={color} lineWidth={2} transparent opacity={.85} depthWrite={false} raycast={()=>{}}/>);
  }
  function table(p:Point,scale:number) {
    const at=(j:number)=>offset(p,matrixLocalPosition(id,j,"overview",id),scale);
    label(p,"W_cls = W_embed","512 × 64 · row "+id,view==="dot" ? .7 : 1.8*scale);
    const y=matrixLocalPosition(id,0,"overview",id)[1];
    nodes.push(<group key="matrix" position={p} scale={scale}>
      <GlassPlate position={[0,0,0]} width={2.72} height={3.55}/>
      {heat&&<mesh material={heat} position={[0,0,.02]} onClick={e=>{
        e.stopPropagation();
        const c=e.uv&&matrixUvToCell(e.uv.x,e.uv.y,"overview",id);
        if(c){select(c.row);pick(c.col)}
      }}><planeGeometry args={[2.72,3.55]}/></mesh>}
      <Line points={[[-1.42,y,.025],[1.42,y,.025]]} color="#fff4ae" lineWidth={2} raycast={()=>{}}/>
      {dim!=null&&row&&<TraceMarker point={matrixLocalPosition(id,dim,"overview",id)} radius={.064/scale} color={paintSignedWeight(row[dim],M).clone()}/>}
    </group>);
    return at;
  }
  const value=(v:Float32Array|null)=>dim==null?"64 components":"j "+dim+" · "+fmt(v?.[dim],4);
  const h:Point=[-4.45,1.36,0],x:Point=[-1.22,1.36,.22],w:Point=[-1.22,-1.62,.22];
  const product:Point=[1.95,-.2,.62],sum:Point=[4.45,-.2,.62];
  if(view==="dot"){
    panel(h,d.h,delta+"L4 output",value(d.h));
    panel(x,d.x,"RMSNorm → "+delta+"x",value(d.x));
    panel(w,row,"Row "+id,value(row));
    panel(product,d.terms,"×   "+delta+"Products",value(d.terms));
    const at=table([-4.45,-1.64,0],.54);
    bundle(cell(h),cell(x),d.h);
    bundle(at,cell(w),row);
    bundle(cell(x),cell(product),d.x);
    bundle(cell(w),cell(product),row);
    bundle(cell(product),()=>sum,d.terms);
    label(sum,"Σ   "+delta+"logit "+id,fmt(d.z,6),.42);

    if(d.z!=null)nodes.push(<TraceMarker key="sum" point={sum} radius={.145} color={paintSignedWeight(d.z,Math.abs(d.z)).clone()}/>);
  } else if(view==="rms"){
    const input:Point=[-3.85,-.35,0],r:Point=[-1.32,-.35,.32],g:Point=[1,1.08,0],out:Point=[3.78,-.35,.18];
    panel(input,d.h,delta+"L4 output h",value(d.h));
    panel(g,scales,"Learned g",value(scales));
    panel(out,d.x,delta+"Normalized x",value(d.x));
    label(r,delta+"Mean h² · "+fmt(d.ms),"ε = 1e−5",.65);
    label(r,delta+"Inv RMS",fmt(d.r,7),-1.13);
    if(dim!=null)label(input,delta+"h["+dim+"]²",fmt(d.value(d.a?.rms.square,d.b?.rms.square),6),-1.87);
    bundle(cell(input),()=>r,d.h);
    bundle(()=>r,cell(out),d.x);
    bundle(cell(g),cell(out),d.x?scales:null);
    if(d.r!=null)nodes.push(<TraceMarker key="r" point={r} radius={.15} color={new Color("#73baff")}/>);
  } else if(view==="matrix"){
    const at=table([-2.43,-.23,0],1.1),target:Point=[2.19,-.23,.3];
    panel(target,row,"W["+id+", :]",value(row));
    bundle(at,cell(target),row);
  } else if(view==="input")panel([0,0,0],d.h,delta+"L4 output h",value(d.h));
  else {
    const input:Point=[-7,0,0],norm:Point=[-4.25,0,.22],mat:Point=[-1.02,0,0];
    panel(input,d.h,delta+"L4 output",value(d.h));
    panel(norm,d.x,"Final RMSNorm",delta+"x · "+(dim==null?"64":fmt(d.x?.[dim],4)));
    bundle(cell(input),cell(norm),d.h);
    const at=table(mat,.94);
    const dot:Point=[.88,0,.65];
    label([1.62,-2.86,0],delta+"Σ Wᵢⱼ xⱼ",fmt(d.z,4),0);
    if(d.x){
      // Feed the selected dot from x below the table, never through an unrelated row.
      const a=dim==null?offset(norm,[.9,0,0]):cell(norm)(dim);
      nodes.push(<Line key="hidden" points={[a,[-2.65,-2,.25],[.52,-2,.25],dot]}
        color={dim==null?"#9acdf4":paintSignedWeight(d.x[dim],maxAbsOf(d.x)).clone()}
        lineWidth={dim==null?1.5:3} raycast={()=>{}}/>);
      link(at(dim??63),dot,"#ffdf84");
      nodes.push(<TraceMarker key="dot" point={dot} radius={.093} color={new Color("#ffd764")}/>);
    }
    label([4.88,-1.92,0],"All 512 → P","",-0.25);
    for(const stage of ["logit","softmax"] as const){
      const p:Point=stage==="logit"?[3.08,0,0]:[6.64,0,0];
      const field=buildDistributionField(stage,d.side,rankingA,rankingB,d.delta,5,"linear");
      label(p,delta+(stage==="logit"?"Logits · 512":"Softmax · 512"),stage==="logit"?fmt(d.z):fmt(d.p)+(delta?" p.p.":"%"),1.15);
      nodes.push(<group key={stage} position={p} scale={.54}>
        <DistributionGrid3D stage={stage} rankingA={rankingA} rankingB={rankingB} side={d.side}
          deltaAvailable={d.delta} topN={5} selected={id} entries={entries} hoverId={null} onHover={()=>{}}
          onSelect={select} onFocusToken={()=>props.open("dot")} generateSelectedId={null} visualScale="linear" overview/>
      </group>);
      if(!field.unavailable&&stage==="logit")link(dot,offset(p,distributionWorldPosition(id,field.heights[id]),.54));
    }
  }
  return <group name="output-head"><Camera view={view} fitToken={fitToken} labels={labels}/>{nodes}</group>;
}
