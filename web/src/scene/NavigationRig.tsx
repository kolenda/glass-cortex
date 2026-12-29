import { ioRoute } from "./ioNavigation";
import { useEffect, useMemo, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { Box3, Vector3, Plane, Raycaster, Vector2, type PerspectiveCamera } from "three";
import { buildModelGraph, nodeById } from "../inspection/modelGraph";
import { buildExplorerLayout } from "./explorerLayout3d";
import { panelOrigin } from "./layoutRuntime";
import { detailCenterY, matrixExtent } from "./detailLayout";
import type { ExplorerDetailPath } from "./explorerNavTypes";
import type { ExplorerLod } from "./explorerLayout";
import { enterThreshold, wheelDyPx, zoomK } from "./semanticZoom";
import { navDiagnosticsStore as diag } from "../navigation/navDiagnosticsStore";
import { publishNavProbe, type NavDiagnosticsStoreRaycast } from "../navigation/navDiagnosticsProbe";
import { pickNavPrimary } from "../navigation/navPick";
import { registerNavPickBridge, unregisterNavPickBridge } from "../navigation/navPickBridge";
import { recordNavDecision } from "../navigation/navDecision";
import { recordWheelInput } from "../navigation/navInputRecord";
import { CameraMotion, footprint, type Orbit } from "./CameraMotion";
import { canEnter, navigation, parentId, tensorPath } from "./navigationModel";
import { captureView, explorerViewCamera } from "./explorerZoom";
import { renderSettingsStore } from "../render/renderSettingsStore";

export type SemanticCommand =
  | {type:"io";id:string}
  | {type:"select";id:string}
  | {type:"enter";level:1|2;layer:number|null;id:string}
  | {type:"matrix";ownerId:string}
  | {type:"operation";ownerId:string;row:number;col:number}
  | {type:"up"|"reverse"|"forward"|"back"|"home"};

const graph=buildModelGraph();
const probe=new URLSearchParams(location.search).has("gcProbe");
const pointer=new Vector2(),ray=new Raycaster(),plane=new Plane(),normal=new Vector3();
type Hit=ReturnType<typeof pickNavPrimary>;
type Props={lod:ExplorerLod;expandedLayer:number|null;detail:ExplorerDetailPath|null;selected:string|null;
  embeddingRow?:number;resetToken:number;loaded:boolean;fitToken:number;onSemantic:(cmd:SemanticCommand)=>void};

function project(cam:PerspectiveCamera,el:HTMLCanvasElement,p:Vector3){
  const r=el.getBoundingClientRect();
  const v=p.clone().project(cam);
  return {sx:r.left+(v.x+1)*r.width/2,sy:r.top+(1-v.y)*r.height/2};
}
function cell(hit:Hit){
  if(!hit||hit.info.kind!=="matrix")return null;
  const {rows,cols,center,width,height}=hit.info;
  if(!center||!width||!height||!rows||!cols)return null;
  const p=hit.object.parent!.worldToLocal(hit.point.clone());
  const row=Math.floor((.5-(p.y-center[1])/height)*rows);
  const col=Math.floor((.5+(p.x-center[0])/width)*cols);
  if(row<0||col<0||row>=rows||col>=cols||row*cols+col>=(hit.info.count??Infinity))return null;
  return {row,col,size:height/rows};
}

export function NavigationRig(props:Props){
  const {camera,controls,gl,scene}=useThree();
  const cam=camera as PerspectiveCamera,ctl=controls as unknown as Orbit;
  const el=gl.domElement;
  const {lod,expandedLayer,detail,fitToken}=props;
  const level=detail?.mode==="operation"?4:detail?.mode==="matrix"?3:lod;
  const lastReset=useRef(props.resetToken);
  const key=[props.resetToken,level,expandedLayer,detail?.ownerId,detail?.rows,detail?.cols,fitToken,renderSettingsStore.layoutRevision].join(":");
  const layout=useMemo(()=>buildExplorerLayout(graph,{lod,expandedLayer,detail}),[key]);
  const motion=useMemo(()=>new CameraMotion(cam,ctl),[cam,ctl]);
  const live=useRef({...props,level,layout,key});
  live.current={...props,level,layout,key};
  const state=useRef({id:"",sign:0,approach:0,q:0,contextQ:0,cellPx:0,over:false,ptr:null as [number,number]|null,
    lastRay:null as NavDiagnosticsStoreRaycast|null, pending:null as null|{level:number;expected:number;id:string;dy:number;time:number;type:string;gesture:number;q:number;contextQ:number;fitQ:number;approach:number},
    lastProbe:0});
  const st=state.current;
  function decision(outcome:string,reason:string,dy:number,moved=false,confirmed?:NonNullable<typeof st.pending>){
    const from=confirmed?.level??live.current.level;
    recordNavDecision({outcome,reason,wheelDyPx:dy,cameraMoved:moved,semanticChanged:!!confirmed&&from!==live.current.level,
      lodBefore:from,lodAfter:live.current.level,context:diag.snapshot.context,candidateId:confirmed?.id??st.id,
      projectedQ:confirmed?.q??st.q,contextQ:confirmed?.contextQ??st.contextQ,qFit:confirmed?.fitQ??motion.fitQ,approach:confirmed?.approach??st.approach,wheelSign:st.sign,
      gestureId:confirmed?.gesture,transition:motion.active?{from:motion.fromLevel,to:motion.level,dir:Math.sign(motion.level-motion.fromLevel),t0:motion.t0}:null});
  }
  useEffect(()=>{
    if(!ctl)return;
    registerNavPickBridge(cam,scene,el);
    const tip=document.createElement("div");
    tip.className="nav-tooltip";tip.hidden=true;
    const host=el.closest(".scene-stage")??el.parentElement!;
    host.appendChild(tip);
    const capture=()=>{explorerViewCamera.current=captureView(cam,ctl,motion.key,motion.fitQ);};
    const track=(x:number,y:number)=>{
      st.ptr=[x,y];
      const raw=pickNavPrimary(cam,scene,el,x,y);
      const hit=raw && (live.current.level<3||["matrix","term","result"].includes(raw.info.kind))?raw:null;
      st.id=hit?.info.id??"";
      st.lastRay=hit?{id:st.id,kind:hit.info.kind,point:hit.point.toArray(),canvas:[x,y]}:null;
      st.q=hit?footprint(cam,new Box3().setFromObject(hit.object)):0;
      st.over=canEnter(live.current.level,st.id,hit?.info.stage,live.current.loaded);
      if(hit?.info.kind==="matrix"){
        const c=cell(hit);
        st.over=!!c&&live.current.loaded&&(hit.info.ownerId!=="embedding/table"||c.row===live.current.embeddingRow);
      }
      return hit;
    };
    function request(cmd:SemanticCommand,expected:number,dy:number,id:string){
      if(st.pending){decision("pending","previous command awaiting render",dy);return;}
      capture();
      if(dy!==0&&beforeZoom&&cmd.type!=="reverse")explorerViewCamera.current=beforeZoom;
      st.pending={level:live.current.level,expected,id,dy,time:performance.now(),type:cmd.type,gesture:diag.getActiveGestureId(),
        q:st.q,contextQ:st.contextQ,fitQ:motion.fitQ,approach:st.approach};
      st.approach=0;
      tip.hidden=true;
      live.current.onSemantic(cmd);
    }
    function expand(hit:NonNullable<Hit>,dy:number){
      const {id,layer,stage,ownerId}=hit.info;
      const l=live.current.level;
      if(!canEnter(l,id,stage,live.current.loaded))return false;
      if(l<2 && ioRoute(id))request({type:"io",id},1,dy,id);
      else if(l===0)request({type:"enter",level:1,layer:layer??null,id},1,dy,id);
      else if(l===1&&layer!=null)request({type:"enter",level:2,layer,id:"block/"+layer},2,dy,id);
      else if(l<=2&&stage!=null)request({type:"matrix",ownerId:id},3,dy,id);
      else if(l===3&&ownerId){
        const c=cell(hit);
        if(!c||!st.over)return false;
        request({type:"operation",ownerId,row:c.row,col:c.col},4,dy,ownerId);
      }else return false;
      return true;
    }
    let beforeZoom:typeof explorerViewCamera.current=null;
    let candidate="",lastWheel=0;
    const onWheel=(ev:WheelEvent)=>{
      ev.preventDefault();ev.stopPropagation();recordWheelInput(ev,el);
      tip.hidden=true;
      const dy=wheelDyPx(ev.deltaY,ev.deltaMode,el.clientHeight);
      if(!dy){decision("ignored","no vertical delta",dy);return;}
      const l=live.current.level,sign=dy<0?1:-1;
      const now=performance.now();
      if(dy<0&&now-lastWheel>180)st.approach=0;
      lastWheel=now;
      if(st.sign!==sign)st.approach=0;
      if(!st.approach){capture();beforeZoom=explorerViewCamera.current;}
      st.sign=sign;
      if(st.pending){decision("pending","awaiting mounted detail",dy);return;}
      if(motion.active&&navigation.mode==="Manual")motion.interrupt();
      if(motion.active&&navigation.mode!=="Manual"){
        const dir=Math.sign(motion.level-motion.fromLevel);
        if(sign===-dir&&Math.abs(dy)>=12&&motion.fromLevel>=0){
          request({type:"reverse"},motion.fromLevel,dy,st.id);return;
        }
        // Keep the remaining geometry path, accelerate it with additional wheel input.
        const ms=Math.abs(dy)*.55;
        motion.t0-=ms;
        motion.tick(performance.now());
        decision("advance","wheel advanced transition",dy,true);return;
      }
      const hit=track(ev.clientX,ev.clientY);
      if(dy<0&&candidate!==st.id){
        st.approach=0;
        candidate=st.id;
        capture();beforeZoom=explorerViewCamera.current;
      }
      const rect=el.getBoundingClientRect();
      pointer.set(2*(ev.clientX-rect.left)/rect.width-1,1-2*(ev.clientY-rect.top)/rect.height);
      ray.setFromCamera(pointer,cam);
      plane.setFromNormalAndCoplanarPoint(cam.getWorldDirection(normal),ctl.target);
      const anchor=(dy<0?hit?.point:null)??ray.ray.intersectPlane(plane,new Vector3())??ctl.target.clone();
      const r=cam.position.distanceTo(ctl.target);
      const min=[3.5,3.2,1.8,.65,1.5][l];
      const k=Math.min(800/r,Math.max(min/r,zoomK(dy*navigation.speed),hit&&dy<0?Math.min(1,.48/cam.position.distanceTo(anchor)):0));
      cam.position.sub(anchor).multiplyScalar(k).add(anchor);
      ctl.target.sub(anchor).multiplyScalar(k).add(anchor);
      cam.far=Math.max(250,r*k*10);cam.updateProjectionMatrix();cam.updateMatrixWorld();
      st.approach+=Math.abs(dy)*.0016*navigation.speed;
      st.contextQ=footprint(cam,motion.bounds);
      if(hit)st.q=footprint(cam,new Box3().setFromObject(hit.object));
      const moved=Math.abs(k-1)>1e-8;
      if(dy>0&&l>0&&navigation.mode!=="Manual"&&st.approach>=.12&&
        (st.contextQ<=navigation.exitRatio*motion.fitQ||st.approach>=1.55)){
        request({type:"up"},l===3&&live.current.expandedLayer==null?1:l-1,dy,st.id);return;
      }
      // LOD4 explains a value and must not open merely by zooming.
      if(dy<0&&l<3&&navigation.mode==="Semantic"&&hit&&st.approach>=.12){
        const c=cell(hit);
        if(c){
          const a=project(cam,el,hit.point),b=project(cam,el,hit.point.clone().add(new Vector3(0,c.size,0)));
          st.cellPx=Math.hypot(a.sx-b.sx,a.sy-b.sy);
        }
        const threshold=enterThreshold(l===1&&hit.info.kind==="node"?2:l);
        if((l<3?st.q>=(threshold??Infinity):c&&st.cellPx>=navigation.cellPx)&&expand(hit,dy))return;
      }
      decision(moved?"dolly":"limit",moved?navigation.mode+" / geometric zoom":"safe distance limit",dy,moved);
    };
    let down:PointerEvent|null=null,drag=false;
    // A native dblclick rounds coordinates and can arrive after selection has
    // reflowed the canvas. Keep the first press of this native click sequence.
    let pressed:Hit=null, firstNode:Hit=null, firstKey="";
    const onClick=(e:MouseEvent)=>{
      if(e.detail!==1)return;
      firstNode=!drag && pressed?.info.kind==="node"?pressed:null;
      firstKey=live.current.key;
    };
    const onDown=(e:PointerEvent)=>{
      pressed=e.button===0?pickNavPrimary(cam,scene,el,e.clientX,e.clientY):null;
      tip.hidden=true;down=e;drag=false;
      if(e.button===3||e.button===4){e.preventDefault();live.current.onSemantic({type:e.button===3?"back":"forward"});return;}
      if(motion.active)motion.interrupt();
    };
    function focus(obj:import("three").Object3D){
      const box=new Box3().setFromObject(obj);
      if(!box.isEmpty())motion.begin(scene,live.current.layout,live.current.level,live.current.key,box);
    }
    const onKey=(e:KeyboardEvent)=>{
      if(e.key==="Enter" && live.current.level<2 && ioRoute(live.current.selected) && !(e.target as HTMLElement)?.closest("input,textarea,button,select")){live.current.onSemantic({type:"io",id:live.current.selected!});return;}
      if(e.key.toLowerCase()!=="f"||e.ctrlKey||e.altKey||(e.target as HTMLElement)?.closest("input,textarea,select"))return;
      const id=live.current.level===4?"operation":live.current.level===3?"tensor":live.current.selected?.replace(/^block\/(\d+)$/,live.current.level===1?"panel/$1":"block/$1");
      const o=id&&motion.parts.get(id)?.obj;
      if(o)focus(o);
    };
    const onMove=(e:PointerEvent)=>{
      if(down&&Math.hypot(e.clientX-down.clientX,e.clientY-down.clientY)>4)drag=true;
      if(e.buttons||motion.active){tip.hidden=true;return;}
      const hit=track(e.clientX,e.clientY);
      if(!hit){tip.hidden=true;return;}
      const i=hit.info,n=nodeById(graph,i.ownerId??i.id),c=cell(hit);
      const spec=i.stage!=null?tensorPath(i.ownerId??i.id,i.layer??-1,i.stage,live.current.detail?.cols?live.current.detail.cols-1:0):null;
      const shape=i.kind==="panel"?"64 residual components":i.rows?i.rows+" × "+i.cols:spec?.matrixSource==="weight"?"Weights "+spec.rows+" × "+spec.cols:
        i.stage===7||i.stage===8?"8 heads × prefix":i.stage===15?"Activation · 172":i.stage!=null?"Activation · "+(spec!.rows!*spec!.cols!):"Model structure";
      const label=n?.label??(i.layer!=null?"Block L"+i.layer:i.id);
      const action=i.ownerId==="embedding/table"&&!st.over&&live.current.loaded?"Gather uses token row "+live.current.embeddingRow+" · click to read weight":st.over?(c?"Double-click to open calculation":"Double-click to expand"):!live.current.loaded?"Run to inspect activations":"Double-click to focus";
      const descriptions:Record<number,string>={0:"Residual stream entering this block",1:"Normalizes the input before attention",2:"Query projection before rotation",3:"Shared key projection before rotation",4:"Shared values for grouped query heads",5:"Rotates query pairs by token position",6:"Rotates key pairs by token position",9:"Aggregates values with causal attention",14:"Parallel FFN up projection",16:"Returns the gated features to the residual stream",17:"Adds the FFN output to the residual",18:"Normalizes the final residual stream",19:"Vocabulary scores and next-token distribution",7:"Scaled query–key similarity",8:"Causal softmax over previous and current tokens",10:"Mixes attention heads into the residual stream",11:"Adds the attention output to the block input",12:"Normalizes the residual before the FFN",13:"Projects the gate input before SiLU",15:"Multiplies SiLU(gate) by Up"};
      tip.textContent=label+(c?" ["+c.row+", "+c.col+"]":"")+" · "+shape+"\n"+(descriptions[i.stage??-1]??"")+"\n"+action;
      const r=host.getBoundingClientRect();tip.hidden=false;
      tip.style.left=Math.max(0,Math.min(e.clientX-r.left+14,r.width-tip.offsetWidth))+"px";
      tip.style.top=Math.max(0,Math.min(e.clientY-r.top+16,r.height-tip.offsetHeight))+"px";
    };
    const onUp=(e:PointerEvent)=>{
      const start=down;down=null;
      if(!start||e.button!==0||drag||Math.hypot(e.clientX-start.clientX,e.clientY-start.clientY)>4)return;
      const hit=track(e.clientX,e.clientY);
      if(hit?.info.kind==="node")live.current.onSemantic({type:"select",id:hit.info.id});
      decision("select:click",st.id||"background",0);
    };
    // Use the OS double-click gesture. Frame time must never decide whether two clicks count.
    const onDouble=(e:MouseEvent)=>{
      if(drag||e.button!==0)return;
      const hit=track(e.clientX,e.clientY) ?? (firstKey===live.current.key ? firstNode : null);
      firstNode=null;
      tip.hidden=true;
      if(!hit){
        const {level:l,expandedLayer}=live.current;
        if(l>0)request({type:"up"},l===3&&expandedLayer==null?1:l-1,0,"background");
      }else if(!expand(hit,0))focus(hit.object);
    };
    const leave=()=>{tip.hidden=true;st.id="";st.over=false;};
    const cancel=()=>{down=null;leave();};
    el.addEventListener("click",onClick);
    el.addEventListener("dblclick",onDouble);
    el.addEventListener("wheel",onWheel,{capture:true,passive:false});
    el.addEventListener("pointerdown",onDown,true);el.addEventListener("pointermove",onMove);
    el.addEventListener("pointerup",onUp);el.addEventListener("pointerleave",leave);
    el.addEventListener("pointercancel",cancel);window.addEventListener("keydown",onKey);
    return ()=>{
      motion.clearDepartures();unregisterNavPickBridge();tip.remove();
      el.removeEventListener("click",onClick);
      el.removeEventListener("dblclick",onDouble);
      el.removeEventListener("wheel",onWheel,true);
      el.removeEventListener("pointerdown",onDown,true);el.removeEventListener("pointermove",onMove);
      el.removeEventListener("pointerup",onUp);el.removeEventListener("pointerleave",leave);
      el.removeEventListener("pointercancel",cancel);window.removeEventListener("keydown",onKey);
    };
  },[cam,ctl,scene,el,motion]);

  useFrame(()=>{
    if(!ctl)return;
    const now=performance.now();
    const p=st.pending;
    if(motion.key!==key){
      const bounds=new Box3();
      if(level===1&&props.selected==="input"){
        for(const p of layout.picks)if(p.id.startsWith("input/"))bounds.expandByPoint(new Vector3(...p.world));
        bounds.expandByScalar(.35);
      }
      const owner=explorerViewCamera.focus;
      explorerViewCamera.focus=undefined;
      const subject=owner&&layout.picks.find(p=>p.id===owner);
      if(subject&&bounds.isEmpty()){
        const center=new Vector3(...subject.world);
        bounds.setFromCenterAndSize(center,level===0?new Vector3(.8,1.08,.56):new Vector3(.48,.36,.28));
      }
      motion.begin(scene,layout,level,key,bounds.isEmpty()?undefined:bounds,lastReset.current!==props.resetToken);
      lastReset.current=props.resetToken;
      st.approach=0;st.over=false;st.id="";st.q=0;st.cellPx=0;
    }
    // A worker response can mount a tensor or trace several frames after its address.
    const activePart=level===3?motion.parts.get("tensor"):level===4?motion.parts.get("operation"):null;
    if(activePart&&!activePart.solids.length&&activePart.obj.children.length){
      activePart.obj.traverse(o=>{if("isInstancedMesh" in o)activePart.solids.push(o as import("three").InstancedMesh);});
    }
    motion.tick(now);
    const target=ctl.target;
    explorerViewCamera.current=captureView(cam,ctl,motion.key,motion.fitQ);
    Object.assign(window,{__gcViewCamera:explorerViewCamera.current});
    if(p){
      const kind=level===3?"tensor":level===4?"operation":null;
      const root=kind?scene.getObjectByName("nav-"+kind):null;
      const mounted=kind?root?.visible&&root.children.length>0&&root.userData.owner===detail?.ownerId&&props.selected===detail?.ownerId:
        level===2?motion.parts.has("block/"+expandedLayer+"/0"):motion.parts.has(level===1?"panel/0":"input");
      if(level===p.expected&&mounted&&(p.type!=="enter"||level!==2||p.id.endsWith("/"+expandedLayer))&&(!(p.type==="operation"||p.type==="matrix")||detail?.ownerId===p.id)){
        decision(p.type==="up"?"up":p.type==="reverse"?"reverse":level===4?"enter:operation":"enter","confirmed mounted view",p.dy,false,p);
        st.pending=null;
      }else if(now-p.time>5000){
        decision("rejected","view not mounted",p.dy);st.pending=null;
      }
    }
    if(!probe&&!diag.needsProbe()&&!diag.anyActive())return;
    if(!probe&&now-st.lastProbe<100)return;
    st.lastProbe=now;
    st.contextQ=footprint(cam,motion.bounds);
    const tr=motion.active?{from:motion.fromLevel,to:level,dir:Math.sign(level-motion.fromLevel),t0:motion.t0,progress:motion.progress}:null;
    const parent=parentId(level,expandedLayer,detail?.ownerId);
    if(probe){
      const subjects=layout.picks.map(p=>({id:p.id,...project(cam,el,motion.parts.get(p.id)?.pos??new Vector3(...p.world))}));
      for(let L=0;L<5;L++){
        if(!motion.parts.has("panel/"+L))continue;
        const origin=panelOrigin(L);
        origin.x+=layout.panelOffsets[L];
        subjects.push({id:"panel/"+L,...project(cam,el,motion.parts.get("panel/"+L)?.pos??origin)});
      }
      if(level===3&&layout.detailAnchor&&detail){
        const {rows=1,cols=1}=detail;
        const {height,width}=matrixExtent(rows,cols);
        const [x,y,z]=layout.detailAnchor;
        const cy=detailCenterY(y,height);
        for(const [r,c] of [[Math.min(28,rows-1),Math.min(3,cols-1)],[0,0],[rows-1,cols-1]]){
          subjects.push({id:"cell/"+r+"/"+c,...project(cam,el,new Vector3(x+((c+.5)/cols-.5)*width,cy+(.5-(r+.5)/rows)*height,z))});
        }
        subjects.push({id:"matrix-center",...project(cam,el,new Vector3(x,cy,z))});
      }
      const root=scene.getObjectByProperty("name",level===4?"nav-operation":"nav-tensor");
      let instances=0, inFrame=false;
      root?.updateMatrixWorld();
      root?.traverseVisible(o=>{
        if(!("isInstancedMesh" in o))return;
        const mesh=o as import("three").InstancedMesh;
        instances+=mesh.count;
        if(!mesh.count||inFrame)return;
        // Project a real instance centre, independently of the layout's pick probe.
        const projected=new Vector3().fromArray(mesh.instanceMatrix.array,16*Math.floor(mesh.count/2)+12)
          .applyMatrix4(mesh.matrixWorld).project(cam);
        inFrame=Math.max(Math.abs(projected.x),Math.abs(projected.y),Math.abs(projected.z))<=1;
      });
      Object.assign(window,{__gcNav:{level,lod,layer:expandedLayer,detail:detail?.mode??"none",owner:detail?.ownerId,mode:navigation.mode,
        qFit:motion.fitQ,q:st.q,contextQ:st.contextQ,transition:tr,subjects,parent,hover:st.id,selected:props.selected,
        instances,inFrame,pending:!!st.pending,distance:cam.position.distanceTo(target),cellPx:st.cellPx}});
    }
    if(diag.anyActive()){
      publishNavProbe({parts:motion.parts,camera:cam,canvas:el,lod,expandedLayer,detail,selectedId:props.selected,focusedId:detail?.ownerId??props.selected,
        acc:{sign:st.sign,approach:st.approach,qFit:motion.fitQ},hoverId:st.id,lastRaycast:st.lastRay,pivot:target,transition:tr,
        matrixCellPx:st.cellPx,contextQ:st.contextQ,projectedQ:st.q,candidateId:st.id||null});
      diag.setSnapshot({pointerCanvas:st.ptr,parentId:parent,canExpand:st.over,transition:tr,enterThreshold:enterThreshold(level===1&&st.id&&!st.id.startsWith("panel/")?2:level),exitThreshold:motion.fitQ*navigation.exitRatio});
    }
  });
  return null;
}
