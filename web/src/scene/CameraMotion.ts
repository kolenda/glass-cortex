import { Box3, Vector3, Quaternion, Group, Mesh, InstancedMesh, type Object3D, type PerspectiveCamera } from "three";
import { frameSubjectPerspective } from "./cameraFit";
import { aabbCorners, type ExplorerLayout } from "./explorerLayout3d";
import { navigation } from "./navigationModel";
import { restoreView, explorerViewCamera } from "./explorerZoom";
import { navDiagnosticsStore } from "../navigation/navDiagnosticsStore";
import { captureCameraPose } from "../navigation/navCameraPose";

export type Orbit = {target: Vector3; enabled:boolean; update:()=>void};
const v=new Vector3(), axis=new Vector3(0,1,0);

// A near-plane crossing is a saturated footprint, never a projection through the eye.
export function footprint(cam:PerspectiveCamera,box:Box3){
  if(box.isEmpty())return 0;
  let x=Infinity,y=Infinity,X=-Infinity,Y=-Infinity,behind=false;
  for(let i=0;i<8;i++){
    v.set(i&1?box.max.x:box.min.x,i&2?box.max.y:box.min.y,i&4?box.max.z:box.min.z).applyMatrix4(cam.matrixWorldInverse);
    if(v.z>=-cam.near){behind=true;continue;}
    v.applyMatrix4(cam.projectionMatrix);
    x=Math.min(x,v.x);X=Math.max(X,v.x);y=Math.min(y,v.y);Y=Math.max(Y,v.y);
  }
  return !Number.isFinite(x)?0:behind?4:Math.min(4,Math.max(X-x,Y-y)/2);
}

type LivePart={obj:Object3D; pos:Vector3; scale:Vector3; solids:Mesh[]};
type Pose={target:Vector3; rotation:Quaternion; distance:number; fov:number};
function pose(cam:PerspectiveCamera,target:Vector3):Pose{
  return {target:target.clone(),rotation:cam.quaternion.clone(),distance:cam.position.distanceTo(target),fov:cam.fov};
}
function posKey(a:number[]){return a.map(n=>n.toFixed(5)).join(",");}

// A single clock drives the camera, glass, instanced dots, graph routes and detail roots.
export class CameraMotion {
  parts=new Map<string,LivePart>();
  fromLevel=0;
  level=-1;
  key="";
  t0=0;
  ms=0;
  active=false;
  progress=1;
  fitQ=0.8;
  bounds=new Box3();
  private start!:Pose;
  private end!:Pose;
  private updates:((u:number)=>void)[]=[];
  private manual=false;
  private departing:Mesh[]=[];
  clearDepartures(){
    for(const mesh of this.departing){
      const group=mesh.parent;
      mesh.removeFromParent();
      if(group&&!group.children.length)group.removeFromParent();
      mesh.geometry.dispose();
      if(!Array.isArray(mesh.material))mesh.material.dispose();
      if(mesh instanceof InstancedMesh)mesh.dispose();
    }
    this.departing=[];
  }
  // Keep the departing solid only for this transition. It must not be raycast or
  // counted as mounted detail. R3F owns the original buffers and may dispose them.
  private collapse(scene:Object3D,part:LivePart,dest:Vector3){
    const group=new Group();
    const src=part.obj.position.clone(), size=part.obj.scale.clone();
    group.quaternion.copy(part.obj.quaternion);
    for(const mesh of part.solids){
      if(Array.isArray(mesh.material)||!mesh.visible||mesh instanceof InstancedMesh&&!mesh.count)continue;
      const copy=mesh.clone(false);
      copy.geometry=mesh.geometry.clone();
      copy.material=mesh.material.clone();
      copy.userData={};
      copy.raycast=()=>{};
      this.departing.push(copy);
      group.add(copy);
    }
    if(!group.children.length)return;
    scene.add(group);
    const origin=part.obj.userData.navAnchor;
    this.updates.push(u=>{
      const t=Math.min(1,u/.82);
      group.position.lerpVectors(src,dest,t);
      group.scale.copy(size).multiplyScalar(1-t);
      if(origin)group.position.set(...(origin as [number,number,number])).multiplyScalar(1-group.scale.x);
      group.visible=t<1;
    });
  }
  private reason="";
  private phase:"fit"|"restore"="fit";
  constructor(public cam:PerspectiveCamera,public ctl:Orbit){}
  begin(scene:Object3D,layout:ExplorerLayout,level:number,key:string,focus?:Box3,reset=false){
    const {cam,ctl}=this;
    this.clearDepartures();
    const initial=this.level<0;
    const old=this.parts;
    const reversing=this.active&&level===this.fromLevel;
    const remaining=reversing?Math.max(.08,this.progress):1;
    const previous=this.level;
    const restore=explorerViewCamera.restore;
    explorerViewCamera.restore=null;
    this.fromLevel=previous;this.level=level;this.key=key;
    this.phase=restore?"restore":"fit";this.reason=key;
    this.manual=false;
    this.start=pose(cam,ctl.target);
    navDiagnosticsStore.recordCamera(restore?"restore_before":"fit_before",captureCameraPose(cam,ctl),key,true);
    this.bounds.set(layout.sceneBounds.min,layout.sceneBounds.max);
    if(focus)this.bounds.copy(focus);
    const fitBox=focus??this.bounds;
    const dest=fitBox.getCenter(new Vector3());
    const copy=cam.clone();
    frameSubjectPerspective(copy,cam.aspect,dest,aabbCorners(fitBox.min,fitBox.max),0.84);
    if(restore){
      copy.fov=restore.fov??copy.fov;copy.updateProjectionMatrix();copy.position.fromArray(restore.position);dest.fromArray(restore.target);copy.lookAt(dest);
    }else if(level===3){
      const size=fitBox.getSize(new Vector3());
      const fill=0.68;
      const distance=Math.max(size.x/cam.aspect,size.y)/(2*fill*Math.tan(copy.getEffectiveFOV()*Math.PI/360));
      copy.position.copy(dest).addScaledVector(new Vector3(0,0,1),distance);
      copy.lookAt(dest);
    }else if(!initial&&!reset){
      // Preserve the orbit unless the operation would be edge-on.
      const back=cam.position.clone().sub(ctl.target).normalize();
      if(level===4&&Math.abs(back.z)<0.45)back.z=back.z<0?-0.62:0.62;
      back.normalize();
      const right=new Vector3().crossVectors(cam.up,back).normalize(),up=new Vector3().crossVectors(back,right);
      const slope=Math.tan(copy.getEffectiveFOV()*Math.PI/360)*0.84;
      let dist=1;
      for(const p of aabbCorners(fitBox.min,fitBox.max)){
        p.sub(dest);
        dist=Math.max(dist,p.dot(back)+Math.max(.15,Math.max(Math.abs(p.dot(right))/cam.aspect,Math.abs(p.dot(up)))/slope));
      }
      copy.position.copy(dest).addScaledVector(back,dist);copy.lookAt(dest);
    }
    copy.updateMatrixWorld();
    this.end=pose(copy,dest);
    this.fitQ=restore?.qFit??Math.max(.2,Math.min(1,footprint(copy,this.bounds)));
    this.ms=restore||initial||matchMedia("(prefers-reduced-motion: reduce)").matches?0:navigation.duration*remaining;
    this.t0=performance.now();this.active=true;this.progress=0;
    this.updates=[];
    this.parts=new Map();
    const routes:Object3D[]=[], dots:InstancedMesh[]=[];
    const destinations=new Map<string,Object3D>();
    const block=layout.detailAnchor?new Vector3(...layout.detailAnchor):layout.focusCenter;
    scene.traverse(o=>{
      const id=o.userData.navPart as string|undefined;
      if(o.userData.navRoute)routes.push(o);
      if(o.userData.navPoints)dots.push(o as InstancedMesh);
      if(!id)return;
      const anchor=o.userData.navAnchor;
      const next=layout.picks.find(p=>p.id===id);
      const pos=next?new Vector3(...next.world):anchor?new Vector3():o.position.clone();
      if(id.startsWith("panel/")) {
        const base=o.userData.restX;
        if(base!=null)pos.x=base;
      }
      const prev=old.get(id);
      const start=prev?.pos.clone()??(next&&level===2&&!layout.detailAnchor?new Vector3(block.x,0,0):pos.clone());
      const size=prev?.scale.clone()??new Vector3().setScalar(.02);
      const solids:Mesh[]=[];
      if(id!=="sensitivity")o.traverse(child=>{
        if(child instanceof InstancedMesh||child instanceof Mesh&&child.userData.gcNav?.kind==="node")solids.push(child);
      });
      const part={obj:o,pos:start,scale:size,solids};
      this.parts.set(id,part);
      if(next)destinations.set(posKey(next.world),o);
      const src=start.clone(),s0=size.clone();
      this.updates.push(u=>{
        if(id==="sensitivity"){o.visible=u===1;return;}
        const growth=prev?u:Math.max(0,(u-.18)/.82);
        part.scale.lerpVectors(s0,unit,growth);o.scale.copy(part.scale);
        part.pos.lerpVectors(src,pos,u);o.position.copy(part.pos);
        if(anchor)o.position.set(...(anchor as [number,number,number])).multiplyScalar(1-o.scale.x);
      });
    });
    if(this.ms>0){
      for(const [id,part] of old){
        if(this.parts.has(id)||!part.solids.length)continue;
        const blockId=/^block\/(\d+)\//.exec(id)?.[1];
        const panel=blockId!=null?this.parts.get("panel/"+blockId):null;
        this.collapse(scene,part,panel?new Vector3(panel.obj.userData.restX,0,0):part.pos.clone());
      }
    }
    for(const obj of dots){
      const points=obj.userData.navPoints;
      this.updates.push(()=>{
        for(let i=0;i<points.length;i++){
          const point=points[i],p=this.parts.get("panel/"+point.layer);
          if(!p)continue;
          const array=obj.instanceMatrix.array, j=i*16;
          array[j+12]=p.pos.x;
          array[j+13]=point.position[1]*p.scale.y;
          array[j+14]=point.position[2]*p.scale.z;
        }
        obj.instanceMatrix.needsUpdate=true;
        obj.boundingSphere=null;
      });
    }
    for(const o of routes){
      const {a,b,len}=o.userData.navRoute;
      const pa=destinations.get(posKey(a))?.position;
      const pb=destinations.get(posKey(b))?.position;
      const aEnd=new Vector3(...a),bEnd=new Vector3(...b);
      const bend=new Vector3();
      const startBend=new Vector3(block.x,0,0);
      this.updates.push(u=>{
        // Both segments of a route share the same interpolated bend.
        const unfold=level===2&&previous===1;
        const x=pa??(unfold?bend.lerpVectors(startBend,aEnd,u):aEnd);
        const y=pb??(unfold?bend.lerpVectors(startBend,bEnd,u):bEnd);
        o.position.lerpVectors(x,y,.5);
        v.subVectors(y,x);
        o.scale.set(u,v.length()/len,u);
        o.quaternion.setFromUnitVectors(axis,v.normalize());
      });
    }
    this.tick(this.t0);
    if(restore)restoreView(cam,ctl,restore);
  }
  interrupt(){this.manual=true;}
  tick(now:number){
    if(!this.active)return;
    const {cam,ctl,start:a,end:b}=this;
    const t=this.progress=this.ms?Math.min(1,Math.max(0,(now-this.t0)/this.ms)):1;
    const u=t*t*(3-2*t);
    if(!this.manual){
      ctl.target.lerpVectors(a.target,b.target,u);
      cam.quaternion.slerpQuaternions(a.rotation,b.rotation,u);
      const r=a.distance*Math.pow(b.distance/a.distance,u);
      cam.position.set(0,0,r).applyQuaternion(cam.quaternion).add(ctl.target);
      cam.fov=a.fov+(b.fov-a.fov)*u;
      cam.near=.025;cam.far=Math.max(250,r*10);cam.updateProjectionMatrix();cam.updateMatrixWorld();
    }
    for(const fn of this.updates)fn(u);
    if(t===1){
      this.clearDepartures();
      this.active=false;
      this.updates=[];
      navDiagnosticsStore.recordCamera(this.phase==="fit"?"fit_after":"restore_after",captureCameraPose(cam,ctl),this.reason,true);
    }
  }
}
const unit=new Vector3(1,1,1);
