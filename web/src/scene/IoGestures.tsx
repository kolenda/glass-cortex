import {ioFill,IO_FREE_FILL} from "./ioFraming";
import {explorerViewCamera} from "./explorerZoom";
import {vocabUserOrbit} from "../io/vocabularyCamera";
import {useEffect,useRef} from "react";
import {useThree} from "@react-three/fiber";
import {Raycaster,Vector2,Vector3} from "three";
import {navigation} from "./navigationModel";
import {wheelDyPx,zoomK} from "./semanticZoom";

export function IoGestures({up,context,expand}:{up:()=>void;context:string;expand?:()=>void}){
  const {gl,camera,controls,scene}=useThree();
  const latest=useRef({up,expand});latest.current={up,expand};
  useEffect(()=>{
    if(!controls)return;
    const target=(controls as unknown as {target:Vector3}).target;
    const canvas=gl.domElement,host=canvas.parentElement!;
    let initial=0,amount=0,last=0,sign=0,locked=false;
    let before=explorerViewCamera.current;
    const limits=controls as unknown as {minDistance:number;maxDistance:number};
    if(location.search.includes("gcProbe=1"))Object.assign(window,{__gcIoFill:()=>ioFill(camera)});
    const ray=new Raycaster();
    function hit(e:MouseEvent){
      const r=canvas.getBoundingClientRect();
      ray.setFromCamera(new Vector2(2*(e.clientX-r.left)/r.width-1,1-2*(e.clientY-r.top)/r.height),camera);
      return ray.intersectObjects(scene.children,true).some(i=>i.object.visible);
    }
    function wheel(e:WheelEvent){
      if(e.target!==canvas)return;
      const dy=wheelDyPx(e.deltaY,e.deltaMode,canvas.clientHeight);
      if(!dy)return;
      const now=performance.now(),dir=Math.sign(dy);
      if(now-last>180||dir!==sign){amount=0;locked=false;before=explorerViewCamera.current}
      sign=dir;last=now;
      const distance=camera.position.distanceTo(target);
      if(!initial)initial=distance;
      e.preventDefault();e.stopPropagation();
      const fill=ioFill(camera);
      const next=Math.max(limits.minDistance,Math.min(limits.maxDistance,distance*zoomK(dy*navigation.speed)));
      const move=(d:number)=>{
        camera.position.sub(target).setLength(d).add(target);
        camera.updateMatrixWorld();
      };
      move(next);
      // Land exactly on the free framing boundary, even with a large wheel step.
      if(dy>0&&navigation.mode!=="Manual"&&fill>IO_FREE_FILL+.0001&&ioFill(camera)<IO_FREE_FILL){
        let lo=distance,hi=next;
        for(let i=0;i<14;i++){
          const mid=(lo+hi)/2;move(mid);
          if(ioFill(camera)>IO_FREE_FILL)lo=mid;else hi=mid;
        }
        move(hi);amount=0;vocabUserOrbit.active=true;return;
      }
      vocabUserOrbit.active=true;
      if(locked||navigation.mode==="Manual")return;
      amount+=Math.abs(dy)*.0016*navigation.speed;
      if(amount<.12)return;

      const exit=dy>0&&fill<=IO_FREE_FILL+.0001;
      const enter=dy<0&&navigation.mode==="Semantic"&&latest.current.expand&&next<initial*.66&&hit(e);
      if(!exit&&!enter)return;
      locked=true;
      if(before)explorerViewCamera.current=before;
      if(exit)latest.current.up();else latest.current.expand?.();
    }
    function double(e:MouseEvent){
      if(e.target===canvas&&!hit(e)){e.stopPropagation();latest.current.up()}
    }
    host.addEventListener("wheel",wheel,{passive:false,capture:true});
    host.addEventListener("dblclick",double,true);
    return ()=>{host.removeEventListener("wheel",wheel,true);host.removeEventListener("dblclick",double,true)};
  },[gl,camera,controls,scene,context]);
  return null;
}
