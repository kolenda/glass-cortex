import { useEffect, useRef } from "react";
import { useFrame,useThree } from "@react-three/fiber";
import { PerspectiveCamera,Vector3 } from "three";
import { explorerViewCamera } from "../scene/explorerZoom";
import { frameOrientedPerspective,vocabOverlayInsets } from "./vocabularyCamera";
import type { Point } from "./inputLayout";

export function InputNavigation({command}:{command:{serial:number;focus:Point|null}}){
  const {camera,controls,gl,size}=useThree();
  const cam=camera as PerspectiveCamera;
  const ctl=controls as {target:Vector3;update:()=>void}|null;
  const applied=useRef("");
  useEffect(()=>{
    if(!ctl)return;
    const token=[command.serial,size.width,size.height].join("/");
    if(applied.current===token)return;
    applied.current=token;
    const restore=explorerViewCamera.restore;
    explorerViewCamera.restore=null;
    const bounds=vocabOverlayInsets(gl.domElement.getBoundingClientRect(),
      document.querySelector("[data-testid=input-chrome]")?.getBoundingClientRect()??null,12);
    const target=new Vector3(...(command.focus??[0,0,.35]));
    const [w,h]=command.focus?[3.1,1.9]:[6.22,4.35];
    const corners=[-w,w].flatMap(x=>[-h,h].flatMap(y=>[0,.8].map(z=>new Vector3(x+target.x,y+target.y,z))));
    const {look}=frameOrientedPerspective(cam,bounds,target,corners,8,6,25);
    ctl.target.copy(look);
    if(restore){cam.position.fromArray(restore.position);ctl.target.fromArray(restore.target)}
    ctl.update();
  },[cam,ctl,gl,size.width,size.height,command]);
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
    return ()=>el.removeEventListener("wheel",wheel);
  },[ctl,cam,gl]);
  useFrame(()=>{
    if(ctl)explorerViewCamera.current={position:cam.position.toArray() as Point,target:ctl.target.toArray() as Point};
  });
  return null;
}
