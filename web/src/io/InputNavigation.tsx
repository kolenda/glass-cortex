import {ioBounds} from "../scene/ioFraming";
import { useEffect, useRef } from "react";
import { useFrame,useThree } from "@react-three/fiber";
import { PerspectiveCamera,Vector3 } from "three";
import { captureView, restoreView, explorerViewCamera } from "../scene/explorerZoom";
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
    ioBounds(cam,[-6.22,6.22].flatMap(x=>[-4.35,4.35].flatMap(y=>[0,.8].map(z=>new Vector3(x,y,z)))),()=>bounds);
    const {look}=frameOrientedPerspective(cam,bounds,target,corners,8,6,25);
    ctl.target.copy(look);
    if(restore)restoreView(cam,ctl,restore);else ctl.update();
  },[cam,ctl,gl,size.width,size.height,command]);

  useFrame(()=>{
    if(ctl)explorerViewCamera.current=captureView(cam,ctl,"InputNavigation");
  });
  return null;
}
