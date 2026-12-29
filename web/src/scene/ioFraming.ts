import type {Camera,Vector3} from "three";
import type {ViewportInsets} from "../io/vocabularyCamera";

// Fraction of the limiting usable viewport dimension, independent of preview LOD.
export const IO_FREE_FILL=.5;
// Full-scene reference, retained across station focus and custom orbit.
export const fittedFill=new WeakMap<Camera,number>();
const frames=new WeakMap<Camera,{points:Vector3[];insets:()=>ViewportInsets}>();
export function ioBounds(camera:Camera,points:Vector3[],insets:()=>ViewportInsets){
  frames.set(camera,{points,insets});
}
export function ioFill(camera:Camera){
  const frame=frames.get(camera);
  if(!frame)return Infinity;
  const {width,height,left,right,top,bottom}=frame.insets();
  let x0=Infinity,y0=Infinity,x1=-Infinity,y1=-Infinity;
  for(const p of frame.points){
    const v=p.clone().applyMatrix4(camera.matrixWorldInverse);
    if(v.z>=0)return Infinity;
    v.applyMatrix4(camera.projectionMatrix);
    x0=Math.min(x0,v.x);x1=Math.max(x1,v.x);
    y0=Math.min(y0,v.y);y1=Math.max(y1,v.y);
  }
  return Math.max((x1-x0)*width/(2*Math.max(1,width-left-right)),(y1-y0)*height/(2*Math.max(1,height-top-bottom)));
}
