import { useEffect,useMemo,useLayoutEffect,useRef } from "react";
import { CanvasTexture,Color,InstancedMesh,Matrix4,SRGBColorSpace } from "three";
import { GlassPlate } from "./EmbeddingLookup3D";
import { InputNavigation } from "./InputNavigation";
import { panelHeight,panelWidth,stations,x,z,type Cell,type Point,type Wire } from "./inputLayout";

export type InputSceneProps={
  columns:Cell[][];wires:Wire[];dual:boolean;selected:boolean;
  command:{serial:number;focus:Point|null};
  choose:(cell:Cell,open:boolean)=>void;
};
const colors=["#69e7cf","#82dacf","#77c5ff","#c1a8ff","#ffcb7c","#96e2bf"];

// One reusable label atlas per station. The raycast uses the same local coordinates as the atlas.
function Station({cells,s,dual,choose,selected}:{cells:Cell[];s:number}&Pick<InputSceneProps,"dual"|"choose"|"selected">){
  const texture=useMemo(()=>{
    const canvas=document.createElement("canvas");
    canvas.width=256;canvas.height=1472;
    const t=new CanvasTexture(canvas);t.colorSpace=SRGBColorSpace;t.anisotropy=4;
    return t;
  },[]);
  useEffect(()=>()=>texture.dispose(),[texture]);
  useLayoutEffect(()=>{
    const g=texture.image.getContext("2d") as CanvasRenderingContext2D;
    const scale=1472/panelHeight;
    g.clearRect(0,0,256,1472);
    g.textAlign="center";g.textBaseline="middle";
    g.fillStyle=colors[s];g.font="bold 38px system-ui";
    g.fillText(stations[s],128,62,245);
    for(const c of cells){
      const y=736-c.y*scale,h=Math.max(26,c.height*scale-10);
      const tint=c.generated?"#ff9fc4":c.index<0||s===3&&!c.index?"#ffcd84":colors[s];
      g.globalAlpha=c.active?1:c.future?.42:selected?.56:1;
      g.beginPath();g.roundRect(4,y-h/2,248,h,Math.min(18,h/3));
      g.fillStyle=c.active?"#203f54":"#0e2034";g.fill();
      g.strokeStyle=c.selected?"#ffffff":c.active?tint:tint+"66";
      g.lineWidth=c.selected?6:c.active?4:2;g.stroke();
      if(dual){
        g.fillStyle=c.side==="A"?"#49dcca":"#ffbd57";
        g.fillRect(7,y-14,6,28);
      }
      g.fillStyle=c.active?"#ffffff":tint;
      g.font=(c.active?"bold ":"")+Math.min(48,h*.78)+"px Consolas, monospace";
      const text=c.label.length>12?Array.from(c.label).slice(0,7).join("")+"…":c.label;
      g.fillText(text.replaceAll("␠","⎵"),128,y+1,222);
    }
    g.globalAlpha=1;
    texture.needsUpdate=true;
  },[cells,dual,s,texture,selected]);
  function hit(v:number,open:boolean){
    const y=(v-.5)*panelHeight;
    const cell=cells.find(c=>Math.abs(c.y-y)<c.height/2);
    if(cell)choose(cell,open);
  }
  return <group position={[x(s),0,z(s)]}>
    <GlassPlate width={panelWidth} height={panelHeight} position={[0,0,0]}/>
    <mesh onClick={e=>{e.stopPropagation();if(e.delta<5&&e.uv)hit(e.uv.y,false)}}
      onDoubleClick={e=>{e.stopPropagation();if(e.uv)hit(e.uv.y,true)}}>
      <planeGeometry args={[panelWidth,panelHeight]}/>
      <meshBasicMaterial map={texture} transparent depthWrite={false} toneMapped={false}/>
    </mesh>
  </group>;
}
function Links({wires,selected}:Pick<InputSceneProps,"wires"|"selected">){
  const dots=useRef<InstancedMesh>(null);
  const {positions,colors}=useMemo(()=>{
    const positions:number[]=[],colors:number[]=[];
    for(const {a,b,active,side} of wires){
      const tint=new Color(active?"#eaffff":side==="A"?"#5ce6d6":"#ffc774").multiplyScalar(active?1:selected?.1:.64);
      const point=(t:number)=>[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t*t*(3-2*t),a[2]+(b[2]-a[2])*t+.09*Math.sin(Math.PI*t)];
      for(let j=0;j<12;j++){
        positions.push(...point(j/12),...point((j+1)/12));colors.push(...tint.toArray(),...tint.toArray());
      }
    }
    return {positions:new Float32Array(positions),colors:new Float32Array(colors)};
  },[wires,selected]);
  useLayoutEffect(()=>{
    const m=dots.current;if(!m)return;
    const matrix=new Matrix4();
    let i=0;
    for(const w of wires)for(const p of [w.a,w.b]){
      const r=w.active?.055:.031;
      m.setMatrixAt(i,matrix.makeScale(r,r,r).setPosition(...p));
      m.setColorAt(i++,new Color(w.active?"#ffffff":w.side==="A"?"#65ddce":"#ffc166").multiplyScalar(selected&&!w.active?.12:1));
    }
    m.count=i;m.instanceMatrix.needsUpdate=true;if(m.instanceColor)m.instanceColor.needsUpdate=true;
  },[wires,selected]);
  return <>
    <lineSegments frustumCulled={false} raycast={()=>{}}>
      <bufferGeometry key={positions.length}>
        <bufferAttribute attach="attributes-position" args={[positions,3]}/>
        <bufferAttribute attach="attributes-color" args={[colors,3]}/>
      </bufferGeometry>
      <lineBasicMaterial vertexColors toneMapped={false}/>
    </lineSegments>
    <instancedMesh ref={dots} args={[undefined,undefined,512]} frustumCulled={false} raycast={()=>{}}>
      <sphereGeometry args={[1,8,6]}/><meshBasicMaterial toneMapped={false}/>
    </instancedMesh>
  </>;
}
export function InputScene(props:InputSceneProps){
  return <>
    <InputNavigation command={props.command}/>
    {props.columns.map((cells,s)=><Station key={s} s={s} cells={cells} dual={props.dual} choose={props.choose} selected={props.selected}/>)}
    <Links wires={props.wires} selected={props.selected}/>
  </>;
}
