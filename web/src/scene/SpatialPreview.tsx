import {memo,useEffect,useLayoutEffect,useMemo,useRef} from "react";
import {BackSide,BoxGeometry,CanvasTexture,Float32BufferAttribute,BufferGeometry,Matrix4,MeshBasicMaterial,LineBasicMaterial,type InstancedMesh} from "three";
import {useSharedHeatmap} from "../io/EmbeddingLookup3D";
import {spatialData} from "./spatialData";
import type {PreviewData} from "./IoPreview";

type Model=ReturnType<typeof spatialData>;
const cube=new BoxGeometry();
const backing=new MeshBasicMaterial({side:BackSide,color:"#071323",toneMapped:false,fog:false});
const solid=new MeshBasicMaterial({toneMapped:false,fog:false});
const fibers=new LineBasicMaterial({vertexColors:true,transparent:true,opacity:.31,depthWrite:false,toneMapped:false,fog:false});
const ignore=()=>{};

function Cells({boxes}:{boxes:Model["boxes"]}){
  const ref=useRef<InstancedMesh>(null);
  useLayoutEffect(()=>{
    const mesh=ref.current!,matrix=new Matrix4();
    boxes.forEach(({p,size,color},i)=>{
      mesh.setMatrixAt(i,matrix.makeScale(...size).setPosition(...p));
      mesh.setColorAt(i,color);
    });
    mesh.instanceMatrix.needsUpdate=true;
    if(mesh.instanceColor)mesh.instanceColor.needsUpdate=true;
    mesh.computeBoundingSphere();
  },[boxes]);
  return <instancedMesh ref={ref} args={[cube,solid,boxes.length]} raycast={ignore}/>;
}

// A single atlas and draw per solid, with eye-space offsets only for glyphs.
function Labels({tags,half}:{tags:Model["tags"];half:number[]}){
  const atlas=useMemo(()=>{
    const canvas=document.createElement("canvas");
    canvas.width=1024;canvas.height=64*Math.ceil(tags.length/2);
    const ctx=canvas.getContext("2d")!;
    ctx.textAlign="center";ctx.textBaseline="middle";ctx.font="600 42px Segoe UI";
    const positions:number[]=[],offsets:number[]=[],uv:number[]=[],indices:number[]=[];
    tags.forEach(({p,text,width,height,ink},i)=>{
      const x=i%2*512+256,y=Math.floor(i/2)*64+32;
      const w=Math.min(504,Math.ceil(ctx.measureText(text).width)+18);
      ctx.fillStyle="#051523cf";ctx.fillRect(x-w/2,y-29,w,58);
      ctx.fillStyle=ink;ctx.fillText(text,x,y-1,w-12);
      const h=height*half[1],span=Math.min(width*half[0],h*w/60);
      for(const [a,b] of [[-1,-1],[1,-1],[1,1],[-1,1]]){
        positions.push(...p);offsets.push(a*span/2,b*h/2);
        uv.push((x+a*w/2)/canvas.width,1-(y-b*30)/canvas.height);
      }
      const j=i*4;indices.push(j,j+1,j+2,j,j+2,j+3);
    });
    const geometry=new BufferGeometry();
    geometry.setAttribute("position",new Float32BufferAttribute(positions,3));
    geometry.setAttribute("offset",new Float32BufferAttribute(offsets,2));
    geometry.setAttribute("uv",new Float32BufferAttribute(uv,2));geometry.setIndex(indices);
    const texture=new CanvasTexture(canvas);
    return {geometry,texture,uniforms:{atlas:{value:texture}}};
  },[tags,half]);
  useEffect(()=>()=>{atlas.geometry.dispose();atlas.texture.dispose()},[atlas]);
  return <mesh geometry={atlas.geometry} renderOrder={4} raycast={ignore}>
    <shaderMaterial transparent depthWrite={false} depthTest={false} uniforms={atlas.uniforms}
      vertexShader={`attribute vec2 offset; varying vec2 v;
        void main(){v=uv;vec4 p=modelViewMatrix*vec4(position,1.);
        p.xy+=offset;gl_Position=projectionMatrix*p;}`}
      fragmentShader={`uniform sampler2D atlas;varying vec2 v;
        void main(){gl_FragColor=texture2D(atlas,v);}`}/>
  </mesh>;
}
function Weights({data,rows}:{data:PreviewData;rows:number[]}){
  const heat=useSharedHeatmap(data.matrix,"overview",rows[0]??null,data.j,1.32723,rows[1],rows[1]);
  return heat?<mesh position={[-.44,0,-.54]} material={heat} raycast={ignore}><planeGeometry args={[.87,1.6]}/></mesh>:null;
}
export const SpatialPreview=memo(function SpatialPreview({id,data,half}:{id:string;data:PreviewData;half:number[]}){
  const m=useMemo(()=>spatialData(id,data),[id,data]);
  return <group name={"spatial/"+id} scale={[half[0],half[1],half[2]]}>
    <mesh geometry={cube} material={backing} scale={1.985} raycast={ignore}/>
    {m.boxes.length>0&&<Cells boxes={m.boxes}/>}
    {m.lines.length>0&&<lineSegments material={fibers} raycast={ignore}>
      <bufferGeometry key={m.lines.length}>
        <float32BufferAttribute attach="attributes-position" args={[m.lines,3]}/>
        <float32BufferAttribute attach="attributes-color" args={[m.colors,3]}/>
      </bufferGeometry>
    </lineSegments>}
    {id==="embedding/table"&&<Weights data={data} rows={m.rows}/>}
    {m.tags.length>0&&<Labels tags={m.tags} half={half}/>}
  </group>
});
