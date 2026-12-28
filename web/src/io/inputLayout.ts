import { emptyPiece, hex, visible, type InputMap, type Piece } from "./inputMapping.ts";
import type { InputSource, Side } from "./inputSource.ts";
import type { VocabularyEntry } from "./vocabulary.ts";
import { alignment } from "./inputCompare.ts";

export const stations=["Text","Unicode","UTF-8","Pieces","Token IDs","Lookup"];
export type Pick={station:number;index:number;key:string};
export type Lane={src:InputSource;map:InputMap;pieces:Piece[];size:number;pick:Pick|null;offset:number};
export type Cell={station:number;index:number;last:number;label:string;y:number;height:number;active:boolean;selected:boolean;future:boolean;generated:boolean;side:Side;key:string};
export type Point=[number,number,number];
export type Wire={a:Point;b:Point;active:boolean;side:Side};
export const x=(s:number)=>(s-2.5)*2.12;
export const z=(s:number)=>[0,.4,.7,.7,.4,0][s];
export const panelWidth=1.48;
export const panelHeight=8.5;

export function makeLane(src:InputSource,map:InputMap,pick:Pick|null,offset:number):Lane{
  const pieces=map.pieces.concat(src.ids.slice(src.length).map(id=>emptyPiece(id,true)));
  const size=map.error?Math.max(map.bytes.length+2,pieces.length):map.bytes.length+2+pieces.length-src.length;
  const lane={src,map,pieces,size,pick:pick?.key===src.key?pick:null,offset};
  if(lane.pick&&lane.pick.index>=count(lane,lane.pick.station))lane.pick=null;
  return lane;
}
export function count(l:Lane,s:number){
  return [l.map.groups.length,l.map.scalars.length,l.map.bytes.length][s]??l.pieces.length;
}
// Row 0 is BOS, row 1 is reserved for the synthetic space. Row 2 starts the user's bytes.
export function rows(l:Lane,s:number,i:number):[number,number]{
  const m=l.map;
  if(s<2){
    const c=(s?m.scalars:m.groups)[i];
    return [c.start+2,c.end+2];
  }
  if(s===2)return [i+2,i+3];
  if(!i||m.error)return [i,i+1];
  const t=l.pieces[i];
  if(t.generated){
    const r=m.bytes.length+2+i-l.src.length;
    return [r,r+1];
  }
  return [t.prefix?1:t.start+2,t.end+2];
}
export function related(l:Lane,s:number){
  const p=l.pick;
  if(!p||p.index>=count(l,p.station))return [];
  if(l.map.error && (s<3)!==(p.station<3))return [];
  const [a,b]=rows(l,p.station,p.index);
  const hits:number[]=[];
  for(let i=0;i<count(l,s);i++){
    const [u,v]=rows(l,s,i);
    if(u<b&&v>a)hits.push(i);
  }
  return hits;
}
export function label(l:Lane,s:number,i:number,vocab:VocabularyEntry[]|null){
  const m=l.map;
  if(s===0)return visible(m.groups[i].text);
  if(s===1)return "U+"+hex(m.scalars[i].text.codePointAt(0)!,4);
  if(s===2)return hex(m.bytes[i]);
  const t=l.pieces[i],v=vocab?.[t.id];
  if(s===3)return i===0?"BOS":v?.tokenClass==="byte"?"0x"+hex(t.id-3):v?.display??"—";
  if(s===4)return (t.generated?"k"+(i-l.src.length+1):"p"+i)+" · "+t.id;
  return "E["+t.id+"]";
}
export const pageSize=(dual:boolean)=>dual?6:11;
export function layout(lanes:Lane[],detail:boolean,vocab:VocabularyEntry[]|null){
  const columns:Cell[][]=stations.map(()=>[]),wires:Wire[]=[];
  const dual=lanes.length===2,limit=pageSize(dual);
  const aligned=dual&&!detail&&lanes.every(l=>!l.map.error)?alignment(lanes[0].map,lanes[1].map):null;
  const extent=Math.max(0,...lanes.map(l=>l.map.bytes.length))+2+Math.max(0,...lanes.map(l=>l.pieces.length-l.src.length));
  for(const [k,l] of lanes.entries()){
    const top=3.45-k*3.86, height=dual?3.55:7.32;
    const start=detail?Math.min(l.offset,Math.max(0,l.size-limit)):0;
    // Insert visual space before the common suffix. Addresses remain local to each side.
    const gap=aligned?aligned[l.src.side].end+2:Infinity;
    const pad=aligned?Math.max(...lanes.map(v=>v.map.bytes.length))-l.map.bytes.length:0;
    const end=detail?Math.min(start+limit,l.size):aligned?extent:l.size;
    const boundary=l.map.error?l.src.length:l.map.bytes.length+pad+2;
    const budget=dual?6:12;
    const stride=detail?1:Math.max(1,Math.ceil((end-2)/(end>boundary?budget-1:budget)));
    // Never combine committed generation and prompt bytes into the same group.
    const bucket=(r:number)=>{
      if(detail)return r-start;
      if(r<2)return r;
      if(r<boundary)return 2+Math.floor((r-2)/stride);
      return 2+Math.ceil((boundary-2)/stride)+Math.floor((r-boundary)/stride);
    };
    const step=height/(bucket(end-1)+1);
    const cellAt:Map<number,Cell>[]=[];
    const selected=l.pick&&l.pick.index<count(l,l.pick.station)?rows(l,l.pick.station,l.pick.index):null;
    for(let s=0;s<6;s++){
      const byRow=new Map<number,Cell>(), byBucket=new Map<number,Cell>();
      cellAt.push(byRow);
      const hits=new Set(related(l,s));
      function add(i:number,lo:number,hi:number,name:string){
        if(lo>=gap)lo+=pad;
        if(hi>gap)hi+=pad;
        if(hi<=start||lo>=end)return;
        const first=bucket(Math.max(start,lo));
        const last=bucket(Math.min(end,hi)-1);
        let cell=stride>1?byBucket.get(first):undefined;
        if(!cell){
          const slots=stride>1?1:last-first+1;
          cell={station:s,index:i,last:i,label:(lo<start?"‹":"")+name+(hi>end?"›":""),y:top-step*(first+slots/2),
            height:step*slots,active:false,selected:false,future:s>=3&&i>l.src.p,generated:s>=3&&i>=l.src.length,side:l.src.side,key:l.src.key};
          byBucket.set(first,cell);columns[s].push(cell);
        }else{
          cell.last=i;
          const short=i-cell.index<=2;
          cell.label=short&&s===0?visible(l.map.groups.slice(cell.index,i+1).map(g=>g.text).join("")):
            short&&s===2?Array.from(l.map.bytes.slice(cell.index,i+1),v=>hex(v)).join(" "):
            ["g","c","b","p","p","p"][s]+cell.index+"–"+i;
        }
        cell.active ||= i===-1?!!selected&&selected[0]===1&&(!l.map.error):hits.has(i);
        cell.selected ||= l.pick?.station===s&&l.pick.index===i;
        for(let r=Math.max(start,lo);r<Math.min(end,hi);r++)if(r<gap||r>=gap+pad)byRow.set(r,cell);
      }
      if(s===2&&!l.map.error&&l.map.bytes.length)add(-1,1,2,"+20");
      for(let i=0;i<count(l,s);i++){
        const [lo,hi]=rows(l,s,i);
        if(hi>start&&lo<end)add(i,lo,hi,label(l,s,i,vocab));
      }
    }
    for(let s=0;s<5;s++){
      if(s===2&&l.map.error)continue;
      let previous:Wire|undefined;
      for(let r=start;r<end;r++){
        const a=cellAt[s].get(r),b=cellAt[s+1].get(r);
        if(!a||!b||s===2&&b.index>=l.src.length)continue;
        const local=r>=gap?r-pad:r;
        const active=!!selected&&local>=selected[0]&&local<selected[1]&&a.active&&b.active;
        if(previous&&previous.a[1]===a.y&&previous.b[1]===b.y){previous.active ||= active;continue}
        previous={a:[x(s)+panelWidth/2,a.y,z(s)+.05],b:[x(s+1)-panelWidth/2,b.y,z(s+1)+.05],active,side:l.src.side};
        wires.push(previous);
      }
    }
  }
  return {columns,wires};
}
