import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import create from "../../../public/wasm/glass-cortex.js";
import { mapPrompt } from "./inputMapping.ts";
import { alignment,pairedPosition } from "./inputCompare.ts";
import { inputSource } from "./inputSource.ts";
import { layout,makeLane,related } from "./inputLayout.ts";
import { parseVocabulary } from "./vocabulary.ts";

const wasm=await create(),args=[];
let vocab;
for(const name of ["stories260K","tok512"]){
  const bytes=readFileSync(new URL("../../../public/models/stories260K/"+name+".bin",import.meta.url));
  const ptr=wasm._malloc(bytes.length);
  wasm.HEAPU8.set(bytes,ptr);
  args.push(ptr,bytes.length);
  if(name==="tok512")vocab=parseVocabulary(Uint8Array.from(bytes).buffer);
}
assert.equal(wasm.initEngine(...args),"");
wasm._free(args[0]);wasm._free(args[2]);
function run(text,expected){
  const session=wasm.openSession(text),a=session.ids;
  try{
    assert.equal(session.error,"");
    const ids=a.size?Array.from({length:a.size()},(_,i)=>a.get(i)):Array.from(a);
    if(expected)assert.deepEqual(ids,expected);
    const before=wasm.forwardCount();
    const m=mapPrompt(text,ids,vocab);
    assert.equal(wasm.forwardCount(),before);
    return m;
  }finally{a.delete?.();if(!session.error)wasm.closeSession(session.sessionId)}
}
const dog=[1,291,400,428,352,379,419],cat=[1,291,280,294,352,379,419];
function lane(text,station,index,tail=[],offset=0){
  const m=run(text),ids=m.pieces.map(t=>t.id);
  return makeLane({ids:ids.concat(tail),side:"A",p:ids.length-1,key:"a",text,length:ids.length},m,{key:"a",station,index},offset);
}
test("selection paths stop at the original interval",()=>{
  assert.deepEqual(related(lane("ł😀",0,1),4),[4,5,6,7]);
  assert.deepEqual(related(lane("ł😀",2,3),4),[5]);
  assert.deepEqual(related(lane("ł😀",4,1),0),[]);
  assert.deepEqual(related(lane("The dog runs",4,1),2),[0,1,2]);
  const generated=lane("The dog runs",4,7,[419,419]);
  assert.deepEqual(related(generated,2),[]);
  assert.deepEqual(related(generated,5),[7]);
  const g=layout([generated],false,vocab);
  assert.ok(g.columns[4].some(c=>c.generated&&c.future));
  const odd=layout([lane("abc",4,4,Array(15).fill(419))],false,vocab);
  assert.ok(odd.columns[4].some(c=>c.generated&&c.index===run("abc").pieces.length));
});
test("windowed layout retains BOS, prefix and last occurrence",()=>{
  const a=lane("x".repeat(510),4,511,[],501);
  const overview=layout([a],false,vocab);
  assert.ok(overview.columns.every(col=>col.length<=14));
  assert.equal(overview.columns[4][0].last,0);
  assert.equal(overview.columns[4][1].last,1);
  assert.equal(layout([a],true,vocab).columns[5].at(-1).index,511);
  const b=lane("The dog runs",4,6);
  const c=lane("The big dog runs",4,2);
  c.src.side="B";
  const both=layout([b,c],false,vocab);
  const end=both.columns[2].filter(v=>v.last===b.map.bytes.length-1&&v.side==="A"||v.last===c.map.bytes.length-1&&v.side==="B");
  assert.equal(end.length,2);
  assert.ok(Math.abs(end[0].y-end[1].y-3.86)<1e-6);
});
test("Stories260K session IDs, payloads and exact inverse coverage",()=>{
  for(const [text,ids] of [
    ["The dog runs",dog],["The cat runs",cat],["",[1]],[" ",[1,410,410]],
    ["Zażółć gęślą jaźń",[1,410,469,412,200,191,198,182,200,133,199,138,298,199,156,200,158,421,199,136,410,449,412,200,189,200,135]],
    ["ł😀",[1,410,200,133,243,162,155,131]],["e\u0301",[1,344,207,132]],["é",[1,410,485]],
    ["👩‍💻",[1,410,243,162,148,172,229,131,144,243,162,149,190]],
    ["  a  \n\t",[1,410,410,261,410,410,13,12]],["a\r\nb"],["�"],
    ["<s></s><unk><0x41>",[1,410,504,419,505,504,492,419,505,504,379,433,505,504,477,444,484,475,505]],
    ["x".repeat(510),[1,410,...Array(510).fill(444)]],[" the".repeat(150),[1,410,...Array(150).fill(265)]]]){
    const m=run(text,ids);
    assert.equal(m.error,"",text);
    assert.deepEqual([...m.bytes],[...Buffer.from(text)]);
    assert.equal(m.pieces.filter(t=>t.prefix).length,text?1:0);
    for(let i=0;i<m.bytes.length;i++){
      const hits=m.pieces.filter(t=>t.start<=i&&i<t.end);
      assert.equal(hits.length,1);
      assert.equal(hits[0],m.pieces[m.byteToToken[i]]);
    }
  }
  const bad=wasm.openSession("x".repeat(511));
  bad.ids.delete?.();assert.match(bad.error,/512/);
  assert.equal(wasm.liveSessionCount(),0);
});
test("grapheme, scalar and byte offsets are independent",()=>{
  const m=run("ł😀");
  assert.deepEqual(m.groups[1],{u:1,text:"😀",start:2,end:6});
  assert.deepEqual(m.byteToToken,[2,3,4,5,6,7]);
  assert.equal(run("e\u0301").groups.length,1);
  assert.equal(run("👩‍💻").scalars.length,3);
  assert.equal(mapPrompt("e\u0301",[1,344,207,132],vocab,false).groups.length,2);
});
test("no partial reconstruction on broken inputs",()=>{
  assert.match(run("a\0b",[1,261]).error,/NUL/);
  for(const [text,ids,v] of [["\ud800",[1]],["\udc00",[1]],["a",[261]],["a",[1,2]],["a",[1]],["a",[1,261,410]],["a",[1,261],null],["a",[1,261],vocab.map(e=>e.id===261?{...e,bytes:new Uint8Array([33])}:e)]]){
    const m=mapPrompt(text,ids,v===undefined?vocab:v);
    assert.ok(m.error);assert.deepEqual(m.byteToToken,[]);
  }
});
test("categorical alignment preserves shifted suffix and occurrence",()=>{
  const a=run("The dog runs"),b=run("The cat runs"),c=run("The big dog runs");
  assert.deepEqual(a.pieces.slice(1).map(t=>[t.start,t.end]),[[0,3],[3,6],[6,7],[7,9],[9,11],[11,12]]);
  assert.equal(pairedPosition(a,b,2),null);assert.equal(pairedPosition(a,b,6),6);
  assert.equal(pairedPosition(a,c,6),c.pieces.length-1);
  const gap=alignment(a,c).A;assert.equal(gap.start,gap.end);
});
test("guard session, node, side and run independently of drafts",()=>{
  const ref={kind:"compare",side:"A",model:"stories260K",schemaVersion:2,runId:1,sessionId:3,p:1};
  const accepted={runId:1,sessions:{A:3},A:"a",ids:{A:[1,261]}};
  assert.equal(inputSource("A",ref,accepted,{},1).text,"a");
  for(const bad of [{side:"B"},{runId:2},{sessionId:4},{schemaVersion:3}])assert.equal(inputSource("A",{...ref,...bad},accepted,{},1),null);
  const gen={...ref,kind:"generate",branchId:"b",nodeId:"n1"};
  const timeline={runId:1,activeConfig:{promptA:"b"},sides:{A:{branchId:"b",promptLength:1,chips:[1,410].map((tokenId,i)=>({tokenId,position:i,address:{...gen,nodeId:"n"+i}}))}}};
  assert.equal(inputSource("A",gen,accepted,timeline,1).text,"b");
  assert.equal(inputSource("A",{...gen,nodeId:"old"},accepted,timeline,1),null);
});
