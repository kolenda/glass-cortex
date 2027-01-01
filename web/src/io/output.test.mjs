import test from "node:test";
import assert from "node:assert/strict";
import { build } from "esbuild";
import { fakeSnap } from "../inspection/snapshotFixture.mjs";
import { rankingFromSnapshot } from "./ranking.ts";

const bundle=await build({entryPoints:["src/io/output.ts"],bundle:true,format:"esm",write:false});
const {outputSide,outputData,traceOperator,formatSignedTotal}=await import("data:text/javascript;base64,"+Buffer.from(bundle.outputFiles[0].contents).toString("base64"));
test("operator is part of the address at the same captured vocabulary index",()=>{
  assert.equal(traceOperator("output/final_rms",18),"finalRms");
  assert.equal(traceOperator("output/projection",19),"projection");
  assert.equal(traceOperator("output/logits",19),"logit");
  assert.equal(traceOperator("output/softmax",19),"probability");
  assert.equal(traceOperator("output/prediction",19),"probability");
});
const snap=fakeSnap(3,6);
const g=new Float32Array(64).fill(1);
const matrix=Float32Array.from({length:512*64},(_,i)=>(i%127-63)/128);
const x=Float32Array.from({length:64},(_,j)=>j%2?-1:2);
snap.values.set(x,snap.descriptors[90].offsetFloats);
const rank=rankingFromSnapshot(snap);
for(const i of [0,269,511])for(const j of [0,63]){
  test("projection row "+i+" dimension "+j,()=>{
    const s=outputSide(snap,rank,matrix,g,i,j);
    assert.equal(s.dot.series.w[j],matrix[i*64+j]);
    assert.equal(s.prefixes.length,65);
    assert.equal(s.prefixes[0],0);
    for(let k=0;k<64;k++){
      assert.equal(s.terms[k],Math.fround(matrix[i*64+k]*x[k]));
      assert.equal(s.prefixes[k+1],Math.fround(s.prefixes[k]+s.terms[k]));
    }
    assert.equal(s.dot.reconstructed,s.prefixes[64]);
    assert.equal(s.rms.epsilon,Math.fround(1e-5));
  });
}
test("missing and mismatched operands never produce a zero delta",()=>{
  for(const args of [[null,rank,matrix,g],[snap,rank,matrix,null],[snap,null,matrix,g],[snap,rank,matrix.slice(64),g]]){
    assert.equal(outputSide(...args,269,38),null);
  }
  const a=outputSide(snap,rank,matrix,g,269,38);
  assert.equal(outputData(a,null,"diff",true).terms,null);
  assert.equal(outputData(a,a,"diff",false).z,undefined);
  assert.equal(outputData(a,a,"diff",true).z,0);
  assert.ok(outputData(a,null,"A",false).negative<0);
  assert.ok(outputData(a,null,"A",false).positive>0);
});

test("signed totals distinguish positive, negative, zero and unavailable",()=>{
  assert.equal(formatSignedTotal(1.23456), "+ 1.2346");
  assert.equal(formatSignedTotal(-1.23456), "-1.2346");
  assert.equal(formatSignedTotal(0), "0");
  assert.equal(formatSignedTotal(undefined), "N/A");
});
