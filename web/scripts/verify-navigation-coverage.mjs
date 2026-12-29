/**
 * GC.3.4B coverage matrix — reports PASS/FAIL/UNSUPPORTED/NOT TESTED.
 */
import { chromium } from "playwright";
import { mkdirSync, writeFileSync } from "fs";
import { join } from "path";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const outDir = join(process.cwd(), "..", ".gc");

import assert from "node:assert/strict";
import {buildModelGraph} from "../src/inspection/modelGraph.ts";

const browser=await chromium.launch({args:["--enable-webgl","--ignore-gpu-blocklist"]});
const page=await browser.newPage({viewport:{width:1366,height:768},deviceScaleFactor:1});
page.on("pageerror",err=>console.error(err));
const rows=[],events=[],matrixEntries=[];
const errors=[];page.on("pageerror",e=>errors.push(e.message));
async function collect(){
  const batch=await page.evaluate(()=>{
    const r=window.__gcNavDiagnostics;
    r.stopRecording();
    const events=JSON.parse(r.exportJson()).events;
    r.startRecording();
    return events.filter(e=>e.kind==="decision");
  });
  events.push(...batch);
}
const probe=()=>page.evaluate(()=>window.__gcNav);
const tick=()=>page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r()))));
async function settled(level,owner){
  await page.waitForFunction(([l,id])=>{
    const n=window.__gcNav,d=window.__gcExplorerDetail;
    if(!n||n.level!==l||n.pending||n.transition)return false;
    if(!id)return !d;
    const inspector=document.querySelector('[data-testid="address"]');
    const mode=l===3?"matrix":"operation";
    return d?.mode===mode&&d.ownerId===id&&n.instances>0&&n.inFrame&&n.owner===id&&n.selected===id&&
      inspector?.dataset.owner===id&&inspector.dataset.mode===mode&&
      (l!==4||Number.isFinite(parseFloat(document.querySelector('[data-testid="nav-result"]')?.textContent)));
  },[level,owner],{timeout:10000});
}
async function explicitMatrix(id){
  const before=await probe();
  assert.equal(before.level,1);
  assert.equal(before.selected,id);
  await page.getByTestId("explorer-lod-3").click();
  await settled(3,id);
  matrixEntries.push((await probe()).owner);
}
async function point(id){
  const n=await probe(),p=n.subjects.find(x=>x.id===id);
  assert(p,"missing "+id);
  const {sx:x,sy:y}=p;
  const inside=await page.evaluate(([x,y])=>document.elementFromPoint(x,y)?.tagName==="CANVAS",[x,y]);
  assert(inside,JSON.stringify(p));
  return [x,y];
}
async function dbl(id){await page.mouse.dblclick(...await point(id));}
async function parent(l,owner){
  const b=await page.locator("canvas").boundingBox();
  // Focus can leave the left edge of the canvas outside the viewport.
  const x=Math.max(0,b.x)+7,y=Math.max(0,b.y)+7;
  assert(await page.evaluate(([x,y])=>document.elementFromPoint(x,y)?.tagName==="CANVAS",[x,y]));
  await page.mouse.dblclick(x,y);
  await settled(l,owner);
}
async function wheel(id,delta,target,limit){
  for(let i=1;i<=limit;i++){
    if(id)await page.mouse.move(...await point(id));
    await page.mouse.wheel(0,delta);
    await tick();
    const n=await probe();
    assert(n.q<=4&&n.distance>=.49);
    if(n.level===target)return i;
  }
  throw Error("wheel "+id+" to "+target);
}
async function mode(m){
  await page.keyboard.press("F2");
  await page.locator("select").filter({has:page.locator('option',{hasText:"Hybrid"})}).first().selectOption({label:m});
  await page.keyboard.press("F2");
  await page.waitForFunction(m=>window.__gcNav.mode===m,m);
}
const graph=buildModelGraph();
const stages=[8,7,11,12,13,2,3,4,5,9,10,14,16,15,0,1,6,17];
const globals=["embedding/table","output/projection","output/logits","output/final_rms","output/softmax","output/prediction"];
const ids=[...stages.map(i=>"block/0/"+i),...globals];
try{
  await page.goto(base+"/?gcProbe=1",{waitUntil:"domcontentloaded"});
  await page.click("text=Explorer");
  await page.click("button.primary",{timeout:120000});
  await page.waitForFunction(()=>window.__gcLast?.ok&&window.__gcNavDiagnostics?.startRecording,null,{timeout:180000});
  await page.getByTestId("explorer-lod-1").click();
  await settled(1);
  assert.equal((await probe()).mode,"Hybrid");
  await dbl("panel/0");await settled(2);
  assert.equal((await probe()).layer,0);
  await page.evaluate(()=>window.__gcNavDiagnostics.startRecording());
  await page.emulateMedia({reducedMotion:"reduce"});
  for(const id of ids){
    const l=id.startsWith("block/")?2:1;
    if(id===globals[0])await parent(1);
    const label=graph.nodes.find(n=>n.id===id).label;
    const row={id,label};rows.push(row);
    const xy=await point(id);
    await page.mouse.move(...xy);await tick();
    assert.equal((await probe()).hover,id);
    assert((await page.locator(".nav-tooltip:visible").innerText()).includes(label));row.hover=true;
    await page.mouse.click(...xy);await tick();
    assert.equal((await probe()).selected,id);
    assert.equal(await page.locator(".gc-component-inspector h3").first().innerText(),label);row.click=true;

    if(l===1){
      const chrome=page.getByTestId((id==="embedding/table"?"embedding":id==="output/projection"||id==="output/final_rms"?"output":"distribution")+"-chrome");
      await dbl(id);await chrome.waitFor();
      await page.keyboard.press("Alt+ArrowLeft");await chrome.waitFor({state:"hidden"});await settled(1);
      await explicitMatrix(id);
      const canvasBox=await page.locator("canvas").boundingBox();
      assert(canvasBox,"missing canvas for matrix wheel-out");
      await page.mouse.move(canvasBox.x+canvasBox.width/2,canvasBox.y+canvasBox.height/2);
    }else await dbl(id);
    await settled(3,id);row.double=true;
    const d=await page.evaluate(()=>window.__gcExplorerDetail);
    row.source=d.matrixSource;
    assert.equal(d.matrixSource,[2,3,4,10,13,14,16].includes(d.tensor.stage)||globals.slice(0,2).includes(id)?"weight":"activation");
    if(id!=="embedding/table"){
      await dbl("matrix-center");await settled(4,id);row.operation=true;
      await parent(3,id);
    }
    await parent(l);
    await collect();console.log("double",id);
  }
  await mode("Semantic");
  for(const row of rows.slice().reverse()){
    const l=row.id.startsWith("block/")?2:1;
    if(l===2&&(await probe()).level===1){await dbl("panel/0");await settled(2);}
    if(l===1){
      const chrome=page.getByTestId((row.id==="embedding/table"?"embedding":row.id==="output/projection"||row.id==="output/final_rms"?"output":"distribution")+"-chrome");
      for(let i=1;i<=16&&!await chrome.isVisible();i++){
        await page.mouse.move(...await point(row.id));await page.mouse.wheel(0,-266.67);await tick();row.in=i;
      }
      await chrome.waitFor();
      for(let i=1;i<=8&&await chrome.isVisible();i++){
        await page.mouse.wheel(0,266.67);await tick();row.out=i;
      }
      await chrome.waitFor({state:"hidden"});await settled(1);
      await page.mouse.click(...await point(row.id));await tick();
      await explicitMatrix(row.id);
      const canvasBox=await page.locator("canvas").boundingBox();
      assert(canvasBox,"missing canvas for matrix wheel-out");
      await page.mouse.move(canvasBox.x+canvasBox.width/2,canvasBox.y+canvasBox.height/2);
    }else row.in=await wheel(row.id,-266.67,3,16);
    await settled(3,row.id);
    const out=await wheel(null,266.67,l,8);row.out??=out;await settled(l);
    await collect();console.log("wheel",row.id,row.in,row.out);
    // Start the next case from the complete structure, not the previous local zoom.
    await page.getByRole("button",{name:"Reset camera",exact:true}).click();
    await tick();await settled(l);
  }
  await page.evaluate(()=>window.__gcNavDiagnostics.stopRecording());
  await page.emulateMedia({reducedMotion:"no-preference"});
  const changes=events.filter(e=>e.kind==="decision"&&e.semanticChanged);
  for(const row of rows){
    if(!globals.includes(row.id))assert.equal(changes.filter(e=>e.lodAfter===3&&e.lodBefore<3&&e.candidateId===row.id).length,2,row.id);
    else {
      assert.equal(matrixEntries.filter(id=>id===row.id).length,2,row.id);
      assert.equal(row.double,true,`${row.id}: explicit detail and matrix path`);
      assert.ok(row.in > 0 && row.out > 0,`${row.id}: semantic entry and exit`);
    }
    if(row.operation)assert.equal(changes.filter(e=>e.lodAfter===4&&e.candidateId===row.id).length,1,row.id);
  }
  assert(!events.some(e=>e.outcome==="rejected"));
  await mode("Manual");
  await page.getByTestId("focus-mode").click();
  // Wait for the resized Canvas and the projected hit target before the double click.
  await page.waitForFunction(()=>document.querySelector(".gc-shell.focus-mode canvas")?.clientWidth>1100);
  await tick();await settled(2);
  await page.mouse.move(...await point("block/0/8"));await tick();
  assert.equal((await probe()).hover,"block/0/8");
  await dbl("block/0/8");await settled(3,"block/0/8");
  for(const dy of [-8,-24,-120,-266.67,266.67,266.67,266.67,266.67,266.67,266.67])await page.mouse.wheel(0,dy);
  await tick();await settled(3,"block/0/8");await parent(2);
  await mode("Hybrid");
  await dbl("block/0/7");await settled(3,"block/0/7");
  await dbl("matrix-center");await settled(4,"block/0/7");
  const b=await page.locator("canvas").boundingBox();
  await page.mouse.move(Math.max(0,b.x)+8,Math.max(0,b.y)+8);await page.mouse.wheel(0,266.67);await tick();
  assert.equal((await probe()).level,4);
  await wheel(null,120,3,9);await settled(3,"block/0/7");
  assert.deepEqual(errors,[]);
  console.log("PASS",rows.length,"components",changes.length,"confirmed changes, Manual/Hybrid/Semantic");
}catch(e){
  const n=await probe().catch(()=>({}));console.error(rows.at(-1),{...n,subjects:undefined});
  throw e;
}finally{
  mkdirSync(outDir,{recursive:true});
  writeFileSync(join(outDir,"GC.3.4B-COVERAGE.json"),JSON.stringify(rows,null,2));
  await browser.close();
}
