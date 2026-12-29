import {chromium} from "playwright";
import {launchOptions} from "./gc43-contract.mjs";
import assert from "node:assert/strict";
import {mkdirSync,writeFileSync} from "node:fs";
import {fileURLToPath} from "node:url";
const phase=process.env.GC_SPATIAL;
const stats={};
const dir=process.env.GC_CAPTURE_DIR?process.env.GC_CAPTURE_DIR+"/integration/":fileURLToPath(new URL(phase?"../../.gc/IO/GC.IO.INTEGRATION.1R1/":"../../.gc/IO/GC.IO.INTEGRATION.1/",import.meta.url));
mkdirSync(dir,{recursive:true});
const browser=await chromium.launch(launchOptions);
const page=await browser.newPage({viewport:{width:1366,height:768},deviceScaleFactor:1});
page.setDefaultTimeout(20000);
const errors=[];
page.on("pageerror",e=>{errors.push(e.message);console.error(e.message)});
if(phase){
  await page.route("**/GlassScene.tsx*",async route=>{
    const r=await route.fetch();
    await route.fulfill({response:r,body:(await r.text()).replace("sceneStats.drawCalls =", "window.r1gl=gl;sceneStats.drawCalls =")});
  });
  await page.route("**/inference.worker.ts*",async route=>{
    const r=await route.fetch();
    await route.fulfill({response:r,body:(await r.text()).replace("mod = await loadModule();","mod = await loadModule(); self.count=()=>[mod.forwardCount(),mod.kvRestoreCount(),mod.liveSessionCount()];")});
  });
}
const counts=()=>page.workers().find(w=>w.url().includes("inference")).evaluate(()=>self.count());
const shot=async n=>{
  if(phase){
    stats[n]=await page.evaluate(()=>{
      const {render,memory}=window.r1gl.info;
      return {calls:render.calls,triangles:render.triangles,...memory,pose:window.__gcViewCamera};
    });
    writeFileSync(dir+phase+".json",JSON.stringify(stats,null,2));
    if((phase==="before"||phase==="cost")||phase==="orbit"&&!n.startsWith("Embedding"))return;
  }
  await page.screenshot({path:dir+n+".png"});
};
const pause=async()=>{await page.waitForTimeout(800);await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r()))))};
const tree=name=>page.locator(".gc-explorer-tree").getByRole("button",{name,exact:true});
try{
  await page.goto((process.env.GC_URL??"http://127.0.0.1:5173/")+"?gcProbe=1");
  await page.waitForFunction(()=>window.__gcLast?.ok);
  await page.fill("#prompt-a","The dog runs");await page.fill("#prompt-b","The cat runs");
  await page.getByRole("button",{name:"Run",exact:true}).click();
  await page.waitForFunction(()=>window.__gcInspection.getSnapshot().displayed?.A?.source?.runId>=2);
  await page.getByRole("button",{name:"Explorer",exact:true}).click();
  await page.getByTestId("explorer-lod-1").click();
  await pause();
  if(phase){
    stats.start=await counts();
    await page.getByTestId("explorer-lod-0").click();await pause();await shot("model");
    await page.getByTestId("explorer-lod-1").click();await pause();await shot("layers");
  }
  if(!process.env.GC_GESTURES_ONLY)for(const [name,id,scene] of [
    ["Text","input/text","input"],["Tokenizer","input/tokenizer","input"],["Token IDs","input/ids","input"],
    ["Shared W_embed / W_cls","embedding/table","embedding"],["Final RMSNorm","output/final_rms","output"],
    ["Projection (shared)","output/projection","output"],["Logits","output/logits","distribution"],
    ["Softmax","output/softmax","distribution"],["Prediction","output/prediction","distribution"],
    ["Embedding lookup","embedding","embedding"],["Output head","output","output"],["Input","input",null]
  ]){
    if(phase==="orbit"&&id!=="embedding")continue;
    if(!id.includes("/")){await page.getByTestId("explorer-lod-0").click();await pause()}
    await tree(name).click();await pause();
    assert.equal(await page.locator(".gc-vocab-chrome").count(),0);
    await page.keyboard.press("f");await pause();
    await page.waitForFunction(()=>!window.__gcNav.pending&&!window.__gcNav.transition);
    const p=await page.evaluate(id=>window.__gcNav.subjects.find(o=>o.id===id),id);
    assert.ok(p,name);

    await shot(name.replaceAll("/","-")+"-preview");
    if((phase==="before"||phase==="cost"))continue;
    if(phase&&["Tokenizer","Logits","Embedding lookup","Final RMSNorm"].includes(name)){
      const rect=await page.locator("canvas").boundingBox();
      const dx=rect.height/9;
      await page.mouse.move(p.sx,p.sy);await page.mouse.down();await page.mouse.move(p.sx+dx,p.sy,{steps:6});await page.mouse.up();await pause();
      await shot(name+"-orbit");
      const yaw=({pose:{position:p,target:t}})=>Math.atan2(p[0]-t[0],p[2]-t[2])*180/Math.PI;
      const angle=Math.abs(yaw(stats[name+"-orbit"])-yaw(stats[name+"-preview"]));
      console.log(name,"yaw change",angle);
      assert.ok(angle>35&&angle<45);
      await page.mouse.down();await page.mouse.move(p.sx,p.sy,{steps:6});await page.mouse.up();await pause();
    }
    if(phase&&name==="Token IDs"){
      for(const side of ["B","Δ","A"]){
        await page.getByRole("button",{name:side,exact:true}).first().click();await pause();await shot("side-"+side);
      }
    }
    await page.mouse.dblclick(p.sx,p.sy);
    if(scene)await page.getByTestId(scene+"-chrome").waitFor();
    else await page.waitForFunction(()=>window.__gcNav.level===1);
    if(id==="output/projection")assert.equal(await page.getByTestId("output-matrix").getAttribute("aria-pressed"),"true");
    await pause();await shot(name.replaceAll("/","-")+"-detail");
    assert.equal(await page.locator("canvas").count(),1);
    await page.keyboard.press("Alt+ArrowLeft");await pause();
    assert.equal(await page.locator(".gc-vocab-chrome").count(),0);
    console.log("PASS",name);
  }
  await page.getByTestId("explorer-lod-1").click();
  await pause();
  if(phase){
    stats.end=await counts();await shot("return");
    assert.deepEqual(stats.start,stats.end);
  }
  if(phase==="cost"){
    for(let i=1;i<=3;i++){
      await tree("Token IDs").click();await page.keyboard.press("f");await pause();
      await tree("Token IDs").dblclick();await page.getByTestId("input-chrome").waitFor();
      await pause();await page.keyboard.press("Alt+ArrowLeft");await pause();
      await page.getByTestId("input-chrome").waitFor({state:"hidden"});
      await shot("cycle-"+i);
    }
    assert.deepEqual(stats.start,await counts());
  }
  const chrome=page.getByTestId("input-chrome");
  for(const mode of (phase==="before"||phase==="cost"||phase==="orbit")?[]:["Manual","Hybrid","Semantic"]){
    await page.keyboard.press("F2");
    await page.locator("select").filter({has:page.locator('option',{hasText:"Hybrid"})}).first().selectOption({label:mode});
    await page.keyboard.press("F2");
    await tree("Token IDs").click();await page.keyboard.press("f");await pause();
    const pt=await page.evaluate(()=>window.__gcNav.subjects.find(o=>o.id==="input/ids"));
    await page.mouse.move(pt.sx,pt.sy);
    if(phase&&mode==='Manual'){
      for(let n=1;n<=3;n++){await page.mouse.wheel(0,600);await pause();await shot('transition-'+n)}
      await page.keyboard.press('f');await pause();
    }
    for(let i=0;i<5&&!await chrome.isVisible();i++){
      await page.mouse.wheel(0,-180);await page.waitForTimeout(300);
    }
    if(mode!=="Semantic"){
      assert.equal(await chrome.count(),0);
      await tree("Token IDs").dblclick();
    }
    await chrome.waitFor();await pause();
    await chrome.getByRole("button",{name:"Fit",exact:true}).click();await pause();
    await page.mouse.move(640,450);
    for(let i=0;i<4&&await chrome.isVisible();i++){
      await page.mouse.wheel(0,240);await page.waitForTimeout(320);
    }
    if(mode==="Manual"){
      assert.ok(await chrome.isVisible());await page.keyboard.press("Escape");
    }
    await chrome.waitFor({state:"hidden"});await pause();
    await page.keyboard.press("Alt+ArrowLeft");await chrome.waitFor();
    await page.keyboard.press("Alt+ArrowRight");await chrome.waitFor({state:"hidden"});await pause();
    console.log("gestures PASS",mode);
  }
  assert.deepEqual(errors,[]);
} catch(e){console.error(e);await shot("failure").catch(()=>{});throw e}finally{await browser.close()}
