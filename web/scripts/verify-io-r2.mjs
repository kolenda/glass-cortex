import {chromium} from "playwright";
import assert from "node:assert/strict";
import {mkdirSync,writeFileSync} from "node:fs";
import {fileURLToPath} from "node:url";
const dir=fileURLToPath(new URL("../../.gc/IO/GC.IO.INTEGRATION.1R2/",import.meta.url));
mkdirSync(dir,{recursive:true});
const browser=await chromium.launch();
const page=await browser.newPage({viewport:{width:1366,height:768},deviceScaleFactor:1});
page.setDefaultTimeout(45000);
const errors=[],samples={};
page.on("pageerror",e=>{errors.push(e.message);console.error(e.message)});
await page.route("**/inference.worker.ts*",async r=>{
  const a=await r.fetch();
  await r.fulfill({response:a,body:(await a.text()).replace("mod = await loadModule();","mod = await loadModule(); self.count=()=>[mod.forwardCount(),mod.kvRestoreCount(),mod.liveSessionCount()];")});
});
const counts=()=>page.workers().find(w=>w.url().includes("inference")).evaluate(()=>self.count());
const tick=()=>page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(()=>r())))));
const tree=n=>page.locator(".gc-explorer-tree").getByRole("button",{name:n,exact:true});
const read=()=>page.evaluate(()=>({...window.__gcRoute(),camera:window.__gcCamera(),fill:window.__gcIoFill?.(),canvas:document.querySelectorAll("canvas").length}));
async function shot(name){
  const v=await read();assert.equal(v.canvas,1);samples[name]=v;
  writeFileSync(dir+"routes.json",JSON.stringify(samples,null,2));
  await page.screenshot({path:dir+name+".png"});
}
function same(a,b){
  assert.equal(a.key,b.key);assert.equal(a.owner,b.owner);
  const x=a.camera,y=b.camera;
  const diff=Math.max(...["position","target","up","fov","zoom","near","far","qFit","minDistance","maxDistance"].flatMap(k=>[x[k]].flat().map((n,i)=>Math.abs(n-[y[k]].flat()[i]))));
  const dq=1-Math.abs(x.quaternion.reduce((v,n,i)=>v+n*y.quaternion[i],0));
  console.log("restore",a.key,diff,dq);
  assert(diff<1e-5&&dq<=1e-6,JSON.stringify({x,y}));
}
const routes=[
 ["Text","input/text","input/",0],["Tokenizer","input/tokenizer","input/",3],["Token IDs","input/ids","input/",4],
 ["Shared W_embed / W_cls","embedding/table","embedding/detail"],["Final RMSNorm","output/final_rms","output/rms"],
 ["Projection (shared)","output/projection","output/matrix"],["Logits","output/logits","distribution/logit"],
 ["Softmax","output/softmax","distribution/softmax"],["Prediction","output/prediction","distribution/prediction"],
 ["Embedding lookup","embedding","embedding/overview"],["Output head","output","output/overview"],["Input","input","model/1/"]
];
const key=async k=>{await page.keyboard.press(k);await tick()};
const chrome=page.locator(".gc-vocab-chrome");
const move=async(button,x,y)=>{
  await page.mouse.move(660,450);await page.mouse.down({button});
  await page.mouse.move(660+x,450+y,{steps:2});await page.mouse.up({button});await tick();
};
try{
  await page.goto(new URL("/?gcProbe=1",process.env.GC_URL??"http://127.0.0.1:5173").href);
  await page.waitForFunction(()=>window.__gcLast?.ok);
  await page.fill("#prompt-a","The dog runs");await page.fill("#prompt-b","The cat runs");
  await page.getByRole("button",{name:"Run",exact:true}).click();
  await page.waitForFunction(()=>window.__gcInspection.getSnapshot().displayed?.A?.source?.runId>=2);
  await page.getByRole("button",{name:"Explorer",exact:true}).click();
  await page.emulateMedia({reducedMotion:"reduce"});
  await page.getByTestId("explorer-lod-1").click();await tick();
  const start=await counts();
  for(const [name,id,expected,station] of routes){
    if(!id.includes("/")){await page.getByTestId("explorer-lod-0").click();await tick()}
    await tree(name).click();await key("f");
    for(const [label,side] of [["B","B"],["Δ","diff"],["A","A"]]){
      await page.locator(".gc-side-toggle").getByRole("button",{name:label,exact:true}).first().click();await tick();
      const v=await read();assert.equal(v.side,side);assert.equal(v.owner,id);
    }
    const parent=await read();assert.equal(parent.owner,id);
    await tree(name).dblclick();await tick();
    const opened=await read();
    console.log("address",name,opened.key,opened.owner,opened.parents);
    assert(opened.key.startsWith(expected));assert.equal(opened.owner,id);
    if(station!=null){assert.equal(opened.input.A.station,station);assert.equal(opened.input.A.index,station?6:11)}
    if(expected.startsWith("embedding"))assert.equal(opened.embedding[0],419);
    if(id.startsWith("output"))assert.equal(opened.candidate,269);
    const slug=({"input/text":"Text","embedding":"Embedding","output/projection":"Projection","output/logits":"Logits"})[id];
    if(slug){
      assert(opened.fill<=1.001,name+" clipped on entry: "+opened.fill);
      await shot(slug+"-1-entry");
      await move("left",26,9);await move("right",12,-8);
      await page.mouse.wheel(0,-65);await tick();
      const orbit=await read();
      for(const field of ["input","candidate","output","embedding"])assert.deepEqual(orbit[field],opened[field],name+" drag changed "+field);
      await key("Alt+ArrowLeft");same(parent,await read());
      await key("Alt+ArrowRight");same(orbit,await read());
      await chrome.getByRole("button",{name:/^Fit/}).first().click();await tick();
      await shot(slug+"-2-fit");
      await page.mouse.move(660,450);
      for(let i=0;i<14&&(await read()).fill>.5001;i++){await page.mouse.wheel(0,180);await tick()}
      await shot(slug+"-3-half");
      const half=await read();console.log("fill",slug,half.fill);
      assert(Math.abs(half.fill-.5)<.002&&half.key===opened.key);
      await page.waitForTimeout(2050);same(half,await read());
      await page.mouse.wheel(0,180);await tick();await shot(slug+"-4-exit");
    }else await key("Escape");
    same(parent,await read());
    // Check independent UI entry points against the actual mounted destination.
    for(const entry of ["Enter","Inspector"]){
      if(entry==="Enter")await tree(name).press("Enter");
      else {
        const label=({"output":"Output head 3D","output/final_rms":"Final RMSNorm 3D","output/projection":"Shared projection 3D"})[id]
          ?? (id.startsWith("input/")?"Inspect text in 3D":"Open "+name+" in 3D");
        await page.locator(".gc-explorer-inspector-col").getByRole("button",{name:label,exact:true}).click();
      }
      await tick();
      const actual=await read();
      assert.equal(actual.key,opened.key,name+" "+entry);assert.equal(actual.owner,id);
      if(station!=null)assert.deepEqual(actual.input.A,opened.input.A);
      if(expected.startsWith("embedding"))assert.deepEqual(actual.embedding,opened.embedding);
      if(id.startsWith("output"))assert.deepEqual(actual.output,opened.output);
      await page.getByTitle(entry==="Enter"?"Parent":"Previous view",{exact:true}).click();await tick();
      same(parent,await read());
    }
    console.log("PASS",name);
  }
  await page.getByTestId("explorer-lod-1").click();await tick();
  for(let i=0;i<18;i++){
    await tree("Token IDs").dblclick();await tick();
    assert((await read()).key.startsWith("input/"));
    await key("Escape");assert((await read()).key.startsWith("model/1"));
  }
  assert.equal((await read()).past,32);
  await key("Alt+ArrowLeft");assert.equal((await read()).future,1);
  await key("Escape");assert.equal((await read()).future,0);
  console.log("PASS history 36 transitions, cap 32 and future");
  await page.getByRole("button",{name:"Vocabulary",exact:true}).first().click();await tick();
  const vocab=await read();assert(vocab.key.startsWith("vocabulary/"));
  await tree("Logits").dblclick();await tick();await key("Alt+ArrowLeft");
  assert.equal((await read()).key,vocab.key);
  await key("Alt+ArrowRight");await key("Escape");
  const home=await read();assert.equal(home.owner,"output/logits");assert.equal(home.lod,1);assert(home.key.startsWith("model/"));
  console.log("PASS cross branch",home.key,home.owner);
  assert.deepEqual(await counts(),start);assert.deepEqual(errors,[]);
  console.log("PASS counters",start);
}catch(e){console.error(await read().catch(()=>null));throw e}finally{await browser.close()}
