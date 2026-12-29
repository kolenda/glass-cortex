import {generate} from "./gc43-contract.mjs";
import {chromium} from "playwright";
import assert from "node:assert/strict";
const browser=await chromium.launch();
const page=await browser.newPage({viewport:{width:1366,height:768},deviceScaleFactor:1});
page.setDefaultTimeout(45000);
const errors=[];
page.on("pageerror",e=>{errors.push(e.message);console.error(e.message)});
await page.route("**/inference.worker.ts*",async r=>{
  const a=await r.fetch();
  await r.fulfill({response:a,body:(await a.text()).replace("mod = await loadModule();","mod = await loadModule(); self.count=()=>[mod.forwardCount(),mod.kvRestoreCount(),mod.liveSessionCount()];")});
});
const counts=()=>page.workers().find(w=>w.url().includes("inference")).evaluate(()=>self.count());
const tick=()=>page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(()=>r())))));
const tree=n=>page.locator(".gc-explorer-tree").getByRole("button",{name:n,exact:true});
const read=()=>page.evaluate(()=>({...window.__gcRoute(),camera:window.__gcCamera(),fill:window.__gcIoFill?.(),canvas:document.querySelectorAll("canvas").length}));
const key=async k=>{await page.keyboard.press(k);await tick()};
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

  await page.getByTestId("open-input").click();await tick();
  const overview=await read();assert.equal(overview.input.detail,false);
  await page.getByTestId("input-chrome").getByRole("button",{name:"Detail",exact:true}).click();await tick();
  const detail=await read();assert.equal(detail.input.detail,true);
  await key("Escape");assert.equal((await read()).key,overview.key);
  await key("Alt+ArrowLeft");assert.equal((await read()).key,detail.key);
  await key("Alt+ArrowRight");assert.equal((await read()).key,overview.key);
  await key("Escape");assert.equal((await read()).owner,"input/text");
  await tree("Projection (shared)").dblclick();await tick();
  await page.getByTestId("output-dot").click();await tick();
  assert.equal((await read()).key,"output/dot");
  await key("Escape");assert.equal((await read()).key,"output/matrix");
  await key("Escape");assert.equal((await read()).owner,"output/projection");
  assert.deepEqual(await counts(),start);
  console.log("PASS nested visits",start);
  await page.getByTestId("mode-generate").click();
  await generate(page,{promptB:"The cat runs"});
  await page.waitForFunction(()=>window.__gcTimeline.getSnapshot().K>=4);
  await page.getByLabel("Pause",{exact:true}).click();
  const state=()=>page.evaluate(()=>{
    const {k,K,runId,playback,sides}=window.__gcTimeline.getSnapshot();
    return {k,K,runId,playback,a:sides.A.chips.length,b:sides.B.chips.length};
  });
  const seek=async k=>{
    const bar=page.locator(".gt-scrub-input");await bar.fill(String(k));await bar.dispatchEvent("pointerup");
    await page.waitForFunction(k=>{
      const d=window.__gcInspection.getSnapshot().displayed;
      return window.__gcTimeline.getSnapshot().k===k && d?.target.k===k && d.A.status==="ready" && d.B.status==="ready";
    },k);await tick();
  };
  await seek(1);
  const a=await state();assert.equal(a.playback,"paused");assert.notEqual(a.a,a.b);
  await page.getByTestId("open-input").click();await tick();
  const scene=(await read()).key;
  for(const k of [0,-1,1,0])await seek(k);
  const paused=await state(),before=await counts();
  assert.equal(paused.k,0);assert.equal(paused.K,a.K);
  // The range intentionally owns keyboard input after Seek. Use the global controls.
  await page.getByTitle("Previous view",{exact:true}).click();await tick();assert.notEqual((await read()).key,scene);
  assert.deepEqual(await state(),paused);
  await page.getByTitle("Next view",{exact:true}).click();await tick();assert.equal((await read()).key,scene);
  assert.deepEqual(await state(),paused);assert.deepEqual(await counts(),before);
  console.log("PASS AB seek/back/forward",a,paused,before);
  await seek(1);assert.deepEqual(await state(),a);assert.deepEqual(errors,[]);
  console.log("PASS replay");
}catch(e){console.error(await read().catch(()=>null));throw e}finally{await browser.close()}
