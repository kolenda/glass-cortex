import assert from "node:assert/strict";
import { chromium } from "playwright";
import { mkdirSync,writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { launchOptions } from "./gc43-contract.mjs";
const dir=process.env.GC_CAPTURE_DIR?process.env.GC_CAPTURE_DIR+"/GC.IO.1/":fileURLToPath(new URL("../../.gc/IO/GC.IO.1/",import.meta.url));
mkdirSync(dir,{recursive:true});
const browser=await chromium.launch(launchOptions);
const page=await browser.newPage({viewport:{width:1366,height:768},deviceScaleFactor:1});
page.setDefaultTimeout(60000);
const errors=[];
page.on("pageerror",e=>{errors.push(e.message);console.error(e.message)});
await page.route("**/inference.worker.ts*",async route=>{
  const r=await route.fetch();
  await route.fulfill({response:r,body:(await r.text()).replace("mod = await loadModule();","mod = await loadModule(); self.count=()=>[mod.forwardCount(),mod.kvRestoreCount(),mod.liveSessionCount()];")});
});
await page.route("**/InputNavigation.tsx*",async route=>{
  const r=await route.fetch();
  await route.fulfill({response:r,body:(await r.text()).replace("const cam = camera;","window.probe={camera,controls,gl};const cam = camera;")});
});
const counts=()=>page.workers().find(w=>w.url().includes("inference")).evaluate(()=>self.count());
const wait=()=>page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(()=>r())))));
const shot=async n=>{await wait();await page.screenshot({path:dir+n+".png"});console.log(n)};
const input=page.getByTestId("input-A");
const chrome=page.getByTestId("input-chrome");
const btn=(loc,name)=>loc.getByRole("button",{name,exact:true}).click();
async function profile(orbit){
  return page.evaluate(async orbit=>{
    const {camera,controls,gl}=window.probe;
    const ctx=gl.getContext(), ext=ctx.getExtension("WEBGL_debug_renderer_info");
    const renderer=ext?ctx.getParameter(ext.UNMASKED_RENDERER_WEBGL):ctx.getParameter(ctx.RENDERER);
    const origin=camera.position.clone().sub(controls.target),up=camera.up.clone();
    const start=performance.now(),frames=[];
    let prev=start;
    do {
      await new Promise(resolve=>requestAnimationFrame(resolve));
      const now=performance.now();
      frames.push(now-prev);prev=now;
      if(orbit){
        camera.position.copy(origin).applyAxisAngle(up,.32*Math.sin((now-start)/1800)).add(controls.target);
        controls.update();
      }
    }while(prev-start<30000);
    frames.sort((a,b)=>a-b);
    return {renderer,frames:frames.length,p50:frames[Math.floor(frames.length*.5)],p95:frames[Math.floor(frames.length*.95)],calls:gl.info.render.calls};
  },orbit);
}
async function run(a,b){
  const prev=await page.evaluate(()=>window.__gcLast?.runId??0);
  await page.fill("#prompt-a",a);await page.fill("#prompt-b",b);
  await btn(page,"Run");
  await page.waitForFunction(old=>{
    const f=window.__gcInspection?.getSnapshot()?.displayed;
    return f?.A?.source?.runId>old&&f.B.snapshot&&f.A.snapshot;
  },prev);
}
try{
  await page.goto(process.env.GC_URL??"http://127.0.0.1:5173/");
  await page.waitForFunction(()=>window.__gcLast?.ok);
  await run("The dog runs","The cat runs");
  const before=await counts();
  await page.getByTestId("open-input").click();
  await input.waitFor();
  if(!process.env.GC_INPUT_PROFILE){
  await shot("01-overview");
  await input.locator("[data-p='1']").click();
  await shot("02-prefix");
  await btn(page,"Δ");
  await input.locator("[data-p='2']").click();
  await page.getByTestId("input-B").locator("[data-p='2']").click();
  await shot("02-diff");
  assert.match(await page.getByTestId("input-inspector").innerText(),/Selected IDs differ/);
  await btn(page,"A");
  await btn(chrome,"Detail");
  assert.deepEqual(await counts(),before);
  await run("ł😀","e\u0301");
  await page.fill("#prompt-a","changed draft");
  assert.match(await input.innerText(),/Draft changed/);
  await page.fill("#prompt-a","ł😀");
  const canvas=page.locator("canvas");
  const box=await canvas.boundingBox();
  await page.mouse.click(box.x+box.width*.20,box.y+box.height*.72);
  await wait();
  await shot("03-grapheme");
  assert.equal(await input.locator("[data-p][aria-pressed=true]").count(),4);
  await input.locator("[data-p='4']").click();
  await shot("03-emoji");
  const ready=await counts();
  await btn(input,"Embedding ↗");await page.getByTestId("embedding-chrome").waitFor();
  await shot("04-embedding");
  await page.getByTitle("Previous view").click();
  await input.waitFor();await wait();
  assert.deepEqual(await counts(),ready);
  await shot("05-back");
  await btn(input,"Vocabulary ↗");
  await page.getByTestId("input-inspector").waitFor({state:"hidden"});
  await wait();await page.getByTitle("Previous view").click();
  await input.waitFor();
  const samples=[];
  for(let i=1;i<=20;i++){
    await btn(input,"Embedding ↗");await page.getByTestId("embedding-chrome").waitFor();
    await wait();await page.getByTitle("Previous view").click();await input.waitFor();await wait();
    if([1,10,20].includes(i))samples.push(await page.evaluate(()=>{
      const gl=window.probe?.gl;
      return gl?{calls:gl.info.render.calls,...gl.info.memory,renderer:gl.getContext().getParameter(gl.getContext().RENDERER)}:null;
    }));
  }
  const after=await counts();
  assert.deepEqual(after,ready);
  assert.ok(samples.every(s=>s&&s.calls<=52));
  assert.equal(samples[0].geometries,samples[2].geometries);
  assert.equal(samples[0].textures,samples[2].textures);
  writeFileSync(dir+"measurements.json",JSON.stringify({before,ready,after,samples},null,2));
  await btn(chrome,"Focus");await shot("06-focus");
  await btn(chrome,"Reset");
  await page.mouse.move(box.x+box.width*.4,box.y+box.height*.5);await page.mouse.down();
  await page.mouse.move(box.x+box.width*.46,box.y+box.height*.54,{steps:5});await page.mouse.up();
  await shot("07-orbit");await btn(chrome,"Fit");
  await run("  a  \r\n\t","👩‍💻");await shot("08-spaces");
  await run(""," ");await shot("09-empty");
  await run("x".repeat(510),"The cat runs");
  await btn(chrome,"Overview");await shot("10-long");
  for(const p of [0,256,511]){
    const jump=page.getByLabel("A p",{exact:true});
    await jump.fill(String(p));await jump.press("Enter");
    await shot("11-position-"+p);
  }
  await run("The dog runs","The cat runs");
  }
  await page.getByTestId("mode-generate").click();
  await page.locator(".gt-sides-pick button",{hasText:/^A$/}).click();
  await page.getByTestId("generate-run").click();
  await page.waitForFunction(()=>window.__gcTimeline.getSnapshot().K>=2);
  await page.locator('[aria-label="Pause"]').click();
  await page.waitForFunction(()=>window.__gcTimeline.getSnapshot().playback==="paused"&&window.__gcInspection.getSnapshot().displayed?.A?.source?.kind==="generate");
  await input.locator("[data-p='7']").click();
  await shot("12-generated");
  assert.match(await input.innerText(),/Committed history/);
  const history=()=>page.evaluate(()=>{
    const s=window.__gcTimeline.getSnapshot();
    return [s.K,s.sides.A.tipId,s.sides.A.rngAfterHex];
  });
  const previous=await history();
  for(const k of [1,0,-1,1]){
    await page.locator(".gt-scrub-input").evaluate((el,k)=>{
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(el,String(k));
      el.dispatchEvent(new Event("input",{bubbles:true}));
      el.dispatchEvent(new Event("change",{bubbles:true}));
      el.dispatchEvent(new PointerEvent("pointerup",{bubbles:true}));
    },k);
    await page.waitForFunction(k=>window.__gcInspection.getSnapshot().displayed?.A?.source?.p===6+k,k,{timeout:10000});
    assert.deepEqual(await history(),previous);
    await shot("13-replay-"+k);
  }
  const paused=await counts();
  const orbit=await profile(true);
  assert.deepEqual(await counts(),paused);
  await page.selectOption('[aria-label="Tokens per second"]',"1");
  await page.locator('[aria-label="Play"]').click();
  const play=await profile(false);
  writeFileSync(dir+"performance.json",JSON.stringify({orbit,play},null,2));
  assert.equal(await page.locator("canvas").count(),1);
  assert.deepEqual(errors,[]);
} catch(e){await shot("failure");throw e}finally{await browser.close()}
