/**
 * GC.IO.4 output projection screenshots at 1366×768 DPR 1.
 */
import assert from "node:assert/strict";
import { chromium } from "playwright";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { launchOptions, observeWorker } from "./gc43-contract.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const shotDir = join(process.env.GC_CAPTURE_DIR ?? join(root, ".gc", "IO"), "GC.IO.4");
mkdirSync(shotDir, { recursive: true });

const base = process.env.GC_URL ?? "http://127.0.0.1:5173/";

const browser = await chromium.launch(launchOptions);
const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
await page.route("**/inference.worker.ts*", async (route) => {
  const response = await route.fetch();
  const body = (await response.text()).replace(
    "mod = await loadModule();",
    "mod = await loadModule(); self.count = () => [mod.forwardCount(),mod.kvRestoreCount(),mod.liveSessionCount()];",
  );
  await route.fulfill({ response, body });
});
await page.route("**/OutputScene.tsx*", async route=>{
  const response=await route.fetch();
  const body=(await response.text()).replace("export function OutputScene(props) {","export function OutputScene(props) {window.output=props;")
    .replace("const { camera, controls, gl, size } = useThree();","const { camera, controls, gl, size,scene } = useThree();window.probe={gl,camera,controls,scene};");
  await route.fulfill({response,body});
});
page.on("pageerror", e => console.error(e.message));
await observeWorker(page);
page.setDefaultTimeout(120000);

await page.goto(base, { waitUntil: "domcontentloaded" });
await page.waitForFunction(() => {
  const loading = document.body.innerText.includes("Loading WASM");
  return !loading && window.__gcTimeline?.getSnapshot?.()?.vocabSize === 512;
});

await page.fill("#prompt-a", "The dog runs");
await page.fill("#prompt-b", "The cat runs");
await page.getByRole("button", { name: /^Run$/ }).click();
await page.waitForFunction(() => {
  const state = window.__gcInspection?.getSnapshot?.();
  return !!state?.displayed?.A?.snapshot && !!state?.displayed?.B?.snapshot;
}, undefined, { timeout: 120000 });

await page.locator('.token-strip[data-side="A"] button').nth(6).click();
await page.locator('.token-strip[data-side="B"] button').nth(6).click();
await page.waitForFunction(() => {
  const d = window.__gcInspection?.getSnapshot?.()?.displayed;
  return d?.A?.snapshot?.position === 6 && d?.B?.snapshot?.position === 6;
});

function workerCount() {
  const worker = page.workers().find((w) => w.url().includes("inference"));
  return worker ? worker.evaluate(() => self.count?.() ?? null) : Promise.resolve(null);
}

async function shot(name) {
  console.log(name);
  await page.screenshot({ path: join(shotDir, name) });
}

const before=await workerCount();
assert.equal(typeof before?.[0],"number");
// Explorer previews now request the shared table and RMS scales before Output opens.
const trafficStart=0;
const btn=name=>page.getByTestId("output-"+name).click();
const nav=name=>page.getByTestId("output-chrome").getByRole("button",{name,exact:true}).click();
const back=()=>page.getByTitle("Previous view").click();
const wait=()=>page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve())))));
const stats=()=>page.evaluate(()=>{
  const {gl,scene}=window.probe;
  const ctx=gl.getContext();
  return {renderer:ctx.getParameter(ctx.getExtension("WEBGL_debug_renderer_info").UNMASKED_RENDERER_WEBGL),
    draws:gl.info.render.calls,triangles:gl.info.render.triangles,...gl.info.memory,canvas:document.querySelectorAll("canvas.glass-canvas,.glass-canvas canvas").length,
    output:!!scene.getObjectByName("output-head"),transformer:!!scene.getObjectByName("nav-operation")};
});
const metrics={before};
async function capture(name){
  await wait();await page.waitForTimeout(300);
  await shot(name+".png");
  metrics[name]=await stats();
}
await page.getByTestId("open-output").click();
await page.waitForFunction(()=>window.output?.data.a&&window.output.data.b&&window.probe?.controls,undefined,{timeout:15000});
metrics.numeric = await page.evaluate(async()=>{
  const {matrix:W,scales:g,rankingA,rankingB}=window.output;
  const {outputSide}=await import("/src/io/output.ts");
  const displayed=window.__gcInspection.getSnapshot().displayed;
  const f=Math.fround;
  const results={};
  for(const [side,ranking] of [["A",rankingA],["B",rankingB]]){
    const snap=displayed[side].snapshot;
    const trace=(id,j)=>outputSide(snap,ranking,W,g,id,j);
    const ref=trace(269,38);
    if(!ref||trace(512,0)||trace(0,64)||outputSide(snap,ranking,W,null,0,0))throw Error("operand guard");
    let ss=0;
    for(const h of ref.h)ss=f(ss+f(h*h));
    const r=f(1/f(Math.sqrt(f(f(ss/64)+f(1e-5)))));
    const errors=[];
    const compare=(key,a,b)=>{if(!Object.is(a,b))errors.push([key,a,b])};
    const x=Array.from(ref.h,(h,j)=>{
      const y=f(g[j]*f(r*h));
      const t=trace(269,j);
      compare("x"+j,y,t.x[j]);compare("norm"+j,y,t.norm.reconstructed);
      compare("r"+j,r,t.rms.invRms);
      return y;
    });
    let terms=0;
    for(let i=0;i<512;i++){
      const t=trace(i,0);
      if(t.prefixes.length!==65||t.terms.length!==64)throw Error("shape");
      let z=0;
      compare("initial",t.prefixes[0],0);
      for(let j=0;j<64;j++){
        const c=f(W[i*64+j]*x[j]);z=f(z+c);
        compare(i+" term "+j,c,t.terms[j]);
        compare(i+" prefix "+j,z,t.prefixes[j+1]);
        terms++;
      }
      compare("logit"+i,z,ranking.dist.logits[i]);
      compare("reconstruction"+i,z,t.dot.reconstructed);
    }
    const groups=[[0,3],[3,259],[259,512]].map(([start,end])=>{
      const z=ranking.dist.logits.slice(start,end);
      const mean=z.reduce((s,v)=>s+v,0)/z.length;
      const sd=Math.sqrt(z.reduce((s,v)=>s+(v-mean)**2,0)/z.length);
      return {start,end:end-1,mean,sd,min:Math.min(...z),max:Math.max(...z),mass:ranking.dist.probs.slice(start,end).reduce((s,v)=>s+v,0)};
    });
    results[side]={position:snap.position,inputId:displayed[side].prefixIds?.[6],...ref.rms,x:x[38],w:W[17254],product:ref.terms[38],
      before:ref.prefixes[38],after:ref.prefixes[39],logit:ref.logit,P:ref.probability,rank:ref.rank,terms,groups,errors,
      maxAbs:errors.reduce((m,[,a,b])=>Math.max(m,Math.abs(a-b)),0)};
  }
  return results;
});
writeFileSync(join(shotDir,"numeric.json"),JSON.stringify(metrics.numeric,null,2));
for(const [side,z,p] of [["A",13.10079479,20.82687030],["B",13.45470428,24.17946767]]){
  const n=metrics.numeric[side];
  assert.equal(n.errors.length,0);
  assert.ok(Math.abs(n.logit-z)<1e-8&&Math.abs(n.P-p)<1e-8);
}
await capture("01-overview");
await btn("rms");
await capture("02-rms");
const dim=page.getByLabel("Dimension j",{exact:true});
await dim.fill("38");
await capture("03-rms-38");
await btn("matrix");
await capture("04-matrix");
await btn("dot");
await dim.fill("");
await capture("05-products");
await dim.fill("38");
await capture("06-trace");
// Pick the actual product sphere in screen space, then toggle it off.
const productPoint=await page.evaluate(()=>{
  const {scene,camera,gl}=window.probe;
  const panel=scene.getObjectByName("output-head").children.find(o=>o.position.x===1.95);
  const position=panel.localToWorld(panel.position.clone().set(.525,-.105,.08)).project(camera);
  const rect=gl.domElement.getBoundingClientRect();
  return [rect.left+(position.x+1)*rect.width/2,rect.top+(1-position.y)*rect.height/2];
});
await page.mouse.click(...productPoint);
await wait();
assert.equal(await dim.inputValue(),"");
await page.mouse.click(...productPoint);
await wait();
assert.equal(await dim.inputValue(),"38");
const candidate=page.getByLabel("Candidate ID",{exact:true});
for(const id of [0,1,2,258,410,419,511,269]){
  await candidate.fill(String(id));
  await page.waitForFunction(id=>window.output.id===id&&window.output.dim===38,id);
  if(id===511)await capture("11-id511");
}
await page.locator(".gc-extremes button").last().click();
await capture("07-signed");
await dim.fill("38");
await page.getByRole("button",{name:"Δ",exact:true}).click();
await capture("08-delta");
assert.ok(await page.evaluate(()=>Math.abs(output.data.p-3.35259736)<1e-8&&Math.abs(output.data.z-.35390949)<1e-8&&
  Math.abs(output.data.terms[38]-(output.data.b.terms[38]-output.data.a.terms[38]))<1e-8));
await page.getByRole("button",{name:"A",exact:true}).click();
await nav("Logits");
await page.waitForSelector('[data-testid="distribution-chrome"]');
await capture("09a-logits");
await back();
await nav("Softmax");
await page.waitForSelector('[data-testid="distribution-chrome"]');
await capture("09b-softmax");
await back();
await wait();
assert.equal(await dim.inputValue(),"38");
assert.equal(await candidate.inputValue(),"269");
await page.mouse.move(670,478);await page.mouse.down();await page.mouse.move(628,487,{steps:8});await page.mouse.up();
await capture("10-rotated");
const pose=()=>page.evaluate(()=>window.__gcCamera());
const rotated=await pose();
metrics.repeats=[];
for(let i=0;i<20;i++){
  await btn("rms"); await wait();
  await back(); await wait();
  if(i===0||i===9||i===19)metrics.repeats.push(await stats());
}
assert.equal(await dim.inputValue(),"38");
const restored=await pose();
for(const k of ["position","target"])rotated[k].forEach((v,i)=>assert.ok(Math.abs(v-restored[k][i])<1e-5));
await nav("Logits");await wait();
await back();await wait();
const visitedPose=await pose();
for(const k of ["position","target"])rotated[k].forEach((v,i)=>assert.ok(Math.abs(v-visitedPose[k][i])<1e-5));
await nav("Logits");await wait();
await page.mouse.move(670,478);await page.mouse.down();await page.mouse.move(628,487,{steps:4});await page.mouse.up();await wait();
const distPose=await pose();
await page.getByRole("button",{name:"Projection 3D",exact:true}).click();
await wait();assert.equal(await dim.inputValue(),"38");
await back();await wait();
const backPose=await pose();
for(const k of ["position","target"])distPose[k].forEach((v,i)=>assert.ok(Math.abs(v-backPose[k][i])<1e-5));
await page.getByRole("button",{name:"Projection 3D",exact:true}).click();
await wait();
await page.getByRole("button",{name:"Embedding row 269"}).click();
await page.waitForFunction(()=>window.__gcEmbedState?.idA===269&&window.__gcEmbedState?.dim===38);
await back();await wait();
assert.equal(await candidate.inputValue(),"269");
metrics.tiles=await page.evaluate(start=>window.gcTraffic.slice(start).filter(e=>e.direction==="out"&&e.type==="inspectTensor").length,trafficStart);
assert.equal(metrics.tiles,2);
for(const [label,operator,index] of [["Explain logit","logit",269],["Explain probability","probability",269],["Explain RMSNorm","finalRms",38]]){
  if(operator==="finalRms")await btn("rms");
  await page.getByTestId("output-inspector").getByRole("button",{name:label,exact:true}).click();
  await page.waitForFunction(([op,i])=>{
    const d=window.__gcInspection.getSnapshot().displayed.detail;
    return d.status==="ready"&&d.address.operator===op&&d.address.outputIndex===i&&d.traceA&&d.traceB;
  },[operator,index],{timeout:15000});
  await back();await wait();
  assert.equal(await dim.inputValue(),"38");
}
metrics.after=await workerCount();
assert.deepEqual(metrics.before,metrics.after);
console.log(metrics);
writeFileSync(join(shotDir,"measurements.json"),JSON.stringify(metrics,null,2));
await browser.close();
