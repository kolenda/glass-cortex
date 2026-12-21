// Real gestures in the dev build. No setters on camera, detail or selection.
import {chromium} from "playwright";
import assert from "node:assert/strict";
const browser=await chromium.launch();
const page=await browser.newPage({viewport:{width:1366,height:768},deviceScaleFactor:1});
const read=()=>page.evaluate(()=>window.__gcNav);
const tick=()=>page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r()))));
const idle=async level=>page.waitForFunction(l=>window.__gcNav?.level===l&&!window.__gcNav.pending&&!window.__gcNav.transition,level,{timeout:15000});
async function aim(id){
  const pt=(await read()).subjects.find(s=>s.id===id);
  assert(pt,id);
  await page.mouse.move(pt.sx,pt.sy);
  return [pt.sx,pt.sy];
}
try{
  await page.goto((process.env.GC_URL??"http://127.0.0.1:5173")+"/?gcProbe=1");
  await page.click("text=Explorer");await page.click("button.primary",{timeout:90000});
  await page.waitForFunction(()=>window.__gcLast?.ok);
  const check=await page.evaluate(async()=>{
    const {footprint}=await import("/src/scene/CameraMotion.ts");
    const {operationAddress,traceAddress,tensorPath}=await import("/src/scene/navigationModel.ts");
    const {PerspectiveCamera,Box3,Vector3}=await import("/node_modules/three/build/three.module.js");
    const camera=new PerspectiveCamera(35,1,.025,100);
    const q=z=>footprint(camera,new Box3(new Vector3(-1,-1,z-1),new Vector3(1,1,z+1)));
    const shape=stage=>tensorPath("block/0/"+stage,0,stage,11);
    return {q:[q(2),q(.01),q(-1.025),q(-20)],index:operationAddress(shape(8),7,11).index,
      pad:operationAddress(shape(15),10,12),rows:shape(6).rows,
      kv:Array.from({length:32},(_,i)=>traceAddress("block/0/6",0,6,i).outputIndex)};
  });
  assert.equal(check.q[0],0);assert.equal(check.q[1],4);assert(check.q.every(x=>Number.isFinite(x)&&x>=0&&x<=4));
  assert.equal(check.index,95);assert.equal(check.pad,null);assert.equal(check.rows,4);
  check.kv.forEach((v,i)=>assert.equal(8*Math.floor(v/16)+v%8,i));
  await page.getByTestId("explorer-lod-1").click();await idle(1);
  await page.mouse.dblclick(...await aim("panel/0"));await idle(2);
  const id="block/0/12";
  await page.evaluate(()=>window.__gcNavDiagnostics.startRecording());
  await aim(id);await tick();await page.keyboard.press("F8");
  const marker=await page.evaluate(()=>window.__gcNavDiagnostics.getSnapshot());
  assert.equal(marker.canExpand,true);assert.equal(marker.parentId,"layers");
  for(let i=0;i<16;i++)await page.mouse.wheel(0,-266.67);
  await tick();assert.equal((await read()).level,2);assert((await read()).distance>=1.79);
  await page.mouse.dblclick(...await aim(id));await idle(3);
  assert.equal((await read()).owner,id);assert((await read()).instances>0);
  await page.mouse.dblclick(...await aim("matrix-center"));await idle(4);
  assert(Number.isFinite(parseFloat(await page.getByTestId("nav-result").textContent())));
  await page.keyboard.press("Alt+ArrowLeft");await idle(3);
  await page.keyboard.press("Alt+ArrowRight");await idle(4);
  await page.keyboard.press("Escape");await idle(3);
  await page.keyboard.press("Escape");await idle(2);
  await page.getByRole("button",{name:"Reset camera",exact:true}).click();await tick();await idle(2);
  const start=(await read()).distance;
  const counts=[];
  for(const [index,stage] of [8,7].entries()){
    const name="block/0/"+stage;
    await page.mouse.dblclick(...await aim(name));await idle(3);
    const c=await page.locator("canvas").boundingBox();
    const {rows,cols}=await page.evaluate(()=>window.__gcExplorerDetail);
    const first=await aim("cell/0/0"),last=await aim("cell/"+(rows-1)+"/"+(cols-1));
    const fill=Math.max((last[0]-first[0])*cols/(cols-1)/c.width,(last[1]-first[1])*rows/(rows-1)/c.height);
    assert(fill>=.60&&fill<=.75,name+" fill "+fill);
    const camera=await page.evaluate(()=>window.__gcCamera());
    await page.mouse.click(...last);
    await page.getByTestId("address").getByText("["+(rows-1)+", "+(cols-1)+"]",{exact:false}).first().waitFor({timeout:5000});
    assert.deepEqual(await page.evaluate(()=>window.__gcCamera()),camera);
    console.log(name,rows,cols,"fill",fill,"last cell selected");
    if(index)await page.mouse.move(c.x+12,c.y+12);else await aim("matrix-center");
    let i=0;
    for(;i<6&&(await read()).level===3;i++){
      await page.mouse.wheel(0,266.67);await tick();
    }
    await idle(2);counts.push(i);
    assert(Math.abs((await read()).distance-start)<.001);
  }
  assert(counts.every(x=>x>=2&&x<=5),JSON.stringify(counts));
  await page.mouse.dblclick(...await aim("block/0/11"));await idle(3);
  await aim("matrix-center");
  for(const d of [6,12,24,40,60]){await page.mouse.wheel(0,d);await page.waitForTimeout(100);}
  assert.equal((await read()).level,3);
  for(let i=0;i<10&&(await read()).level===3;i++){await page.mouse.wheel(0,60);await tick();}
  await idle(2);
  const data=await page.evaluate(()=>{window.__gcNavDiagnostics.stopRecording();return JSON.parse(window.__gcNavDiagnostics.exportJson());});
  const changes=data.events.filter(e=>e.kind==="decision"&&e.semanticChanged);
  assert.equal(changes.filter(e=>e.lodAfter===4&&e.lodBefore===3).length,1);
  assert(!changes.some(e=>e.lodAfter===e.lodBefore));
  assert(!data.events.some(e=>e.outcome==="rejected"));
  assert(data.events.some(e=>e.kind==="marker"&&e.snapshot.canExpand));
  console.log("PASS v2 F8, near plane, KV, causal addressing, history, wheel, background vs object",counts);
}finally{await browser.close();}
