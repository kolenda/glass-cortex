import assert from 'node:assert/strict';
import { chromium } from 'playwright';
const b = await chromium.launch({args:['--enable-webgl']});
const p = await b.newPage({viewport:{width:1366,height:768}});
p.setDefaultTimeout(90000);
await p.addInitScript(() => {
  const desc = Object.getOwnPropertyDescriptor(Worker.prototype, 'onmessage');
  window.r1 = { delay: false, saved: null, posts: [], responses: [] };
  const post = Worker.prototype.postMessage;
  Worker.prototype.postMessage = function(m,...rest) { if (m.type==='analyzeDifferences') r1.posts.push(m); return post.call(this,m,...rest); };
  Object.defineProperty(Worker.prototype, 'onmessage', { configurable:true, get:desc.get, set(fn) {
    return desc.set.call(this, e => {
      if(e.data?.type==='analyzeDifferences') {
        r1.responses.push(e.data);
        if(r1.delay) { r1.saved=()=>fn.call(this,e); r1.delay=false; return; }
      }
      fn.call(this,e);
    });
  }});
});
try {
 await p.goto('http://127.0.0.1:5183/?gcProbe=1',{waitUntil:'domcontentloaded'});
 await p.waitForFunction(()=>window.__gcLast?.ok && window.__gcInspection?.getSnapshot().displayed?.A.snapshot, null,{timeout:180000});
 const labels=await p.evaluate(async()=>{
   const {presentationState}=await import('/src/inspection/presentationState.ts');
   const {InspectionDataSource}=await import('/src/inspection/InspectionDataSource.tsx');
   const React=(await import('/node_modules/.vite/deps/react.js')).default;
   const {createRoot}=(await import('/node_modules/.vite/deps/react-dom_client.js')).default;
   const {flushSync}=(await import('/node_modules/.vite/deps/react-dom.js')).default;
   const frame=window.__gcInspection.getSnapshot().displayed;
   const held={...frame,target:{...frame.target,k:8},lag:{...frame.lag,displayedK:5,requestedK:8,label:'old'},A:{...frame.A,status:'held'},B:{...frame.B,status:'held'}};
   const state={...window.__gcInspection.getSnapshot(),requested:{...frame.target,k:9}};
   const ready={...frame,target:{...frame.target,k:9},lag:{...frame.lag,displayedK:9,requestedK:9,label:null},A:{...frame.A,status:'ready'},B:{...frame.B,status:'ready'}};
   const el=document.createElement('div'); document.body.append(el); const root=createRoot(el);
   const result=['scene','inspector'].map(surface=>[held,ready].map(f=>{
     flushSync(()=>root.render(React.createElement(InspectionDataSource,{surface,shellMode:'generate',generateLive:true,hasCompare:true,state:presentationState(state,f)})));
     return el.textContent;
   }));
   flushSync(()=>root.unmount()); el.remove(); return result;
 });
 for(const [held,ready] of labels){assert.match(held,/k=5.*k=9/);assert.doesNotMatch(ready,/Displaying k=/);}
 console.log('PASS scene and inspector held 5 -> 9 -> ready');
 await p.locator('.scene-stage[data-presentation-covered="false"]').waitFor({timeout:180000});
 await p.getByRole('button',{name:'Differences',exact:true}).click();
 const panel=p.getByTestId('difference-panel'); await panel.waitFor();
 const status=panel.locator('.gc-inspector-meta').first();
 async function settled(){await p.waitForFunction(()=>{const e=document.querySelector('[data-testid="difference-panel"] .gc-inspector-meta'); return e && /hits .*compared/.test(e.textContent);},null,{timeout:180000});}
 await settled();
 for (const metric of ['activation','signFlip']) {
   await p.getByLabel('Difference metric').selectOption(metric); await settled();
   for(const field of ['diff-row','diff-col']) {
     await p.getByTestId('diff-row').fill(''); await p.getByTestId('diff-col').fill('');
     await p.getByTestId(field).fill('0');
     await panel.getByRole('button',{name:'Update'}).click(); await settled();
     const data=await p.evaluate(()=>({post:r1.posts.at(-1), response:r1.responses.findLast(x=>x.requestId===r1.posts.at(-1).requestId)}));
     assert.equal(data.post.filters.col,0);
     assert.ok(data.response.report.hits.every(h=>h.target.outputIndex===0), `${metric} ${field}`);
     console.log('PASS filter',metric,field,data.response.report.hits.length);
   }
 }
 for(const [metric,index] of [['logit',269],['probability',269],['attention',1],['score',1]]) {
   await p.getByLabel('Difference metric').selectOption(metric); await settled();
   assert.equal(await p.getByTestId('diff-col').isDisabled(),true);
   await p.getByTestId('diff-row').fill(String(index));
   await panel.getByRole('button',{name:'Update'}).click(); await settled();
   const data=await p.evaluate(()=>({post:r1.posts.at(-1),response:r1.responses.findLast(x=>x.requestId===r1.posts.at(-1).requestId)}));
   assert.equal(data.post.filters.row,index);
   assert.ok(data.response.report.hits.length>0, metric);
   assert.ok(data.response.report.hits.every(h=>(h.target.outputIndex ?? h.target.t)===index),metric);
   console.log('PASS scalar filter',metric,index);
 }
 const block=p.locator('.gc-explorer-tree button', {hasText:/^Block L2$/}).first();
 await block.click(); await block.dblclick();
 await p.waitForFunction(()=>window.__gcLod===2);
 await p.locator('.gc-explorer-tree button',{hasText:/^Wo$/}).first().click();
 await p.waitForFunction(()=>window.__gcNode==='block/2/10');
 await p.locator('.scene-stage[data-presentation-covered="false"]').waitFor();
 await p.getByRole('button',{name:'Differences',exact:true}).click();
 await panel.waitFor();
 await p.getByLabel('Difference scope').selectOption('component');
 await p.getByLabel('Difference metric').selectOption('activation'); await settled();
 for (const metric of ['activation','signFlip']) {
   await p.getByLabel('Difference metric').selectOption(metric);
   for (const scope of ['model','block','component','tensor']) {
     await p.getByLabel('Difference scope').selectOption(scope);
     await p.getByTestId('diff-col').fill('3');
     await panel.getByRole('button',{name:'Update'}).click(); await settled();
     const d=await p.evaluate(async ({metric,scope})=>{
       const post=r1.posts.at(-1), response=r1.responses.findLast(x=>x.requestId===post.requestId);
       const expected=await window.__gcInspectHarness.analyzeDifferences({sessionA:post.sessionA,sessionB:post.sessionB,positionA:post.positionA,positionB:post.positionB,runId:post.runId,metrics:[metric],filters:{col:3},limit:1000,layer:scope==='model'?undefined:2,stage:scope==='component'||scope==='tensor'?9:undefined});
       return {post,response,expected};
     },{metric,scope});
     assert.equal(d.post.layer,scope==='model'?undefined:2,`${metric} ${scope} layer`);
     assert.equal(d.post.stage,scope==='component'||scope==='tensor'?9:undefined,`${metric} ${scope} stage`);
     assert.ok(d.response.report.hits.every(h=>h.target.outputIndex===3));
     assert.deepEqual(d.response.report.hits.map(h=>h.address),d.expected.hits.slice(0,50).map(h=>h.address));
     const all=d.response.report.hits.map(h=>h.address);
     while(await p.getByTestId('diff-next').isEnabled()) {
       await p.getByTestId('diff-next').click(); await settled();
       const page=await p.evaluate(()=>r1.responses.findLast(x=>x.requestId===r1.posts.at(-1).requestId).report.hits);
       assert.ok(page.every(h=>h.target.outputIndex===3)); all.push(...page.map(h=>h.address));
     }
     assert.deepEqual(all,d.expected.hits.map(h=>h.address),`${metric} ${scope} all pages`);
     if(metric==='activation') assert.ok(d.expected.hits.length>0);
     console.log('PASS scope',metric,scope,d.expected.hits.length);
   }
 }
 await p.getByLabel('Difference scope').selectOption('component');
 await p.getByLabel('Difference metric').selectOption('activation'); await settled();
 await p.getByTestId('diff-row').fill('28'); await p.getByTestId('diff-col').fill('');
 await panel.getByRole('button',{name:'Update'}).click(); await settled();
 const outputOnly=await p.evaluate(()=>({post:r1.posts.at(-1),response:r1.responses.findLast(x=>x.requestId===r1.posts.at(-1).requestId)}));
 assert.equal(outputOnly.post.stage,10);
 assert.ok(outputOnly.response.report.hits.length>0 && outputOnly.response.report.hits.every(h=>h.target.outputIndex===28));
 await p.getByTestId('diff-row').fill(''); await p.getByTestId('diff-col').fill('3');
 await panel.getByRole('button',{name:'Update'}).click(); await settled();
 let inputOnly=await p.evaluate(()=>({post:r1.posts.at(-1),response:r1.responses.findLast(x=>x.requestId===r1.posts.at(-1).requestId)}));
 assert.equal(inputOnly.post.stage,9);
 assert.ok(inputOnly.response.report.hits.length>0 && inputOnly.response.report.hits.every(h=>h.target.outputIndex===3));
 await p.getByTestId('diff-row').fill('28'); await p.getByTestId('diff-col').fill('3');
 await panel.getByRole('button',{name:'Update'}).click(); await settled();
 let wo=await p.evaluate(()=>({post:r1.posts.at(-1),response:r1.responses.findLast(x=>x.requestId===r1.posts.at(-1).requestId)}));
 assert.equal(wo.post.stage,9); assert.equal(wo.post.filters.col,3);
 assert.ok(wo.response.report.hits.length>0 && wo.response.report.hits.every(h=>h.target.outputIndex===3));
 await p.getByLabel('Difference metric').selectOption('contribution'); await settled();
 await p.getByTestId('diff-row').fill('28'); await p.getByTestId('diff-col').fill('3');
 await panel.getByRole('button',{name:'Update'}).click(); await settled();
 wo=await p.evaluate(()=>({post:r1.posts.at(-1),response:r1.responses.findLast(x=>x.requestId===r1.posts.at(-1).requestId)}));
 assert.equal(wo.post.stage,10); assert.equal(wo.post.filters.row,28); assert.equal(wo.post.filters.col,3);
 assert.ok(wo.response.report.hits.length>0 && wo.response.report.hits.every(h=>h.target.outputIndex===28 && h.target.termIndex===3));
 console.log('PASS Wo[28,3] activation input and contribution');
 await p.getByTestId('diff-row').fill(''); await p.getByTestId('diff-col').fill('');
 await p.getByLabel('Difference scope').selectOption('block');
 await p.getByLabel('Difference metric').selectOption('activation'); await settled();
 const used=p.getByTestId('diff-used-by').first(); await used.waitFor();
 const capture=async()=>({metric:await p.getByLabel('Difference metric').inputValue(),row:await p.getByTestId('diff-row').inputValue(),col:await p.getByTestId('diff-col').inputValue(),status:await status.innerText(),hits:await p.getByTestId('diff-hit').allTextContents(),prev:await p.getByTestId('diff-prev').isEnabled(),next:await p.getByTestId('diff-next').isEnabled()});
 const before=await capture();
 await p.evaluate(()=>{r1.delay=true}); await used.click();
 await p.waitForFunction(()=>!!r1.saved,null,{timeout:180000});
 await p.locator('button[title="Previous view"]').click();
 await p.waitForFunction(()=>document.querySelector('[aria-label="Difference metric"]')?.value==='activation');
 assert.deepEqual(await capture(),before);
 await p.evaluate(()=>{r1.saved(); r1.saved=null}); await p.waitForTimeout(500);
 assert.deepEqual(await capture(),before);
 await panel.getByRole('button',{name:'Update'}).click(); await settled();
 assert.equal(await p.getByLabel('Difference metric').inputValue(),'activation');
 console.log('PASS delayed Used by / Back / Update');
} finally { await b.close(); }
