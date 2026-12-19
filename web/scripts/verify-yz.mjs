import { chromium } from "playwright";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, reducedMotion: "reduce" });
  page.on("pageerror", e => console.error(e));
  page.on("console", m => { if (m.type() === "error") console.error(m.text()); });
  for (const view of ["default", "L2-28", "top", "side", "x"]) {
    if (view === "L2-28") {
      await page.getByText("More", {exact:true}).click();
      await page.selectOption('[aria-label="Pick dimension"]', "28");
      await page.getByText("More", {exact:true}).click();
    } else {
      await page.goto(base + (view === "default" ? "" : "/?ortho=" + view));
      await page.locator("button.primary").click();
      await page.waitForFunction(() => window.__gcLast?.ok && window.__gcLast.sensitivityReady);
      // Resolve the dev server's actual R3F instance without shipping debug hooks.
      await page.evaluate(async () => {
        const source = await (await fetch("/src/scene/GlassScene.tsx")).text();
        const url = source.match(/from "([^"]+@react-three_fiber[^"]+)"/)[1];
        const { _roots } = await import(url);
        window.readScene = () => [..._roots.values()][0].store.getState();
      });
    }
    const expected = view === "default" ? 2048 : view === "L2-28" ? 32 : 0;
    await page.waitForFunction(n => {
      let count = 0, points = 0;
      window.readScene().scene.traverse(o => {
        if (o.geometry?.attributes.iStyle) count += o.geometry.instanceCount;
        if (o.isInstancedMesh) points += o.count;
      });
      return points === 640 && count === n;
    }, expected);
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    if (process.env.GC_SHOTS === "1") {
      await page.screenshot({path:fileURLToPath(new URL("../../.gc/yz-" + view + ".png",import.meta.url))});
    }
    const result = await page.evaluate(async view => {
      const { scene, camera, gl } = window.readScene();
      const { sensAt } = await import("/src/sensitivity.ts");
      const { a, b } = window.__gcLast;
      const max = Math.max(...[a.sensitivity,b.sensitivity,b.sensitivity.map((x,i)=>x-a.sensitivity[i])].map(arr=>Math.max(...arr.map(Math.abs))));
      scene.updateMatrixWorld(true);
      const points = [], panels = [], ribbons = [], samples = [];
      scene.traverse(o => {
        if (o.userData.gcNav?.kind === "panel" && o.geometry?.type === "BoxGeometry") panels.push(o);
        if (o.isInstancedMesh) points.push(o);
        if (o.geometry?.attributes.iStyle) ribbons.push(o);
      });
      let error = 0, projected = 0, styleError = 0, edges = 0;
      const check = (v, ref) => { error = Math.max(error,v.distanceTo(ref)); };
      const vector = (...args) => new camera.position.constructor(...args);
      const pos = (l,i) => vector((l-2)*2.03,(Math.floor(i/8)-3.5)*3.32/8,(i%8-3.5)*2.24/8);
      for (const [l,o] of panels.entries()) {
        check(vector().applyMatrix4(o.matrixWorld),pos(l,0).setY(0).setZ(0));
        check(vector(0,0,1).transformDirection(o.matrixWorld), vector(-1,0,0));
      }
      const world = [];
      for (const o of points) {
        const m = o.matrix.clone();
        for (let i=0;i<320;i++) {
          o.getMatrixAt(i,m);
          const v = vector().setFromMatrixPosition(m.premultiply(o.matrixWorld));
          check(v,pos(Math.floor(i/64),i%64));
          world[i] = v;
          if (view === "x") {
            const screen = v.clone().project(camera).setZ(0);
            projected = Math.max(projected,screen.distanceTo(world[i%64].clone().project(camera).setZ(0)));
          }
        }
      }
      const ids = new Map(world.map((p,i)=>[p.toArray().join(),i]));
      for (const o of ribbons) {
        const { iStart, iEnd, iStyle } = o.geometry.attributes;
        const id = (attr,i) => ids.get(vector().fromBufferAttribute(attr,i).applyMatrix4(o.matrixWorld).toArray().join());
        for(let i=0;i<o.geometry.instanceCount;i++) {
          const s=id(iStart,i), t=id(iEnd,i);
          if(s===undefined || t===undefined) throw Error("endpoint outside grid");
          const S=sensAt(a.sensitivity,s>>6,t>>6,s%64,t%64);
          styleError=Math.max(styleError,Math.abs(iStyle.getX(i)-Math.abs(S)/max));
          if(view==="L2-28") {
            if(s!==156 && t!==156) throw Error("wrong selection");
            const u=o.material.uniforms;
            const v=(Math.log1p(40*iStyle.getX(i))/Math.log(41))**u.uStrengthGamma.value;
            const E=(u.uCoreBright.value*u.uCoreOpacity.value+u.uGlowIntensity.value)*
              (u.uMinBright.value+(u.uMaxBright.value-u.uMinBright.value)*v)*u.uExposure.value;
            samples.push([s,t,S,E/(1+E)]);
          }
          edges++;
        }
      }
      // Measure isolated fragments with the actual shader, uniforms and blending.
      // Keep WASM-derived iStyle.x, equalize hue, disable depth overlap and motion.
      if (view === "L2-28") {
        const source = await (await fetch("/src/scene/GlassScene.tsx")).text();
        const T = await import(source.match(/from "([^"]+\/three\.js[^"]+)"/)[1]);
        const activeRibbon = ribbons.find((o) => o.geometry.instanceCount > 0) ?? ribbons[0];
        const geo = activeRibbon.geometry.clone();
        const mat = activeRibbon.material.clone();
        const height = 32 * samples.length;
        const target = new T.WebGLRenderTarget(65,height,{colorSpace:T.LinearSRGBColorSpace});
        const test = new T.Scene();
        test.background = new T.Color(0);
        const camera2 = new T.OrthographicCamera(-32.5,32.5,height,0,0.1,10);
        camera2.position.z = 2;
        mat.uniforms.uResolution.value.set(65,height);
        mat.uniforms.uAnimate.value = 0;
        for (let i=0;i<samples.length;i++) {
          const y = 32*i+16.5;
          geo.attributes.iStart.setXYZ(i,-30,y,0);
          geo.attributes.iControl.setXYZ(i,0,y,0);
          geo.attributes.iEnd.setXYZ(i,30,y,0);
          geo.attributes.iStyle.setZ(i,2);
        }
        const mesh = new T.Mesh(geo,mat);
        mesh.frustumCulled=false;
        test.add(mesh);
        const pixels = new Uint8Array(65*height*4);
        const prev = gl.getRenderTarget();
        try {
          gl.setRenderTarget(target);
          gl.render(test,camera2);
          gl.readRenderTargetPixels(target,0,0,65,height,pixels);
          samples.forEach((s,i)=>s.push(pixels[((32*i+16)*65+32)*4+1]));
        } finally {
          gl.setRenderTarget(prev);
          target.dispose(); geo.dispose(); mat.dispose();
        }
      }
      return {panels:panels.length,edges,error,projected,styleError,ortho:!!camera.isOrthographicCamera,max,samples};
    }, view);
    console.log(view,JSON.stringify(result));
    assert.equal(result.panels,5);
    assert.equal(result.edges,expected);
    assert.equal(result.ortho,expected===0);
    assert.ok(result.error<1e-6 && result.projected<1e-10 && result.styleError<1e-6);
    result.samples.sort((a,b)=>Math.abs(a[2])-Math.abs(b[2]));
    result.samples.forEach((s,i)=>assert.ok(s[3]<1 && (!i || s[3]>=result.samples[i-1][3])));
    result.samples.forEach((s,i)=>{
      // #2dd4bf, green channel decoded to linear light in the render target.
      const green = 255 * ((212/255 + 0.055)/1.055)**2.4;
      assert.ok(Math.abs(s[4] - green*s[3]) < 2);
      if (i) assert.ok(s[4] >= result.samples[i-1][4]);
    });
  }
} finally { await browser.close(); }
