/**
 * GC.IO.3R1 embedding lookup screenshots at 1366×768 DPR 1.
 */
import assert from "node:assert/strict";
import { chromium } from "playwright";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { launchOptions, observeWorker } from "./gc43-contract.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const shotDir = join(process.env.GC_CAPTURE_DIR ?? join(root, ".gc", "IO"), "GC.IO.3R1");
mkdirSync(shotDir, { recursive: true });

const base = process.env.GC_URL ?? "http://127.0.0.1:5173/";

const browser = await chromium.launch(launchOptions);
const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
await page.route("**/inference.worker.ts*", async (route) => {
  const response = await route.fetch();
  const body = (await response.text()).replace(
    "mod = await loadModule();",
    "mod = await loadModule(); self.count = () => mod.forwardCount();",
  );
  await route.fulfill({ response, body });
});
// Expose the live scene only inside this capture session.
await page.route("**/EmbeddingLookup3D.tsx*", async route => {
  const response = await route.fetch();
  const src = await response.text();
  const url = src.match(/from "([^"]+\/three\.js[^"]*)"/)[1];
  const body = 'import * as THREE from "' + url + '";\n' + src.replace(
    "const { camera, size, scene } = useThree();",
    "const { camera, size, scene, gl } = useThree(); window.probe = { scene, gl, THREE };"
  );
  await route.fulfill({ response, body });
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

function embedState() {
  return page.evaluate(() => window.__gcEmbedState);
}

function sceneStats() {
  return page.evaluate(() => ({
    draws: window.__gcSceneStats?.drawCalls ?? null,
    triangles: window.__gcSceneStats?.triangles ?? null,
    debug: window.__gcEmbedDebug ?? null,
    camera: window.__gcEmbedCamera ?? null,
    canvasEpoch: window.__gcCanvasEpoch ?? null,
  }));
}

const forwardsReady = await workerCount();

await page.getByTestId("open-embedding").click();
await page.waitForSelector('[data-testid="embedding-chrome"]');
await page.waitForFunction(() => window.__gcEmbedState?.matrixReady === true);
await page.waitForFunction(() => window.__gcEmbedDebug?.transformer === false);
await page.waitForTimeout(500);
await shot("01-overview.png");
const overviewStats = await sceneStats();

const matrixCheck = await page.evaluate(() => {
  const { scene, gl, THREE: T } = window.probe;
  const mesh = scene.getObjectByName("nav-embedding").children.find(o => o.material?.uniforms?.uMap);
  const mat = mesh.material;
  const tex = mat.uniforms.uMap.value;
  const weights = Array.from(tex.image.data);
  const target = new T.WebGLRenderTarget(64, 512);
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
  camera.position.z = 2;
  const plane = new T.Mesh(new T.PlaneGeometry(2, 2), mat);
  const old = gl.getRenderTarget();
  gl.setRenderTarget(target);
  gl.render(plane, camera);
  gl.setRenderTarget(old);
  const pixels = new Uint8Array(64 * 512 * 4);
  gl.readRenderTargetPixels(target, 0, 0, 64, 512, pixels);
  target.dispose();
  plane.geometry.dispose();
  const M = mat.uniforms.uMax.value;
  let maxError = 0;
  weights.forEach((v, i) => {
    const row = i >> 6, col = i % 64;
    const intensity = Math.log1p(40 * Math.abs(v) / M) / Math.log(41);
    const rgb = intensity < 0.06 ? [0.08,0.10,0.14] :
      (v >= 0 ? [0.176,0.831,0.749] : [0.984,0.749,0.141]).map(c => c * (0.18 + 0.82 * intensity));
    rgb.forEach((c,k) => {
      if (row === 419) c = c * 0.78 + [0.98,0.86,0.42][k] * 0.22;
      const actual = pixels[4 * ((511-row)*64 + col) + k];
      maxError = Math.max(maxError, Math.abs(actual - Math.round(c * 0.97 * 255)));
    });
  });
  return { weights, M, maxError, flipY: tex.flipY, mipmaps: tex.generateMipmaps,
    nearest: tex.magFilter === T.NearestFilter && tex.minFilter === T.NearestFilter };
});
const { weights, ...sampling } = matrixCheck;
console.log(sampling);
const mean = xs => xs.reduce((a,b) => a+b, 0) / xs.length;
function stats(xs) {
  const avg = mean(xs);
  return { mean: avg, std: Math.sqrt(mean(xs.map(x => (x-avg)**2))), min: Math.min(...xs), max: Math.max(...xs) };
}
function group(first, last) {
  const rows = Array.from({length: last-first+1}, (_,i) => weights.slice((first+i)*64,(first+i+1)*64));
  const norms = rows.map(r => Math.hypot(...r));
  const cos = [];
  let identicalPairs = 0;
  rows.forEach((r,i) => {
    for(let k=0;k<i;k++) {
      if(r.every((v,j) => v === rows[k][j])) identicalPairs++;
      if(norms[i]*norms[k]) cos.push(r.reduce((a,v,j) => a+v*rows[k][j],0)/(norms[i]*norms[k]));
    }
  });
  const dimensions = Array.from({length:64}, (_,j) => stats(rows.map(r => r[j])));
  return { first, last, values: stats(rows.flat()), norms: stats(norms), dimensions,
    dimensionStd: stats(dimensions.map(d=>d.std)), identicalPairs, cosine: cos.length ? mean(cos) : null, definedPairs: cos.length };
}
const groups = [group(0,2),group(3,258),group(259,511)];
const paths = () => page.evaluate(() => {
  const result = [];
  window.probe.scene.traverse(o => {
    if(o.isLine2 && o.material.linewidth === 3) {
      const { instanceStart: a, instanceEnd: b } = o.geometry.attributes;
      result.push([[a.getX(0),a.getY(0),a.getZ(0)],[b.getX(0),b.getY(0),b.getZ(0)]]);
    }
  });
  return result;
});
async function choose(j) {
  await page.evaluate(dim => window.__gcEmbedDim(dim), j);
  await page.waitForFunction(dim => window.__gcEmbedDebug?.dim === dim, j);
  await page.waitForTimeout(300);
}
await choose(38);
await shot("02-full-path.png");
const reference = await paths();
await choose(7);
assert.notDeepEqual(await paths(), reference);
await choose(null);
assert.deepEqual(await paths(), []);
await choose(38);
await page.getByTestId("embed-matrix-detail").click();
await page.waitForTimeout(350);
await page.getByTestId("embed-focus-matrix").click();
await page.waitForTimeout(500);
await page.locator(".glass-canvas canvas").first().hover();
await page.mouse.wheel(0,-175);
await page.mouse.move(10,10);
await page.waitForTimeout(300);
await shot("03-cell.png");
const detail = await paths();
await page.getByTestId("embed-focus-vector").click();
await page.waitForTimeout(450);
await page.locator(".glass-canvas canvas").first().hover();
await page.mouse.wheel(0,-870);
await page.mouse.move(10,10);
await page.waitForTimeout(400);
await shot("04-to-l0.png");
await page.getByTestId("embed-matrix-overview").click();
await page.getByTestId("embed-fit").click();
await page.waitForTimeout(400);
await page.evaluate(() => window.__gcEmbedNudge?.(12, 6));
await page.waitForTimeout(450);
await shot("07-rotated.png");
await page.getByTestId("embed-fit").click();
const afterCached = await workerCount();
const test1 = await embedState();

await page.locator(".gc-side-toggle button", { hasText: /^Δ$/ }).click();
await page.waitForTimeout(400);
await shot("06-delta-identical-p6.png");
const test1Delta = await embedState();

await page.locator('.token-strip[data-side="A"] button').nth(2).click();
await page.locator('.token-strip[data-side="B"] button').nth(2).click();
await page.waitForFunction(() => {
  const d = window.__gcInspection?.getSnapshot?.()?.displayed;
  return d?.A?.snapshot?.position === 2 && d?.B?.snapshot?.position === 2;
});
await page.evaluate(() => {
  window.__gcEmbedSelectPrompt?.("A", 2);
  window.__gcEmbedSelectPrompt?.("B", 2);
  window.__gcEmbedDim?.(38);
});
await page.waitForFunction(() => window.__gcEmbedState?.idA === 400 && window.__gcEmbedState?.idB === 280);
await page.waitForTimeout(450);
await shot("05-delta-different-p2.png");
const test2 = await embedState();

await page.locator(".gc-side-toggle button", { hasText: /^A$/ }).click();
await page.getByTestId("embed-matrix-overview").click();
await page.evaluate(() => {
  window.__gcEmbedSelectVocab?.(269);
  window.__gcEmbedDim?.(null);
});
await page.waitForFunction(() => window.__gcEmbedState?.idA === 269 && window.__gcEmbedState?.posA == null);
await page.getByTestId("embed-fit").click();
await page.waitForTimeout(450);

const test4 = await embedState();

await page.evaluate(() => {
  window.__gcEmbedSelectPrompt?.("A", 6);
  window.__gcEmbedSelectPrompt?.("B", 6);
  window.__gcEmbedDim?.(null);
});
await page.getByTestId("embed-matrix-overview").click();
await page.getByTestId("embed-fit").click();
await page.waitForTimeout(400);


await page.getByRole("complementary", { name: "Explorer tree" }).getByRole("button", { name: "Vocabulary" }).click();
await page.waitForSelector('[data-testid="vocabulary-chrome"]');
await page.evaluate(() => window.__gcVocabSelect?.(419));
await page.getByRole("button", { name: "Embedding row" }).click();
await page.waitForSelector('[data-testid="embedding-chrome"]');
await page.evaluate(() => window.__gcEmbedDim?.(38));
await page.waitForFunction(() => window.__gcEmbedState?.dim === 38);
const beforeL0 = await embedState();
await page.getByRole("button", { name: "Block L0 input" }).click();
await page.waitForFunction(() => window.__gcNode === "block/0/0");
await page.getByTitle("Previous view").click();
await page.waitForSelector('[data-testid="embedding-chrome"]');
await page.waitForTimeout(400);
const afterBack = await embedState();
const afterNav = await workerCount();
const navStats = await sceneStats();

const maxAbs = (a, b) => {
  if (!a || !b || a.length !== b.length) return null;
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};
const delta = (b, a) => (a && b ? b.map((v, i) => v - a[i]) : null);

const operands = [test1,test2].map(t => ["A","B"].map(side => {
  const id = t["id"+side], flat = id*64+38;
  assert.deepEqual(t["row"+side], weights.slice(id*64,id*64+64));
  assert.deepEqual(t["l0"+side], t["row"+side]);
  return {side, id, flat, value: weights[flat], captured: t["l0"+side][38]};
}));
const report = {
  sampling, groups, operands, reference, detail,
  forwardsReady,
  afterCached,
  afterNav,
  cachedForwardDelta: afterCached != null && forwardsReady != null ? afterCached - forwardsReady : null,
  test1: {
    idA: test1?.idA,
    idB: test1?.idB,
    posA: test1?.posA,
    identicalEmbed: maxAbs(test1?.rowA, test1?.rowB),
    embedVsL0A: maxAbs(test1?.rowA, test1?.l0A),
    embedVsL0B: maxAbs(test1?.rowB, test1?.l0B),
    dim38: test1?.rowA?.[38] ?? null,
    cell: test1?.cell419_38 ?? null,
    l0_38: test1?.l0A?.[38] ?? null,
  },
  test1Delta: {
    identicalEmbed: maxAbs(test1Delta?.rowA, test1Delta?.rowB),
    deltaMax: maxAbs(delta(test1Delta?.rowB, test1Delta?.rowA), Array(64).fill(0)),
  },
  test2: {
    idA: test2?.idA,
    idB: test2?.idB,
    dim: test2?.dim,
    delta38: test2?.rowA && test2?.rowB ? test2.rowB[38] - test2.rowA[38] : null,
    deltaMax: maxAbs(test2?.rowB, test2?.rowA),
  },
  test4: {
    idA: test4?.idA,
    posA: test4?.posA,
    l0StatusA: test4?.l0StatusA,
    rowLen: test4?.rowA?.length ?? 0,
  },
  test5: {
    beforeL0,
    afterBack,
    restored:
      afterBack?.idA === beforeL0?.idA &&
      afterBack?.dim === beforeL0?.dim &&
      afterBack?.open === true,
  },
  overviewStats,
  navStats,
};

writeFileSync(join(shotDir, "measurements.json"), JSON.stringify(report, null, 2));
console.log({ operands, reference, detail });
assert.deepEqual(operands.flat().map(o=>o.flat),[26854,26854,25638,17958]);
assert.equal(report.test1.dim38,0.04161382094025612);
assert.equal(report.test1Delta.deltaMax,0);
assert.equal(report.test2.delta38,0.07596506550908089);
assert.equal(report.cachedForwardDelta,0);
assert.equal(test4.l0A,null);
assert.equal(test4.idA,269);
assert.ok(report.test5.restored);
assert.ok(sampling.nearest && !sampling.flipY && !sampling.mipmaps && sampling.maxError <= 2);
// Independent cell-center projection and 8×8 row-major reshape for j=38.
for (const [actual, y] of [[reference, (0.5-419.5/512)*3.55], [detail, (0.5-24.5/48)*4.25]]) {
  const x = 0.18 + (38.5/64-0.5)*2.72;
  const embed = [3.95+2.5*0.21, 0.58-0.105, 0.28];
  const l0 = [6.62+2.5*0.21, 0.58-0.105, 0.28];
  const expected = [[x,y,0.02],embed,embed,l0].flat();
  assert.equal(actual.length,2);
  actual.flat(2).forEach((value,i) => assert.ok(Math.abs(value-expected[i]) < 1e-6));
}
await browser.close();
