/**
 * GC.4.3F — live LOD3/LOD4, oracle, GPU probe, frozen-upload negative test.
 * Screenshots only at 1366×768 DPR 1 from the main app.
 */
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const shotDir = join(dirname(fileURLToPath(import.meta.url)), "..", "..", ".gc", "screenshots-gc4.3f");
mkdirSync(shotDir, { recursive: true });

const results = [];
function pass(detail) {
  results.push({ ok: true, detail });
  console.log(`PASS ${detail}`);
}
function fail(detail) {
  results.push({ ok: false, detail });
  console.error(`FAIL ${detail}`);
}

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
page.setDefaultTimeout(90_000);
page.on("dialog", (d) => d.accept());

function close(a, b, eps = 2e-5) {
  return a != null && b != null && Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= eps;
}

async function waitReady() {
  await page.waitForFunction(() => {
    const loading = document.body.innerText.includes("Loading WASM");
    return !loading && window.__gcTimeline?.getSnapshot?.()?.vocabSize === 512;
  });
}

async function pause() {
  const playing = await page.evaluate(() => window.__gcTimeline.getSnapshot().playback === "playing");
  if (playing) await page.click('[aria-label="Pause"]');
  await page.waitForFunction(() => window.__gcTimeline.getSnapshot().playback !== "playing");
}

async function play() {
  const snap = await page.evaluate(() => window.__gcTimeline.getSnapshot());
  if (snap.playback === "playing") return;
  const playBtn = page.locator('[aria-label="Play"]');
  if (await playBtn.isDisabled()) {
    const follow = page.locator('button[title="Follow live tip"]');
    if (await follow.count()) await follow.first().click();
  }
  if (await playBtn.isDisabled()) return;
  await playBtn.click();
}

async function waitFrame() {
  await page.waitForFunction(() => !!window.__gcInspection?.getSnapshot?.()?.displayed?.A?.snapshot);
}

async function waitKAdvance(fromK) {
  await page.waitForFunction((k) => window.__gcTimeline.getSnapshot().k !== k, fromK, { timeout: 20_000 });
}

async function settleDraw({ matchGpu = true } = {}) {
  await page.waitForTimeout(220);
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  if (!matchGpu) return;
  await page.waitForFunction(() => {
    const frame = window.__gcInspection?.getSnapshot?.()?.displayed;
    const canvas = document.querySelector(".scene-stage canvas");
    const gpu = window.__gcLod34Gpu?.();
    if (!frame || !canvas) return false;
    return String(canvas.dataset.gcFrameId ?? "") === String(frame.frameId) && (!gpu || gpu.frameId == null || gpu.frameId === frame.frameId);
  }, null, { timeout: 15_000 });
}

async function readLive() {
  return page.evaluate(() => {
    const cell = document.querySelector("[data-testid='matrix-cell']");
    const path = document.querySelector("[data-testid='term-path']");
    const num = (root, id) => {
      const raw = root?.querySelector(`[data-testid='${id}']`)?.getAttribute("data-value");
      const n = raw == null ? NaN : Number(raw);
      return Number.isFinite(n) ? n : null;
    };
    const frame = window.__gcInspection.getSnapshot().displayed;
    const canvas = document.querySelector(".scene-stage canvas");
    const gpu = window.__gcLod34Gpu?.() ?? null;
    return {
      k: window.__gcTimeline.getSnapshot().k,
      frameId: frame?.frameId ?? null,
      canvasFrame: canvas?.dataset?.gcFrameId ?? null,
      inspectorFrame: document.querySelector("[data-testid='address']")?.getAttribute("data-frame-id") ?? null,
      weight: num(cell, "weight-value"),
      xA: num(cell, "x-a"),
      xB: num(cell, "x-b"),
      yA: num(cell, "y-a"),
      yB: num(cell, "y-b"),
      cA: num(cell, "contrib-a"),
      cB: num(cell, "contrib-b"),
      cD: num(cell, "contrib-delta"),
      pathX: num(path, "path-x-a"),
      pathW: num(path, "path-w"),
      pathProduct: num(path, "path-product-a"),
      pathSum: num(path, "path-sum"),
      pathY: num(path, "path-y-a"),
      pathYB: num(path, "path-y-b"),
      pathYD: num(path, "path-y-delta"),
      outputLabel: canvas?.dataset?.gcOutputLabel ?? null,
      temporalLabel: canvas?.dataset?.gcTemporalLabel ?? null,
      gpu,
      cam: window.__gcCamera?.() ?? null,
      lod: window.__gcLod,
      detail: window.__gcExplorerDetail ?? null,
      canvas: document.querySelectorAll("canvas").length,
      idsA: frame?.A?.prefixIds ?? null,
      idsB: frame?.B?.prefixIds ?? null,
      pA: frame?.A?.snapshot?.position ?? null,
      pB: frame?.B?.snapshot?.position ?? null,
      parentA: frame?.parentA?.status ?? null,
    };
  });
}

async function oracleFor(sample) {
  return page.evaluate(async (s) => {
    const scriptUrl = new URL("/wasm/glass-cortex.js?v=gc4.1-gen-v1", location.origin).href;
    const imported = await import(scriptUrl);
    const create = imported.default ?? imported.createGlassCortexModule;
    const mod = await create({
      locateFile: (p) => (p.endsWith(".wasm") ? new URL("/wasm/glass-cortex.wasm?v=gc4.1-gen-v1", location.origin).href : p),
    });
    const [modelBuf, tokBuf] = await Promise.all([
      fetch("/models/stories260K/stories260K.bin").then((r) => r.arrayBuffer()),
      fetch("/models/stories260K/tok512.bin").then((r) => r.arrayBuffer()),
    ]);
    const mp = mod._malloc(modelBuf.byteLength);
    const tp = mod._malloc(tokBuf.byteLength);
    mod.HEAPU8.set(new Uint8Array(modelBuf), mp);
    mod.HEAPU8.set(new Uint8Array(tokBuf), tp);
    const err = mod.initEngine(mp, modelBuf.byteLength, tp, tokBuf.byteLength);
    mod._free(mp);
    mod._free(tp);
    if (err) throw new Error(String(err));
    const f32 = Math.fround;
    const capture = (ids, p) => {
      const vec = new mod.VectorInt();
      for (const id of ids) vec.push_back(id);
      const opened = mod.openSessionIds(vec);
      vec.delete();
      if (opened.error) throw new Error(opened.error);
      const cap = mod.capturePosition(opened.sessionId, p);
      if (cap.error) throw new Error(cap.error);
      const desc = [];
      const raw = cap.descriptors;
      const n = raw.size ? raw.size() : raw.length;
      for (let i = 0; i < n; i++) desc.push(raw.size ? raw.get(i) : raw[i]);
      const values = cap.values.size ? Array.from({ length: cap.values.size() }, (_, i) => cap.values.get(i)) : Array.from(cap.values);
      mod.closeSession(opened.sessionId);
      return { desc, values };
    };
    const side = (ids, p) => {
      const { desc, values } = capture(ids, p);
      const xin = desc.find((d) => d.stage === 9 && d.layer === 2);
      const yout = desc.find((d) => d.stage === 10 && d.layer === 2);
      const x = values[xin.offsetFloats + 3];
      const y = values[yout.offsetFloats + 28];
      const tile = mod.readWeightTile(6, 2, 28, 29, 0, 64);
      const wrow = tile.data;
      const W = [];
      const nW = wrow.size ? wrow.size() : wrow.length;
      for (let i = 0; i < nW; i++) W.push(wrow.size ? wrow.get(i) : wrow[i]);
      const xs = [];
      for (let i = 0; i < 64; i++) xs.push(values[xin.offsetFloats + i]);
      const terms = [];
      const prefixes = [0];
      let sum = f32(0);
      for (let i = 0; i < 64; i++) {
        const prod = f32(f32(xs[i]) * f32(W[i]));
        terms.push(prod);
        sum = f32(sum + prod);
        prefixes.push(sum);
      }
      return { x, y, W: W[3], c: terms[3], terms, prefixes, sum, xs };
    };
    const A = side(s.idsA, s.pA);
    const B = s.idsB && s.pB != null ? side(s.idsB, s.pB) : null;
    const parentA = s.pA > 0 ? side(s.idsA.slice(0, s.pA), s.pA - 1) : null;
    return {
      A,
      B,
      parentA,
      dC: B ? B.c - A.c : null,
      dY: B ? B.y - A.y : null,
      dX: B ? B.x - A.x : null,
      dtY: parentA ? A.y - parentA.y : null,
    };
  }, sample);
}

async function enterWoDuringPlay() {
  const explorerTab = page.locator("button.gc-mode, button", { hasText: /^Explorer$/ });
  if (await explorerTab.count()) await explorerTab.first().click();
  const blockL2 = page.locator(".gc-explorer-tree button", { hasText: /^Block L2$/ }).first();
  await blockL2.click();
  await blockL2.dblclick();
  await page.waitForFunction(() => window.__gcLod === 2 && String(window.__gcNode ?? "").startsWith("block/2"));
  await page.locator(".gc-explorer-tree button", { hasText: /^Wo$/ }).first().click();
  await page.waitForFunction(() => window.__gcNode === "block/2/10");
  await page.getByTestId("open-matrix-lod3").click();
  await page.waitForFunction(() => window.__gcExplorerDetail?.mode === "matrix");
  await page.waitForFunction(() => window.__gcExplorer?.detail?.pickSx != null);
  const hit = await page.evaluate(() => {
    const canvas = document.querySelector(".scene-stage canvas");
    const d = window.__gcExplorer.detail;
    const box = canvas.getBoundingClientRect();
    return { x: box.x + d.pickSx, y: box.y + d.pickSy, flat: d.pickFlat };
  });
  await page.mouse.click(hit.x, hit.y);
  await page.waitForSelector("[data-testid='matrix-cell']");
  return hit;
}

try {
  await page.goto(`${base}/`, { waitUntil: "domcontentloaded" });
  await waitReady();
  await page.click('[data-testid="mode-generate"]');
  await page.waitForSelector(".gc-gen-timeline");
  await page.locator(".gt-sides-pick button", { hasText: "A+B" }).click();
  await page.click(".gt-sampler-trigger");
  await page.waitForSelector(".gt-sampler-pop");
  const maxInput = page.locator(".gt-sampler-fields input").nth(3);
  if (await maxInput.count()) await maxInput.fill("128");
  await page.click(".gt-sampler-trigger");
  await page.selectOption('select[aria-label="Tokens per second"]', "2").catch(() => {});
  await page.click('[data-testid="generate-run"]');
  await page.waitForFunction(() => window.__gcTimeline.getSnapshot().K >= 1);
  await waitFrame();
  const live = await page.getByTestId("scene-data-source").innerText();
  if (live.includes("live generation") && !live.includes("last comparison")) pass("Generate A+B without Compare");
  else fail(`source ${live}`);

  await play();
  const hit = await enterWoDuringPlay();
  if (hit.flat === 28 * 64 + 3) pass("picked Wo[28,3] during Play");
  else fail(`picked flat ${hit.flat}`);

  const lod3 = [];
  let lastK = await page.evaluate(() => window.__gcTimeline.getSnapshot().k);
  for (let i = 0; i < 3; i++) {
    await waitKAdvance(lastK);
    await waitFrame();
    lod3.push(await readLive());
    lastK = lod3[lod3.length - 1].k;
  }
  if (lod3.every((s) => s.weight != null && s.weight === lod3[0].weight)) pass(`LOD3 W stayed ${lod3[0].weight}`);
  else fail(`LOD3 W ${JSON.stringify(lod3.map((s) => s.weight))}`);
  if (new Set(lod3.map((s) => String(s.xA))).size >= 2) pass(`LOD3 x changed ${lod3.map((s) => s.k).join(",")}`);
  else fail(`LOD3 x stuck ${JSON.stringify(lod3.map((s) => s.xA))}`);
  if (lod3.every((s) => s.canvas === 1 && s.detail?.outputIndex == null)) pass("LOD3 canvas and address held");
  await pause();
  await waitFrame();
  await settleDraw();
  const lod3paused = await readLive();

  const lod3oracle = await oracleFor(lod3paused);
  if (close(lod3paused.weight, lod3oracle.A.W, 1e-6) && close(lod3paused.xA, lod3oracle.A.x, 1e-6) && close(lod3paused.cA, lod3oracle.A.c, 1e-5)) {
    pass(`LOD3 oracle W/x/c ${lod3oracle.A.W} ${lod3oracle.A.x} ${lod3oracle.A.c}`);
  } else fail(`LOD3 oracle ${JSON.stringify({ live: lod3paused, oracle: lod3oracle.A })}`);
  if (lod3oracle.B && close(lod3paused.cD, lod3oracle.dC, 1e-5)) pass("LOD3 Δc matches independent B−A");
  else fail(`LOD3 delta ${lod3paused.cD} vs ${lod3oracle.dC}`);

  const gpu3 = lod3paused.gpu;
  if (gpu3 && gpu3.lod === 3 && close(gpu3.weight, lod3oracle.A.W, 1e-5) && close(gpu3.x, lod3oracle.A.x, 1e-5)) {
    pass("LOD3 GPU probe matches oracle W/x");
  } else fail(`LOD3 GPU ${JSON.stringify(gpu3)} oracle x=${lod3oracle.A.x}`);
  if (String(lod3paused.frameId) === String(lod3paused.canvasFrame) && String(lod3paused.frameId) === String(lod3paused.inspectorFrame)) {
    pass(`LOD3 frameId ${lod3paused.frameId} canvas/inspector/store`);
  } else fail(`LOD3 frame mismatch ${JSON.stringify({ f: lod3paused.frameId, c: lod3paused.canvasFrame, i: lod3paused.inspectorFrame })}`);

  const pix3 = await page.evaluate(() => {
    const d = window.__gcExplorer?.detail;
    if (!d || !window.__gcSamplePixel) return null;
    let bestL = -1;
    let best = [0, 0, 0, 0];
    for (let dy = -8; dy <= 8; dy++) {
      for (let dx = -8; dx <= 8; dx++) {
        const p = window.__gcSamplePixel(d.pickSx + dx, d.pickSy + dy);
        const L = p[0] + p[1] + p[2];
        if (L > bestL) {
          bestL = L;
          best = p;
        }
      }
    }
    return { best, bestL };
  });
  if (pix3 && pix3.bestL > 30) pass(`LOD3 pixel ${pix3.best.join(",")} L=${pix3.bestL}`);
  else fail(`LOD3 pixel ${JSON.stringify(pix3)}`);

  await page.getByTestId("explain-value").click();
  await page.waitForFunction(() => window.__gcExplorerDetail?.mode === "operation");
  await page.locator('button[title="Follow live tip"]').click();
  await play();
  const lod4 = [];
  lastK = await page.evaluate(() => window.__gcTimeline.getSnapshot().k);
  for (let i = 0; i < 3; i++) {
    await waitKAdvance(lastK);
    await waitFrame();
    await page.waitForFunction(() => {
      const path = document.querySelector("[data-testid='term-path']");
      const y = Number(path?.querySelector("[data-testid='path-y-a']")?.getAttribute("data-value"));
      const canvas = document.querySelector(".scene-stage canvas");
      return Number.isFinite(y) && canvas?.dataset?.gcOutputLabel === y.toFixed(3);
    });
    lod4.push(await readLive());
    lastK = lod4[lod4.length - 1].k;
  }
  if (lod4[0].pathW === lod4[2].pathW) pass("LOD4 W constant");
  else fail(`LOD4 W ${lod4[0].pathW} vs ${lod4[2].pathW}`);
  if (new Set(lod4.map((s) => String(s.pathProduct))).size >= 2 && new Set(lod4.map((s) => String(s.pathSum))).size >= 2) {
    pass(`LOD4 product and sum changed ${lod4.map((s) => s.k).join(",")}`);
  } else fail(`LOD4 stuck ${JSON.stringify(lod4.map((s) => ({ k: s.k, p: s.pathProduct, sum: s.pathSum })))}`);

  const camA = lod4[0].cam;
  await pause();
  await settleDraw();
  const step1 = await readLive();
  await page.locator('button[title="Follow live tip"]').click();
  await play();
  await page.waitForFunction((k) => window.__gcTimeline.getSnapshot().k !== k || window.__gcTimeline.getSnapshot().playback !== "playing", step1.k, { timeout: 20_000 });
  await pause();
  await settleDraw();
  const step2 = await readLive();
  const camB = step2.cam;
  const camSame =
    camA &&
    camB &&
    Math.abs((camA.position?.[0] ?? 0) - (camB.position?.[0] ?? 0)) < 1e-5 &&
    Math.abs((camA.zoom ?? 1) - (camB.zoom ?? 1)) < 1e-5;
  if (camSame || JSON.stringify(camA) === JSON.stringify(camB)) pass("LOD4 camera unchanged between screenshots");
  else fail(`LOD4 camera drift ${JSON.stringify({ camA, camB })}`);

  const o4 = await oracleFor(step2);
  if (close(step2.pathW, o4.A.W, 1e-6) && close(step2.pathX, o4.A.x, 1e-6) && close(step2.pathProduct, o4.A.c, 1e-5)) {
    pass("LOD4 oracle W/x/c");
  } else fail(`LOD4 oracle live ${JSON.stringify({ w: step2.pathW, x: step2.pathX, c: step2.pathProduct })} vs ${JSON.stringify(o4.A)}`);
  if (close(step2.pathSum, o4.A.prefixes[4], 1e-5) || close(step2.pathY, o4.A.y, 1e-5)) pass(`LOD4 prefix/y oracle y=${o4.A.y}`);
  else fail(`LOD4 y ${step2.pathY} vs ${o4.A.y} sum ${step2.pathSum}`);
  if (step2.gpu && step2.gpu.lod === 4 && close(step2.gpu.c, o4.A.c, 1e-4) && close(step2.gpu.weight, o4.A.W, 1e-5)) {
    pass("LOD4 GPU probe matches oracle");
  } else fail(`LOD4 GPU ${JSON.stringify(step2.gpu)}`);
  if (String(step2.frameId) === String(step2.canvasFrame) && step2.outputLabel === Number(step2.pathY).toFixed(3)) {
    pass("LOD4 frameId and Output label");
  } else fail(`LOD4 labels ${JSON.stringify({ f: step2.frameId, c: step2.canvasFrame, out: step2.outputLabel, y: step2.pathY })}`);

  const saved = step2;
  await page.click('[aria-label="Previous"]');
  await waitFrame();
  await settleDraw();
  const prev = await readLive();
  if (prev.k === saved.k - 1 || prev.k < saved.k) pass(`Seek back k=${prev.k}`);
  else fail(`seek back ${prev.k} from ${saved.k}`);
  await page.locator('button[title="Follow live tip"]').click();
  await play();
  const afterFollow = await page.evaluate(() => window.__gcTimeline.getSnapshot());
  if (afterFollow.playback === "playing" || afterFollow.k === afterFollow.K) {
    if (afterFollow.playback === "playing") await waitKAdvance(afterFollow.k);
    await pause();
    pass("Follow live and Play resumed");
  } else fail(`Follow live ${JSON.stringify(afterFollow)}`);

  await pause();
  await waitFrame();
  await settleDraw();
  const plain = await readLive();
  const oPlain = await oracleFor(plain);
  await page.screenshot({ path: join(shotDir, "live-lod4.png") });
  if (close(plain.pathY, oPlain.A.y, 1e-5) && close(plain.pathYB, oPlain.B?.y, 1e-5) && close(plain.pathYD, oPlain.dY, 1e-5)) {
    pass(`LOD4 DOM yA/yB/Δ ${plain.pathY} ${plain.pathYB} ${plain.pathYD}`);
  } else fail(`LOD4 DOM ${JSON.stringify({ yA: plain.pathY, yB: plain.pathYB, d: plain.pathYD, o: oPlain })}`);
  if (plain.outputLabel === Number(plain.pathY).toFixed(3)) pass(`LOD4 Output 3D ${plain.outputLabel} matches yA`);
  else fail(`LOD4 Output ${plain.outputLabel} != yA ${plain.pathY}`);

  const camPlain = plain.cam;
  const kPlain = plain.k;
  await page.getByTestId("overlay-temporal").click();
  await waitFrame();
  await settleDraw();
  const temporal = await readLive();
  const oTemp = await oracleFor(temporal);
  await page.screenshot({ path: join(shotDir, "live-lod4-temporal.png") });
  const temporalBtn = await page.getByTestId("overlay-temporal").getAttribute("aria-checked");
  if (temporalBtn === "true") pass("Δt overlay enabled");
  else fail("Δt overlay not active");
  if (temporal.k === kPlain) pass(`temporal screenshot same k=${temporal.k}`);
  else fail(`temporal k changed ${kPlain} -> ${temporal.k}`);
  const camTemp = temporal.cam;
  const camHeld =
    camPlain &&
    camTemp &&
    Math.abs((camPlain.position?.[0] ?? 0) - (camTemp.position?.[0] ?? 0)) < 1e-5 &&
    Math.abs((camPlain.zoom ?? 1) - (camTemp.zoom ?? 1)) < 1e-5;
  if (camHeld || JSON.stringify(camPlain) === JSON.stringify(camTemp)) pass("temporal screenshot same camera");
  else fail(`temporal camera drift ${JSON.stringify({ camPlain, camTemp })}`);
  if (close(temporal.pathY, oTemp.A.y, 1e-5) && close(temporal.pathYB, oTemp.B?.y, 1e-5) && close(temporal.pathYD, oTemp.dY, 1e-5)) {
    pass("temporal DOM keeps current yA/yB/Δ");
  } else fail(`temporal DOM ${JSON.stringify({ yA: temporal.pathY, yB: temporal.pathYB, d: temporal.pathYD })}`);
  if (temporal.outputLabel === Number(temporal.pathY).toFixed(3)) pass(`temporal Output 3D remains yA ${temporal.outputLabel}`);
  else fail(`temporal Output ${temporal.outputLabel} replaced current yA ${temporal.pathY}`);
  if (oTemp.dtY != null && temporal.temporalLabel === oTemp.dtY.toFixed(3)) {
    pass(`Δt label ${temporal.temporalLabel} = y(p)-y(parent) oracle ${oTemp.dtY}`);
  } else fail(`Δt ${temporal.temporalLabel} vs oracle ${oTemp.dtY} parent=${temporal.parentA}`);
  if (temporal.gpu && close(temporal.gpu.y, oTemp.A.y, 1e-4)) pass("temporal GPU probe keeps current y");
  else fail(`temporal GPU y ${temporal.gpu?.y} vs ${oTemp.A.y}`);

  await page.click('[aria-label="Previous"]');
  await waitFrame();
  await settleDraw();
  const temporalPrev = await readLive();
  const oPrev = await oracleFor(temporalPrev);
  if (temporalPrev.outputLabel === Number(temporalPrev.pathY).toFixed(3) && oPrev.dtY != null && temporalPrev.temporalLabel === oPrev.dtY.toFixed(3)) {
    pass(`seek back keeps yA and Δt at k=${temporalPrev.k}`);
  } else fail(`seek back temporal ${JSON.stringify({ out: temporalPrev.outputLabel, y: temporalPrev.pathY, dt: temporalPrev.temporalLabel, oracle: oPrev.dtY })}`);
  await page.click('[aria-label="Next"]');
  await waitFrame();
  await settleDraw();

  await page.getByTestId("overlay-none").click();
  await pause();
  await page.click('[aria-label="Previous"]');
  await waitFrame();
  await settleDraw();
  const beforeFreeze = await readLive();
  await page.evaluate(() => window.__gcSetFreezeGpuUpload?.(true));
  await page.click('[aria-label="Next"]');
  await waitFrame();
  await settleDraw({ matchGpu: false });
  const frozen = await readLive();
  const inspectorMoved = frozen.xA !== beforeFreeze.xA || frozen.pathProduct !== beforeFreeze.pathProduct || frozen.k !== beforeFreeze.k;
  const gpuStuck =
    frozen.gpu &&
    beforeFreeze.gpu &&
    frozen.gpu.x === beforeFreeze.gpu.x &&
    frozen.gpu.c === beforeFreeze.gpu.c &&
    frozen.gpu.weight === beforeFreeze.gpu.weight;
  if (inspectorMoved && gpuStuck && frozen.gpu?.frozen) {
    pass("frozen GPU upload detected despite live store/inspector");
  } else {
    fail(`negative freeze ${JSON.stringify({ inspectorMoved, gpuStuck, before: beforeFreeze.gpu, after: frozen.gpu, x0: beforeFreeze.xA, x1: frozen.xA })}`);
  }
  await page.evaluate(() => window.__gcSetFreezeGpuUpload?.(false));
  await page.click('[aria-label="Previous"]');
  await waitFrame();
  await page.click('[aria-label="Next"]');
  await waitFrame();
  await settleDraw();
  const restored = await readLive();
  const oR = await oracleFor(restored);
  if (restored.gpu && !restored.gpu.frozen && close(restored.gpu.x, oR.A.x, 1e-4)) pass("GPU upload restored and matches oracle");
  else fail(`restore GPU ${JSON.stringify(restored.gpu)} vs ${oR.A.x}`);

  const legend = await page.evaluate(() => {
    const el = document.querySelector("[data-testid='viz-legend']");
    const box = el?.getBoundingClientRect();
    return { open: el?.getAttribute("data-legend-open"), w: box?.width ?? 0, h: box?.height ?? 0 };
  });
  if (legend.open === "0" && legend.w < 280) pass(`compact legend ${Math.round(legend.w)}×${Math.round(legend.h)}`);
  else fail(`legend ${JSON.stringify(legend)}`);
} catch (err) {
  fail(err instanceof Error ? err.message : String(err));
} finally {
  await browser.close();
}

console.log(`${results.filter((r) => r.ok).length}/${results.length} PASS`);
if (results.some((r) => !r.ok)) process.exit(1);
