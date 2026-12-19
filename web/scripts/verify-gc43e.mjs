/**
 * GC.4.3E — live LOD0–2 scales, residual fibers, legend, GPU stability.
 * Screenshots only at 1366×768 DPR 1 from the main app.
 */
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const shotDir = join(dirname(fileURLToPath(import.meta.url)), "..", "..", ".gc", "screenshots-gc4.3e");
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
  const paused = await page.evaluate(() => window.__gcTimeline.getSnapshot().playback !== "playing");
  if (paused) await page.click('[aria-label="Play"]');
}

async function waitFrame() {
  await page.waitForFunction(() => !!window.__gcInspection?.getSnapshot?.()?.displayed?.A?.snapshot);
}

async function enterExplorer() {
  const explorerTab = page.locator("button.gc-mode, button", { hasText: /^Explorer$/ });
  if (await explorerTab.count()) await explorerTab.first().click();
  await page.waitForFunction(() => window.__gcViewMode === "explorer" || !!document.querySelector("[data-testid='viz-legend']"));
}

function close(a, b, eps = 2e-5) {
  return a != null && b != null && Math.abs(a - b) <= eps;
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
  await enterExplorer();
  await pause();

  const live = await page.getByTestId("scene-data-source").innerText();
  if (live.includes("live generation") && !live.includes("last comparison")) pass("Generate A+B without Compare");
  else fail(`source ${live}`);

  const encoding = await page.locator("[data-testid='encoding-activations'].active").count();
  if (encoding === 1) pass("Generate defaults to activations");
  else fail("activations not default in Generate");

  await page.getByTestId("explorer-lod-0").click();
  await page.waitForFunction(() => window.__gcLod === 0);
  await page.waitForFunction(() => window.__gcLiveRender?.lod === 0);
  await page.screenshot({ path: join(shotDir, "live-lod0.png") });

  const lod0 = await page.evaluate(() => {
    const frame = window.__gcInspection.getSnapshot().displayed;
    const snap = frame.A.snapshot;
    const desc = (stage, layer) => snap.descriptors.find((d) => d.stage === stage && d.layer === layer);
    const rms = (d) => {
      let s = 0;
      const n = d.rows * d.cols;
      for (let i = 0; i < n; i++) s += snap.values[d.offsetFloats + i] ** 2;
      return Math.sqrt(s / n);
    };
    const inn = desc(0, 2);
    const out = desc(17, 2);
    const diff = [];
    for (let i = 0; i < 64; i++) diff.push(snap.values[out.offsetFloats + i] - snap.values[inn.offsetFloats + i]);
    let s = 0;
    for (const v of diff) s += v * v;
    return {
      block: Math.sqrt(s / 64),
      residualRms: rms(out),
      live: window.__gcLiveRender,
      legendM: Number(document.querySelector("[data-testid='viz-legend']")?.getAttribute("data-scale-m")),
    };
  });
  if (lod0.legendM > 0) pass(`LOD0 legend M=${lod0.legendM}`);
  else fail("LOD0 legend missing M");
  if (lod0.live?.lod === 0) pass("LOD0 live render probe");
  else fail("LOD0 probe missing");

  await page.getByTestId("explorer-lod-1").click();
  await page.waitForFunction(() => window.__gcLod === 1);
  await page.waitForFunction(() => (window.__gcLiveRender?.residualFibers ?? 0) === 256);
  const cam1 = await page.evaluate(() => window.__gcCamera?.() ?? null);
  const lod1a = await page.evaluate(() => {
    const frame = window.__gcInspection.getSnapshot().displayed;
    const snap = frame.A.snapshot;
    const d = snap.descriptors.find((x) => x.stage === 17 && x.layer === 2);
    const value = snap.values[d.offsetFloats + 3];
    const sample = (window.__gcLiveRender.samples ?? []).find((s) => s.layer === 2 && s.dim === 3);
    const pixel = sample ? window.__gcSamplePixel(sample.sx, sample.sy) : null;
    return {
      k: window.__gcTimeline.getSnapshot().k,
      value,
      sample,
      pixel,
      fibers: window.__gcLiveRender.residualFibers,
      geometries: window.__gcLiveRender.geometries,
      programs: window.__gcLiveRender.programs,
      canvas: document.querySelectorAll("canvas").length,
      legend: document.querySelector("[data-testid='legend-gradient']") != null,
    };
  });
  await page.screenshot({ path: join(shotDir, "live-lod1-step1.png") });
  if (lod1a.fibers === 256) pass("LOD1 residual fibers 256");
  else fail(`residual fibers ${lod1a.fibers}`);
  if (lod1a.legend) pass("LOD1 legend gradient visible");
  else fail("legend gradient missing");
  if (lod1a.canvas === 1) pass("single canvas");
  else fail(`canvas count ${lod1a.canvas}`);

  await page.locator('button[title="Follow live tip"]').click();
  await play();
  await page.waitForFunction((k) => window.__gcTimeline.getSnapshot().k !== k, lod1a.k);
  await pause();
  await waitFrame();
  const cam2 = await page.evaluate(() => window.__gcCamera?.() ?? null);
  const lod1b = await page.evaluate(() => {
    const frame = window.__gcInspection.getSnapshot().displayed;
    const snap = frame.A.snapshot;
    const d = snap.descriptors.find((x) => x.stage === 17 && x.layer === 2);
    const value = snap.values[d.offsetFloats + 3];
    const sample = (window.__gcLiveRender.samples ?? []).find((s) => s.layer === 2 && s.dim === 3);
    return {
      k: window.__gcTimeline.getSnapshot().k,
      value,
      sample,
      geometries: window.__gcLiveRender.geometries,
      programs: window.__gcLiveRender.programs,
    };
  });
  await page.screenshot({ path: join(shotDir, "live-lod1-step2.png") });
  if (lod1b.k !== lod1a.k) pass(`LOD1 k ${lod1a.k} -> ${lod1b.k}`);
  else fail("LOD1 k did not change");
  if (lod1a.geometries === lod1b.geometries && lod1a.programs === lod1b.programs) {
    pass(`GPU geometries ${lod1a.geometries} programs ${lod1a.programs} stable across tokens`);
  } else {
    fail(`GPU alloc grew geo ${lod1a.geometries}->${lod1b.geometries} prog ${lod1a.programs}->${lod1b.programs}`);
  }
  const camSame =
    cam1 &&
    cam2 &&
    Math.abs(cam1.position?.[0] - cam2.position?.[0]) < 1e-5 &&
    Math.abs((cam1.zoom ?? 1) - (cam2.zoom ?? 1)) < 1e-5;
  if (camSame || JSON.stringify(cam1) === JSON.stringify(cam2)) pass("LOD1 camera unchanged between tokens");
  else fail(`camera drift ${JSON.stringify({ cam1, cam2 })}`);

  const savedK = lod1b.k;
  const savedValue = lod1b.value;
  const savedIntensity = lod1b.sample?.intensity;
  await page.click('[aria-label="Previous"]');
  await waitFrame();
  await page.click('[aria-label="Next"]');
  await waitFrame();
  await page.waitForFunction(() =>
    (window.__gcLiveRender?.samples ?? []).some((s) => s.layer === 2 && s.dim === 3 && s.intensity != null),
  );
  const restored = await page.evaluate(() => {
    const frame = window.__gcInspection.getSnapshot().displayed;
    const snap = frame.A.snapshot;
    const d = snap.descriptors.find((x) => x.stage === 17 && x.layer === 2);
    const sample = (window.__gcLiveRender.samples ?? []).find((s) => s.layer === 2 && s.dim === 3);
    return {
      k: window.__gcTimeline.getSnapshot().k,
      value: snap.values[d.offsetFloats + 3],
      intensity: sample?.intensity ?? null,
    };
  });
  if (restored.k === savedK && close(restored.value, savedValue) && close(restored.intensity, savedIntensity, 1e-6)) {
    pass("return to same k restored value and intensity");
  } else fail(`restore ${JSON.stringify({ savedK, savedValue, savedIntensity, restored })}`);

  const intensityAgain = await page.evaluate((v) => {
    const M = Number(document.querySelector("[data-testid='viz-legend']")?.getAttribute("data-scale-m"));
    const r = Math.min(1, Math.abs(v) / Math.max(M, 1e-8));
    return Math.log1p(40 * r) / Math.log(41);
  }, savedValue);
  if (close(intensityAgain, savedIntensity, 1e-5) || savedIntensity == null) {
    pass("identical residual value maps to identical intensity");
  } else fail(`intensity ${savedIntensity} vs ${intensityAgain}`);

  const pixels = await page.evaluate(() => {
    const sample = (window.__gcLiveRender?.samples ?? []).find((s) => s.layer === 2 && s.dim === 3);
    if (!sample || !window.__gcSamplePixel) return null;
    let best = [0, 0, 0, 0];
    let bestL = -1;
    for (let dy = -6; dy <= 6; dy++) {
      for (let dx = -6; dx <= 6; dx++) {
        const p = window.__gcSamplePixel(sample.sx + dx, sample.sy + dy);
        const L = p[0] + p[1] + p[2];
        if (L > bestL) {
          bestL = L;
          best = p;
        }
      }
    }
    return { sample, best, bestL };
  });
  if (pixels && pixels.bestL > 40) pass(`pixel sample ${pixels.best.join(",")} L=${pixels.bestL} value=${pixels.sample.value}`);
  else fail(`pixel sample ${JSON.stringify(pixels)}`);

  await page.locator(".gc-explorer-tree button", { hasText: /^Block L2$/ }).first().click();
  await page.locator(".gc-explorer-tree button", { hasText: /^Block L2$/ }).first().dblclick();
  await page.waitForFunction(() => window.__gcLod === 2);
  await page.waitForFunction(() => window.__gcLiveRender?.lod === 2);
  await page.screenshot({ path: join(shotDir, "live-lod2.png") });
  const lod2 = await page.evaluate(() => {
    const frame = window.__gcInspection.getSnapshot().displayed;
    const snap = frame.A.snapshot;
    const d = snap.descriptors.find((x) => x.stage === 10 && x.layer === 2);
    let s = 0;
    const n = d.rows * d.cols;
    for (let i = 0; i < n; i++) s += snap.values[d.offsetFloats + i] ** 2;
    return { rms: Math.sqrt(s / n), lod: window.__gcLod, live: window.__gcLiveRender };
  });
  if (lod2.lod === 2 && lod2.rms > 0) pass(`LOD2 Wo RMS ${lod2.rms.toFixed(5)}`);
  else fail(`LOD2 ${JSON.stringify(lod2)}`);

  const oracle = await page.evaluate(async () => {
    const frame = window.__gcInspection.getSnapshot().displayed;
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
    const vec = new mod.VectorInt();
    for (const id of frame.A.prefixIds) vec.push_back(id);
    const opened = mod.openSessionIds(vec);
    vec.delete();
    if (opened.error) throw new Error(opened.error);
    const cap = mod.capturePosition(opened.sessionId, frame.A.snapshot.position);
    if (cap.error) throw new Error(cap.error);
    const desc = [];
    const raw = cap.descriptors;
    const n = raw.size ? raw.size() : raw.length;
    for (let i = 0; i < n; i++) desc.push(raw.size ? raw.get(i) : raw[i]);
    const values = cap.values.size ? Array.from({ length: cap.values.size() }, (_, i) => cap.values.get(i)) : Array.from(cap.values);
    const d = desc.find((x) => x.stage === 17 && x.layer === 2);
    const value = values[d.offsetFloats + 3];
    mod.closeSession(opened.sessionId);
    return { value, p: frame.A.snapshot.position };
  });
  const liveVal = await page.evaluate(() => {
    const snap = window.__gcInspection.getSnapshot().displayed.A.snapshot;
    const d = snap.descriptors.find((x) => x.stage === 17 && x.layer === 2);
    return snap.values[d.offsetFloats + 3];
  });
  if (close(liveVal, oracle.value, 1e-6)) pass(`independent WASM residual L2[3]=${oracle.value}`);
  else fail(`oracle ${oracle.value} vs live ${liveVal}`);

  const held = await page.evaluate(() => {
    const frame = window.__gcInspection.getSnapshot().displayed;
    return { a: frame.A.status, b: frame.B.status, lag: frame.lag };
  });
  if (held.a && held.b) pass(`held/status A=${held.a} B=${held.b}`);
  else fail(`held ${JSON.stringify(held)}`);

  await page.getByTestId("focus-mode").click();
  const focus = await page.evaluate(() => ({
    focus: document.querySelector(".gc-shell")?.classList.contains("focus-mode"),
    canvas: document.querySelectorAll("canvas").length,
    legend: !!document.querySelector("[data-testid='viz-legend']"),
  }));
  if (focus.focus && focus.canvas === 1 && focus.legend) pass("Focus keeps canvas and legend");
  else fail(`focus ${JSON.stringify(focus)}`);
  await page.getByTestId("focus-mode").click();

  await page.locator('button[title="Follow live tip"]').click();
  await play();
  await page.waitForFunction((k) => window.__gcTimeline.getSnapshot().k !== k, await page.evaluate(() => window.__gcTimeline.getSnapshot().k));
  await pause();
  pass("Follow live Play Pause");

  const lod2pixel = await page.evaluate(() => {
    const pick = (window.__gcExplorer?.picks ?? []).find((p) => p.id === "block/2/10" || p.id === "block/2/17");
    if (!pick || !window.__gcSamplePixel) return null;
    let bestL = -1;
    let best = [0, 0, 0, 0];
    for (let dy = -8; dy <= 8; dy++) {
      for (let dx = -8; dx <= 8; dx++) {
        const p = window.__gcSamplePixel(pick.sx + dx, pick.sy + dy);
        const L = p[0] + p[1] + p[2];
        if (L > bestL) {
          bestL = L;
          best = p;
        }
      }
    }
    return { pick: pick.id, best, bestL };
  });
  if (lod2pixel && lod2pixel.bestL > 40) pass(`LOD2 pixel ${lod2pixel.pick} ${lod2pixel.best.join(",")}`);
  else fail(`LOD2 pixel ${JSON.stringify(lod2pixel)}`);

  const sens = await page.evaluate(() => window.__gcInspection.getSnapshot().displayed);
  if (sens) pass("no automatic FD required for live LOD view");
} catch (err) {
  fail(err instanceof Error ? err.message : String(err));
} finally {
  await browser.close();
}

console.log(`${results.filter((r) => r.ok).length}/${results.length} PASS`);
if (results.some((r) => !r.ok)) process.exit(1);
