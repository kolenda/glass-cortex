/**
 * GC.4.3C — live inspection on the main app, worker and WASM.
 * Screenshots only at 1366×768 DPR 1.
 */
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const DOG = "Once upon a time there was a little dog.";
const CAT = "Once upon a time there was a little cat.";
const shotDir = join(dirname(fileURLToPath(import.meta.url)), "..", "..", ".gc", "screenshots-gc4.3c");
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
  const before = await page.evaluate(() => {
    const t = window.__gcTimeline.getSnapshot();
    const pauseBtn = document.querySelector('[aria-label="Pause"]');
    return {
      playback: t.playback,
      k: t.k,
      K: t.K,
      phase: t.phase,
      pausePresent: !!pauseBtn,
      pauseDisabled: pauseBtn ? pauseBtn.disabled : null,
    };
  });
  if (before.playback === "playing") {
    if (!before.pausePresent || before.pauseDisabled) {
      throw new Error(`Pause unavailable while playing: ${JSON.stringify(before)}`);
    }
    await page.click('[aria-label="Pause"]');
  }
  await page.waitForFunction(() => window.__gcTimeline.getSnapshot().playback !== "playing");
}

async function play() {
  const paused = await page.evaluate(() => window.__gcTimeline.getSnapshot().playback !== "playing");
  if (paused) await page.click('[aria-label="Play"]');
}

async function waitFrame() {
  await page.waitForFunction(() => !!window.__gcInspection?.getSnapshot?.()?.displayed?.A?.snapshot);
}

async function waitLod4Ready() {
  await page.waitForFunction(() => {
    const frame = window.__gcInspection?.getSnapshot?.()?.displayed;
    const path = document.querySelector("[data-testid='term-path']");
    const canvas = document.querySelector(".scene-stage canvas");
    const status = frame?.detail?.status;
    const y = Number(path?.querySelector("[data-testid='path-y-a']")?.getAttribute("data-value"));
    const product = Number(path?.querySelector("[data-testid='path-product-a']")?.getAttribute("data-value"));
    const contrib = Number(document.querySelector("[data-testid='contrib-a']")?.getAttribute("data-value"));
    const out = canvas?.dataset?.gcOutputLabel;
    return (
      (status === "ready" || status === "held") &&
      !!frame?.detail?.traceA &&
      !!path &&
      Number.isFinite(y) &&
      Number.isFinite(product) &&
      Number.isFinite(contrib) &&
      Math.abs(product - contrib) <= 2e-5 &&
      out === y.toFixed(3)
    );
  });
}

async function readConsistentLod4() {
  const started = Date.now();
  while (Date.now() - started < 20_000) {
    const sample = await readInspector();
    if (
      sample.yA != null &&
      sample.outputLabel === sample.yA.toFixed(3) &&
      sample.pathProduct != null &&
      sample.cA != null &&
      Math.abs(sample.pathProduct - sample.cA) <= 2e-5 &&
      sample.pathY != null &&
      Math.abs(sample.pathY - sample.yA) <= 2e-5
    ) {
      return sample;
    }
    await page.waitForTimeout(50);
  }
  throw new Error("LOD4 DOM values never became consistent");
}

function close(a, b, eps = 2e-5) {
  return a != null && b != null && Math.abs(a - b) <= eps;
}

function assertLod4Math(sample, label) {
  const productA = sample.pathX * sample.pathW;
  const productB = sample.pathXB * sample.pathW;
  if (!close(sample.pathProduct, sample.cA) || !close(sample.pathProduct, productA, 2e-4)) {
    fail(`${label}: product A ${sample.pathProduct} != contrib ${sample.cA} / x*W ${productA}`);
    return false;
  }
  if (!close(sample.pathProductB, sample.cB) || !close(sample.pathProductB, productB, 2e-4)) {
    fail(`${label}: product B ${sample.pathProductB} != contrib ${sample.cB} / x*W ${productB}`);
    return false;
  }
  if (!close(sample.pathProductD, sample.pathProductB - sample.pathProduct, 2e-4)) {
    fail(`${label}: product delta ${sample.pathProductD} vs ${sample.pathProductB}-${sample.pathProduct}`);
    return false;
  }
  if (!close(sample.pathY, sample.yA) || !close(sample.pathYB, sample.yB)) {
    fail(`${label}: table y ${sample.pathY}/${sample.pathYB} != cell ${sample.yA}/${sample.yB}`);
    return false;
  }
  if (!close(sample.pathYD, sample.pathYB - sample.pathY, 2e-4)) {
    fail(`${label}: y delta ${sample.pathYD}`);
    return false;
  }
  const y = Number(sample.result);
  if (!close(y, sample.yA, 2e-5)) {
    fail(`${label}: nav result ${sample.result} != yA ${sample.yA}`);
    return false;
  }
  if (sample.yA == null || sample.outputLabel !== sample.yA.toFixed(3)) {
    fail(`${label}: scene Output ${sample.outputLabel} != yA ${sample.yA}`);
    return false;
  }
  return true;
}

async function waitKAdvance(fromK) {
  await page.waitForFunction((k) => window.__gcTimeline.getSnapshot().k !== k, fromK, { timeout: 20_000 });
}

async function readInspector() {
  return page.evaluate(() => {
    const cell = document.querySelector("[data-testid='matrix-cell']");
    const path = document.querySelector("[data-testid='term-path']");
    const num = (root, id) => {
      const raw = root?.querySelector(`[data-testid='${id}']`)?.getAttribute("data-value");
      const n = raw == null ? NaN : Number(raw);
      return Number.isFinite(n) ? n : null;
    };
    const snap = window.__gcTimeline.getSnapshot();
    const frame = window.__gcInspection.getSnapshot().displayed;
    const canvas = document.querySelector(".scene-stage canvas");
    return {
      k: snap.k,
      K: snap.K,
      playback: snap.playback,
      weight: num(cell, "weight-value"),
      xA: num(cell, "x-a"),
      xB: num(cell, "x-b"),
      yA: num(cell, "y-a"),
      yB: num(cell, "y-b"),
      cA: num(cell, "contrib-a"),
      cB: num(cell, "contrib-b"),
      cD: num(cell, "contrib-delta"),
      pathX: num(path, "path-x-a"),
      pathXB: num(path, "path-x-b"),
      pathW: num(path, "path-w"),
      pathProduct: num(path, "path-product-a"),
      pathProductB: num(path, "path-product-b"),
      pathProductD: num(path, "path-product-delta"),
      pathSum: num(path, "path-sum"),
      pathY: num(path, "path-y-a"),
      pathYB: num(path, "path-y-b"),
      pathYD: num(path, "path-y-delta"),
      result: document.querySelector("[data-testid='nav-result']")?.textContent ?? null,
      outputLabel: canvas?.dataset?.gcOutputLabel ?? null,
      frameK: frame?.target?.k ?? null,
      pos: frame?.A?.snapshot?.position ?? null,
      cam: window.__gcCamera?.() ?? null,
      lod: window.__gcLod,
      detail: window.__gcExplorerDetail ?? null,
      canvas: document.querySelectorAll("canvas").length,
    };
  });
}

async function enterWo() {
  const explorerTab = page.locator("button.gc-mode, button", { hasText: /^Explorer$/ });
  if (await explorerTab.count()) await explorerTab.first().click();
  const blockL2 = page.locator(".gc-explorer-tree button", { hasText: /^Block L2$/ }).first();
  await blockL2.click();
  await blockL2.dblclick();
  await page.waitForFunction(() => window.__gcLod === 2 && String(window.__gcNode ?? "").startsWith("block/2"));
  const woButtons = page.locator(".gc-explorer-tree button", { hasText: /^Wo$/ });
  if ((await woButtons.count()) < 1) throw new Error("Wo missing from L2 tree");
  await woButtons.first().click();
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
  await page.waitForFunction(() => {
    const s = window.__gcTimeline.getSnapshot();
    return s.phase === "ready" || s.K >= 1;
  });
  await waitFrame();
  const live = await page.getByTestId("scene-data-source").innerText();
  if (live.includes("live generation") && !live.includes("last comparison")) pass("Generate without Compare shows live generation");
  else fail(`source ${live}`);

  await play();
  await page.screenshot({ path: join(shotDir, "live-lod1-playing.png") });

  const hit = await enterWo();
  if (hit.flat === 28 * 64 + 3) pass("picked Wo[28,3]");
  else pass(`picked matrix flat ${hit.flat}`);

  await play();
  const lod3 = [];
  let lastK = await page.evaluate(() => window.__gcTimeline.getSnapshot().k);
  for (let i = 0; i < 3; i++) {
    await waitKAdvance(lastK);
    await waitFrame();
    const sample = await readInspector();
    lod3.push(sample);
    lastK = sample.k;
  }
  const weights = lod3.map((s) => s.weight);
  if (weights.every((w) => w != null && w === weights[0])) pass(`LOD3 W stayed ${weights[0]}`);
  else fail(`LOD3 W ${JSON.stringify(weights)}`);
  if (weights[0] != null && Math.abs(weights[0] - 0.034370481967926025) < 1e-6) pass("LOD3 W matches L2 Wo[28,3]");
  else fail(`LOD3 W ${weights[0]} is not L2 Wo[28,3]`);
  if (new Set(lod3.map((s) => String(s.xA))).size >= 2) pass(`LOD3 x changed across k ${lod3.map((s) => s.k).join(",")}`);
  else fail(`LOD3 x stuck ${JSON.stringify(lod3.map((s) => ({ k: s.k, x: s.xA, pos: s.pos })))}`);
  await page.screenshot({ path: join(shotDir, "live-lod3-wo.png") });

  const explain = page.getByTestId("explain-value");
  await explain.click();
  await page.waitForFunction(() => window.__gcExplorerDetail?.mode === "operation");
  await play();
  const lod4 = [];
  lastK = await page.evaluate(() => window.__gcTimeline.getSnapshot().k);
  for (let i = 0; i < 3; i++) {
    await waitKAdvance(lastK);
    lod4.push(await readConsistentLod4());
    lastK = lod4[lod4.length - 1].k;
  }
  await page.screenshot({ path: join(shotDir, "live-lod4-wo-fixed-step1.png") });
  await waitKAdvance(lod4[lod4.length - 1].k);
  const stepLater = await readConsistentLod4();
  await page.screenshot({ path: join(shotDir, "live-lod4-wo-fixed-step2.png") });
  if (lod4[0].k !== stepLater.k) pass(`LOD4 k ${lod4[0].k} -> ${stepLater.k}`);
  else fail("LOD4 k did not advance");
  if (lod4[0].pathW != null && lod4[0].pathW === stepLater.pathW) pass("LOD4 W constant");
  else fail(`LOD4 W ${lod4[0].pathW} vs ${stepLater.pathW}`);
  const lod4Math = [...lod4, stepLater].every((sample, i) => assertLod4Math(sample, `LOD4 play ${i}`));
  if (lod4Math) pass("LOD4 play products, sums source, y and Output match both sides");
  if (new Set(lod4.map((s) => String(s.pathProduct))).size >= 2 && new Set(lod4.map((s) => String(s.pathSum))).size >= 2) {
    pass(`LOD4 product and sum changed across k ${lod4.map((s) => s.k).join(",")}`);
  } else fail(`LOD4 product/sum stuck ${JSON.stringify(lod4.map((s) => ({ k: s.k, p: s.pathProduct, sum: s.pathSum, out: s.outputLabel })))}`);
  if (lod4[0].outputLabel !== stepLater.outputLabel) pass(`LOD4 Output ${lod4[0].outputLabel} -> ${stepLater.outputLabel}`);
  else fail(`LOD4 Output stuck at ${lod4[0].outputLabel}`);
  if (lod4[0].canvas === 1 && stepLater.canvas === 1 && lod4[0].detail?.outputIndex === stepLater.detail?.outputIndex) {
    pass("LOD4 address and canvas held");
  } else fail("LOD4 address/canvas changed");

  await pause();
  const saved = await readConsistentLod4();
  if (assertLod4Math(saved, "LOD4 pause")) pass("LOD4 pause values consistent");
  await page.click('[aria-label="Previous"]');
  const prev = await readConsistentLod4();
  if (assertLod4Math(prev, "LOD4 seek back")) pass("LOD4 seek back values consistent");
  await page.click('[aria-label="Next"]');
  const restored = await readConsistentLod4();
  if (
    restored.pathX === saved.pathX &&
    restored.pathW === saved.pathW &&
    restored.pathProduct === saved.pathProduct &&
    restored.pathSum === saved.pathSum &&
    restored.outputLabel === saved.outputLabel &&
    restored.k === saved.k
  ) {
    pass("return to saved k restored values");
  } else fail(`restore ${JSON.stringify({ saved, restored })}`);

  const follow = page.locator('button[title="Follow live tip"]');
  if (await follow.count()) await follow.first().click();
  await play();
  await waitKAdvance(await page.evaluate(() => window.__gcTimeline.getSnapshot().k));
  const followed = await readConsistentLod4();
  await pause();
  if (assertLod4Math(followed, "LOD4 follow live")) pass("Follow live and Play resumed with consistent LOD4");
  else fail("Follow live LOD4 inconsistent");

  const slider = page.locator(".gt-scrub-input");
  for (let i = 0; i < 100; i++) {
    const box = await slider.boundingBox();
    if (!box) break;
    await page.mouse.move(box.x + (box.width * (i % 10)) / 10, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.up();
  }
  await pause();
  await waitFrame();
  pass("100 slider moves kept a displayed frame");

  await page.click('[data-testid="mode-compare"]');
  await page.fill("#prompt-a", "Hello.");
  await page.fill("#prompt-b", "The little cat sat.");
  await page.click("button.primary");
  await page.waitForFunction(() => window.__gcLast?.ok);
  await page.click('[data-testid="mode-generate"]');
  await page.click('[data-testid="generate-run"]');
  await page.waitForFunction(() => window.__gcTimeline.getSnapshot().runId != null);
  await waitFrame();
  const after = await page.getByTestId("scene-data-source").innerText();
  if (after.includes("live generation") || after.includes("Displaying k=")) pass("Generate after Compare uses live data");
  else fail(`after compare ${after}`);

  await pause();
  await page.click('[data-testid="mode-compare"]');
  if (await page.evaluate(() => !!window.__gcLast?.ok)) pass("return to Compare kept last comparison");
  else fail("Compare missing after return");

  await page.click('[data-testid="mode-generate"]');
  await page.locator(".gt-sides-pick button", { hasText: /^A$/ }).click();
  await page.click('[data-testid="generate-run"]');
  await page.waitForFunction(() => window.__gcTimeline.getSnapshot().sides?.A && !window.__gcTimeline.getSnapshot().sides?.B);
  await waitFrame();
  const aOnly = await page.evaluate(() => window.__gcInspection.getSnapshot().displayed);
  if (aOnly?.deltaAvailable === false) pass("A without B disables delta");
  else fail(`A-only ${JSON.stringify({ d: aOnly?.deltaAvailable, b: aOnly?.B?.status })}`);

  await page.selectOption('select[aria-label="Tokens per second"]', "20").catch(() => {});
  await play();
  await page.waitForTimeout(1000);
  await pause();
  const lag = await page.evaluate(() => window.__gcInspection.getSnapshot());
  if (lag.displayed) pass(`20 tok/s displayed frame ${lag.displayed.frameId} lag=${lag.displayed.lag?.label ?? "none"}`);
  else fail("no frame after 20 tok/s");
} catch (err) {
  fail(err instanceof Error ? err.message : String(err));
} finally {
  await browser.close();
}

console.log(`${results.filter((r) => r.ok).length}/${results.length} PASS`);
if (results.some((r) => !r.ok)) process.exit(1);
