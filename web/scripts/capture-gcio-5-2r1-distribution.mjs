/**
 * GC.IO.5.2R1 distribution refinement screenshots at 1366×768 DPR 1.
 */
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { launchOptions, observeWorker } from "./gc43-contract.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const shotDir = join(process.env.GC_CAPTURE_DIR ?? join(root, ".gc", "IO"), "GC.IO.5.2R1");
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

await page.waitForFunction(() => typeof window.__gcOpenDistribution === "function");
await page.locator('.token-strip[data-side="A"] button').nth(6).click();
await page.locator('.token-strip[data-side="B"] button').nth(6).click();
await page.waitForFunction(() => {
  const d = window.__gcInspection?.getSnapshot?.()?.displayed;
  return d?.A?.snapshot?.position === 6 && d?.B?.snapshot?.position === 6;
});

async function openStage(stage) {
  await page.evaluate((s) => window.__gcOpenDistribution?.(s), stage);
  await page.waitForSelector('[data-testid="distribution-chrome"]');
  await page.waitForFunction(() => window.__gcDistPainted === 512);
  await page.waitForTimeout(450);
}

function workerCount() {
  const worker = page.workers().find((w) => w.url().includes("inference"));
  return worker ? worker.evaluate(() => self.count?.() ?? null) : Promise.resolve(null);
}

async function shot(name) {
  await page.screenshot({ path: join(shotDir, name) });
}

function camera() {
  return page.evaluate(() => window.__gcDistCamera);
}

await openStage("logits");
const forwardsReady = await workerCount();
await shot("01-logits-perspective.png");

await openStage("softmax");
await page.evaluate(() => window.__gcDistScale?.("linear"));
await page.waitForFunction(() => document.querySelector("[data-testid='dist-visual-scale']")?.textContent?.includes("linear"));
await page.waitForTimeout(400);
await shot("02-softmax-a-linear.png");
const camA = await camera();

await page.locator(".gc-side-toggle button", { hasText: /^B$/ }).click();
await page.waitForFunction(() => window.__gcDistDebug?.side === "B");
await page.waitForTimeout(350);
const camB = await camera();
await shot("03-softmax-b-linear.png");

await page.locator(".gc-side-toggle button", { hasText: /^A$/ }).click();
await page.waitForFunction(() => window.__gcDistDebug?.side === "A");
await page.getByTestId("dist-scale-sqrt").click();
await page.waitForFunction(() => document.querySelector("[data-testid='dist-visual-scale']")?.textContent?.includes("sqrt"));
await page.waitForTimeout(400);
await shot("04-softmax-a-sqrt.png");

await page.locator(".gc-side-toggle button", { hasText: /^Δ$/ }).click();
await page.waitForFunction(() => window.__gcDistDebug?.side === "diff");
await page.waitForTimeout(400);
await shot("05-softmax-delta-sqrt.png");

await openStage("prediction");
await page.locator(".gc-side-toggle button", { hasText: /^A$/ }).click();
await page.evaluate(() => {
  window.__gcDistScale?.("linear");
  window.__gcRankingLimit?.(5);
});
await page.getByTestId("ranking-limit-5").click();
await page.waitForTimeout(400);
await shot("06-prediction-top5.png");

const numeric = await page.evaluate(() => {
  const frame = window.__gcInspection?.getSnapshot?.()?.displayed;
  const logits = (snap) => {
    const desc = snap?.descriptors?.find((x) => x.stage === 19 && x.layer === -1);
    if (!desc || !snap?.values) return null;
    return Array.from(snap.values.slice(desc.offsetFloats, desc.offsetFloats + 512));
  };
  const softmax = (z) => {
    const max = Math.max(...z);
    const exp = z.map((v) => Math.exp(v - max));
    const sum = exp.reduce((a, b) => a + b, 0);
    return exp.map((v) => v / sum);
  };
  const la = logits(frame?.A?.snapshot);
  const lb = logits(frame?.B?.snapshot);
  const pa = la ? softmax(la) : null;
  const pb = lb ? softmax(lb) : null;
  return {
    painted: window.__gcDistPainted,
    draws: window.__gcSceneStats?.drawCalls,
    transformer: window.__gcDistDebug?.transformer,
    value269: window.__gcDistDebug?.value269,
    candidate269: la && lb && pa && pb ? {
      logitA: la[269],
      logitB: lb[269],
      pA: pa[269] * 100,
      pB: pb[269] * 100,
      dP: (pb[269] - pa[269]) * 100,
      sumP: pa.reduce((a, b) => a + b, 0),
      top5: pa.slice().sort((x, y) => y - x).slice(0, 5).reduce((s, x) => s + x, 0),
    } : null,
  };
});
const forwardsAfter = await workerCount();
const sameCamera = JSON.stringify(camA?.position) === JSON.stringify(camB?.position)
  && JSON.stringify(camA?.target) === JSON.stringify(camB?.target);

let genInfo = null;
let genMarker = null;
let promptMarker = null;
try {
  await page.getByTestId("mode-generate").click();
  await page.getByTestId("generate-run").click();
  const play = page.getByLabel("Play");
  if (await play.isVisible()) await play.click();
  await page.waitForFunction(() => {
    const t = window.__gcTimeline.getSnapshot();
    const d = window.__gcInspection.getSnapshot().displayed;
    return t.K >= 1 && d?.A?.source?.kind === "generate" && !t.stepInFlight;
  }, undefined, { timeout: 120000 });
  const pause = page.getByLabel("Pause");
  if (await pause.isVisible()) await pause.click();
  await page.waitForFunction(() => {
    const t = window.__gcTimeline.getSnapshot();
    return t.playback === "paused" && !t.stepInFlight && t.K >= 1;
  });
  genInfo = await page.evaluate(() => {
    const t = window.__gcTimeline.getSnapshot();
    const side = t.sides.A;
    return {
      lastPrompt: (side?.promptLength ?? 1) - 1,
      promptLength: side?.promptLength,
      K: t.K,
      chips: side?.chips?.length,
    };
  });
  await page.locator(`.gt-strip-wrap[data-side="A"] .gt-chip[data-position="0"]`).click();
  await openStage("prediction");
  promptMarker = await page.evaluate(() => {
    const chrome = document.querySelector("[data-testid='distribution-chrome']")?.innerText ?? "";
    return { chrome, generated: /generated ID/.test(chrome), p: window.__gcInspection.getSnapshot().displayed?.A?.source?.p };
  });
  await page.locator(`.gt-strip-wrap[data-side="A"] .gt-chip[data-position="${genInfo.lastPrompt}"]`).click();
  await page.waitForTimeout(500);
  genMarker = await page.evaluate(() => {
    const chrome = document.querySelector("[data-testid='distribution-chrome']")?.innerText ?? "";
    const t = window.__gcTimeline.getSnapshot();
    const d = window.__gcInspection.getSnapshot().displayed;
    return {
      chrome,
      generated: /generated ID/.test(chrome),
      p: d?.A?.source?.p,
      promptLength: t.sides.A?.promptLength,
      argmax: window.__gcDistDebug?.argmax,
    };
  });
  await shot("07-generate-selected.png");
} catch (err) {
  genMarker = { error: String(err) };
}

console.log("shots", shotDir, JSON.stringify({
  forwardsReady,
  forwardsAfter,
  sameCamera,
  camA,
  camB,
  numeric,
  genInfo,
  promptMarker,
  genMarker,
}, null, 2));
await browser.close();
