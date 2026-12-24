/**
 * GC.IO.5.2 output distribution 3D screenshots at 1366×768 DPR 1.
 */
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { launchOptions, observeWorker } from "./gc43-contract.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const shotDir = join(root, ".gc", "IO", "GC.IO.5.2");
mkdirSync(shotDir, { recursive: true });

const base = process.env.GC_URL ?? "http://127.0.0.1:5173/";

const browser = await chromium.launch(launchOptions);
const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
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
  await page.waitForSelector('[data-testid="ranking-panel"]');
  await page.waitForFunction(() => window.__gcDistPainted === 512);
  await page.waitForFunction(() => {
    const d = window.__gcDistDebug;
    return d && d.transformer === false && d.scaleM > 0;
  });
  await page.waitForTimeout(450);
}

async function setView(id) {
  await page.getByTestId(`dist-view-${id}`).click();
  await page.waitForTimeout(500);
}

function shot(name) {
  return page.screenshot({ path: join(shotDir, name) });
}

await openStage("logits");
await setView("perspective");
await shot("01-logits-a-perspective.png");
await setView("side");
await shot("02-logits-a-profile.png");

await openStage("softmax");
await setView("perspective");
await shot("03-softmax-a-perspective.png");
await page.locator(".gc-side-toggle button", { hasText: /^B$/ }).click();
await page.waitForFunction(() => window.__gcDistDebug?.side === "B");
await page.waitForTimeout(400);
await shot("04-softmax-b-perspective.png");

await page.locator(".gc-side-toggle button", { hasText: /^Δ$/ }).click();
await page.waitForFunction(() => window.__gcDistDebug?.side === "diff");
await page.waitForTimeout(450);
await shot("05-softmax-delta-perspective.png");
await setView("side");
await shot("06-softmax-delta-profile.png");

await openStage("prediction");
await page.locator(".gc-side-toggle button", { hasText: /^A$/ }).click();
await page.waitForFunction(() => window.__gcDistDebug?.side === "A");
await page.evaluate(() => window.__gcRankingLimit?.(5));
await page.getByTestId("ranking-limit-5").click();
await setView("perspective");
await shot("07-prediction-top5.png");

await page.evaluate(() => window.__gcDistFocus?.(269));
await page.waitForFunction(() => {
  const row = document.querySelector(".gc-ranking-row.selected");
  return row && /ID 269/.test(row.textContent || "");
});
await page.waitForTimeout(700);
await shot("08-selected-269.png");

const stats = await page.evaluate(() => {
  const s = window.__gcSceneStats;
  const d = window.__gcDistDebug;
  const frame = window.__gcInspection?.getSnapshot?.()?.displayed;
  const zA = frame?.A?.snapshot;
  const logits = (snap) => {
    const desc = snap?.descriptors?.find((x) => x.stage === 19 && x.layer === -1);
    if (!desc || !snap?.values) return null;
    return Array.from(snap.values.slice(desc.offsetFloats, desc.offsetFloats + 512));
  };
  const la = logits(frame?.A?.snapshot);
  const lb = logits(frame?.B?.snapshot);
  const softmax = (z) => {
    const max = Math.max(...z);
    const exp = z.map((v) => Math.exp(v - max));
    const sum = exp.reduce((a, b) => a + b, 0);
    return exp.map((v) => v / sum);
  };
  const pa = la ? softmax(la) : null;
  const pb = lb ? softmax(lb) : null;
  return {
    draws: s?.drawCalls,
    triangles: s?.triangles,
    painted: window.__gcDistPainted,
    debug: { cellPx: d?.cellPx, labels: d?.labels, transformer: d?.transformer, stage: d?.stage, side: d?.side, scaleM: d?.scaleM, argmax: d?.argmax },
    labelCount: document.querySelectorAll("[data-testid='vocabulary-labels'] .gc-vocab-label").length,
    position: { A: frame?.A?.snapshot?.position, B: frame?.B?.snapshot?.position },
    candidate269: la && lb && pa && pb ? {
      logitA: la[269],
      logitB: lb[269],
      pA: pa[269] * 100,
      pB: pb[269] * 100,
      dP: (pb[269] - pa[269]) * 100,
      sumP: pa.reduce((a, b) => a + b, 0),
      sumDP: pa.reduce((s, _, i) => s + (pb[i] - pa[i]), 0),
    } : null,
    vocabReady: Array.isArray(zA?.tokens) || true,
  };
});
console.log("shots", shotDir, JSON.stringify(stats, null, 2));
await browser.close();
