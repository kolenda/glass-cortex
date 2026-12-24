/**
 * GC.IO.2.1 vocabulary 3D screenshots at 1366×768 DPR 1.
 */
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { launchOptions, observeWorker } from "./gc43-contract.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const shotDir = join(root, ".gc", "IO", "GC.IO.2.1");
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

await page.fill("#prompt-a", "Once upon a time there was a little dog.");
await page.fill("#prompt-b", "Once upon a time there was a little cat.");
await page.getByRole("button", { name: /^Run$/ }).click();
await page.waitForFunction(() => {
  const state = window.__gcInspection?.getSnapshot?.();
  return !!state?.displayed?.A?.snapshot && !!state?.displayed?.B?.snapshot;
}, undefined, { timeout: 120000 });

await page.getByRole("button", { name: "Vocabulary" }).click();
await page.waitForSelector('[data-testid="vocabulary-chrome"]');
await page.waitForTimeout(1200);

await page.screenshot({ path: join(shotDir, "vocabulary-3d-overview.png") });

await page.evaluate(() => window.__gcVocabFocus?.(269));
await page.waitForTimeout(900);
await page.screenshot({ path: join(shotDir, "vocabulary-3d-selected-269.png") });

await page.evaluate(() => window.__gcVocabFocus?.(419));
await page.waitForTimeout(900);
await page.screenshot({ path: join(shotDir, "vocabulary-3d-selected-419-prompt.png") });

await page.locator('[data-testid="vocabulary-chrome"] select').selectOption("normal");
await page.locator('[data-testid="vocabulary-chrome"] input').fill(" the");
await page.waitForTimeout(500);
await page.screenshot({ path: join(shotDir, "vocabulary-3d-filtered.png") });

await page.locator('[data-testid="vocabulary-chrome"] input').fill("");
await page.locator('[data-testid="vocabulary-chrome"] select').selectOption("all");
await page.evaluate(() => window.__gcVocabFocus?.(269));
await page.waitForTimeout(900);
await page.screenshot({ path: join(shotDir, "vocabulary-3d-closeup-labels.png") });

await page.locator('[data-testid="vocabulary-chrome"] input').fill("0xFF");
await page.waitForTimeout(400);
await page.evaluate(() => window.__gcVocabFocus?.(258));
await page.waitForTimeout(900);
await page.screenshot({ path: join(shotDir, "vocabulary-3d-byte-0xff.png") });

const stats = await page.evaluate(() => {
  const s = window.__gcSceneStats;
  return {
    draws: s?.drawCalls,
    triangles: s?.triangles,
    vocabOpen: !!document.querySelector('[data-testid="vocabulary-chrome"]'),
  };
});
console.log("shots", shotDir, stats);
await browser.close();