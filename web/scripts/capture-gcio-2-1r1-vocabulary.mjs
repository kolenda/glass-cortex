/**
 * GC.IO.2.1R1 vocabulary 3D screenshots at 1366×768 DPR 1.
 */
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { launchOptions, observeWorker } from "./gc43-contract.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const shotDir = join(process.env.GC_CAPTURE_DIR ?? join(root, ".gc", "IO"), "GC.IO.2.1R1");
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

await page.getByRole("button", { name: "Vocabulary" }).click();
await page.waitForSelector('[data-testid="vocabulary-chrome"]');
await page.waitForFunction(() => window.__gcVocabPainted === 512);
await page.waitForFunction(() => {
  const d = window.__gcVocabDebug;
  return d && d.corners?.every((c) => c.visible) && d.transformer === false;
});
await page.waitForTimeout(400);

const ids = await page.evaluate(() => {
  const s = window.__gcInspection.getSnapshot().displayed;
  const tokens = (side) => side?.snapshot?.tokens ?? side?.snapshot?.tokenIds ?? side?.tokens;
  return { A: tokens(s.A), B: tokens(s.B) };
});
console.log("tokenIds", ids);

await page.screenshot({ path: join(shotDir, "01-overview.png") });
await page.screenshot({ path: join(shotDir, "02-prompt-membership.png") });

await page.evaluate(() => window.__gcVocabFocus?.(419));
await page.waitForTimeout(700);
await page.screenshot({ path: join(shotDir, "03-selected-419.png") });

await page.evaluate(() => window.__gcVocabFocus?.(269));
await page.waitForTimeout(700);
await page.screenshot({ path: join(shotDir, "04-selected-269.png") });

await page.getByTestId("vocabulary-search").fill("the");
await page.getByRole("button", { name: "Fit vocabulary" }).click();
await page.waitForTimeout(500);
await page.screenshot({ path: join(shotDir, "05-search-the.png") });

await page.getByTestId("vocabulary-search").fill("");
await page.evaluate(() => window.__gcVocabFocus?.(419));
await page.waitForTimeout(800);
await page.screenshot({ path: join(shotDir, "06-closeup-labels.png") });

await page.getByTestId("vocabulary-search").fill("0xFF");
await page.waitForTimeout(300);
await page.getByRole("button", { name: "Focus match" }).click();
await page.waitForTimeout(800);
await page.screenshot({ path: join(shotDir, "07-byte-0xff.png") });

await page.getByTestId("vocabulary-search").fill("");
await page.getByRole("button", { name: "Fit vocabulary" }).click();
await page.waitForTimeout(400);
const canvas = page.locator(".glass-canvas canvas").first();
const box = await canvas.boundingBox();
if (box) {
  const x = box.x + box.width * 0.58;
  const y = box.y + box.height * 0.62;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + 70, y - 36, { steps: 10 });
  await page.mouse.up();
}
await page.waitForTimeout(400);
await page.screenshot({ path: join(shotDir, "08-rotated.png") });

const stats = await page.evaluate(() => {
  const s = window.__gcSceneStats;
  const d = window.__gcVocabDebug;
  return {
    draws: s?.drawCalls,
    triangles: s?.triangles,
    vocabOpen: !!document.querySelector('[data-testid="vocabulary-chrome"]'),
    painted: window.__gcVocabPainted,
    debug: d,
    labelCount: document.querySelectorAll("[data-testid='vocabulary-labels'] .gc-vocab-label").length,
  };
});
console.log("shots", shotDir, stats);
await browser.close();
