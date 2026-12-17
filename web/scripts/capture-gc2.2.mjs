import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const outDir = join(root, ".gc");
mkdirSync(outDir, { recursive: true });

const base = process.env.GC_URL ?? "http://localhost:5173";

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
await page.goto(base, { waitUntil: "domcontentloaded", timeout: 120_000 });
await page.waitForFunction(
  () => !document.body.innerText.includes("Loading WASM"),
  undefined,
  { timeout: 120_000 },
);
await page.click('button:has-text("Run")');
await page.waitForFunction(() => window.__gcLast?.ok, undefined, { timeout: 300_000 });
await page.waitForTimeout(1500);
await page.screenshot({ path: join(outDir, "gc2.2-first-frame.png") });

await page.click('button:has-text("More")');
await page.selectOption('select[aria-label="Pick dimension"]', { label: "L2 dim 17" });
await page.waitForTimeout(1500);
await page.screenshot({ path: join(outDir, "gc2.2-selected-dimension.png") });

await page.click('button:has-text("Δ")');
await page.waitForTimeout(800);
await page.screenshot({ path: join(outDir, "gc2.2-delta.png") });

await page.click('button:has-text("Attention")');
await page.waitForTimeout(800);
await page.screenshot({ path: join(outDir, "gc2.2-attention.png") });

await page.click('button:has-text("Reset camera")');
await page.waitForTimeout(600);
await page.screenshot({ path: join(outDir, "gc2.2-camera-perspective.png") });

await browser.close();
console.log("Wrote gc2.2 screenshots under .gc/");