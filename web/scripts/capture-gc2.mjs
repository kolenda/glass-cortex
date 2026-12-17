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
await page.click("text=Run comparison");
await page.waitForFunction(() => window.__gcLast?.ok, undefined, { timeout: 300_000 });
await page.waitForTimeout(800);
await page.screenshot({ path: join(outDir, "gc2-first-frame.png"), fullPage: false });

await page.selectOption('aside select[aria-label="Layer 2 dim"]', "17");
await page.waitForTimeout(1200);
await page.screenshot({ path: join(outDir, "gc2-L2-dim17.png"), fullPage: false });

await browser.close();
console.log("Wrote .gc/gc2-first-frame.png and .gc/gc2-L2-dim17.png");