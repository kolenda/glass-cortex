import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const outDir = join(dirname(fileURLToPath(import.meta.url)), "..", "..", ".gc", "screenshots-gc4.3d");
mkdirSync(outDir, { recursive: true });

const shots = [
  { id: "ready-ab", file: "presentation-ready-ab.png" },
  { id: "held-lag", file: "presentation-held-lag.png" },
  { id: "focus-layout", file: "presentation-focus.png" },
];

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
await page.goto(`${base}/presentation-harness.html`, { waitUntil: "networkidle" });
await page.waitForFunction(() => typeof window.__gcPresentationUi === "object");

for (const s of shots) {
  await page.evaluate((id) => window.__gcPresentationUi.setScenario(id), s.id);
  await page.waitForSelector(`[data-scenario="${s.id}"]`);
  await page.screenshot({ path: join(outDir, s.file) });
  console.log("wrote", s.file);
}

await browser.close();