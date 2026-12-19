/**
 * GC.4.2B — timeline UI screenshots at 1366×768, DPR 1.
 * Requires Vite dev server. GC_URL defaults to http://127.0.0.1:5173.
 * Optional: GC_SHOT_DIR (default .gc/screenshots-gc4.2b-fix)
 */
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { chromium } from "playwright";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const shotDir =
  process.env.GC_SHOT_DIR ?? join(process.cwd(), "..", ".gc", "screenshots-gc4.2b-fix");

await mkdir(shotDir, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: 1366, height: 768 },
  deviceScaleFactor: 1,
});
page.setDefaultTimeout(60_000);

try {
  await page.goto(`${base}/timeline-ui-harness.html`, { waitUntil: "networkidle" });
  await page.waitForFunction(() => typeof window.__gcTimelineUi === "object");

  await page.evaluate(() => window.__gcTimelineUi.setScenario("playing-ab"));
  await page.waitForSelector('[data-scenario="playing-ab"]');
  await page.screenshot({ path: join(shotDir, "timeline-playing.png"), fullPage: false });

  await page.evaluate(() => window.__gcTimelineUi.setScenario("paused-mid"));
  await page.waitForSelector('[data-scenario="paused-mid"]');
  await page.screenshot({ path: join(shotDir, "timeline-paused-history.png"), fullPage: false });

  await page.evaluate(() => window.__gcTimelineUi.openSampler());
  await page.waitForSelector(".gt-sampler-pop-portal");
  await page.screenshot({ path: join(shotDir, "timeline-sampler.png"), fullPage: false });

  console.log(`Wrote screenshots under ${shotDir}`);
} finally {
  await browser.close();
}