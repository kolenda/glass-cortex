/**
 * GC.4.2C — main-app screenshots at 1366×768, DPR 1.
 * Requires Vite dev server. GC_URL defaults to http://127.0.0.1:5173.
 */
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { chromium } from "playwright";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const shotDir = process.env.GC_SHOT_DIR ?? join(process.cwd(), "..", ".gc", "screenshots-gc4.2c");
const DOG = "Once upon a time there was a little dog.";
const CAT = "Once upon a time there was a little cat.";

await mkdir(shotDir, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: 1366, height: 768 },
  deviceScaleFactor: 1,
});
page.setDefaultTimeout(120_000);

try {
  await page.goto(`${base}/`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => !document.body.innerText.includes("Loading WASM") && window.__gcTimeline?.getSnapshot?.()?.vocabSize === 512);
  await page.fill("#prompt-a", DOG);
  await page.fill("#prompt-b", CAT);
  await page.click("button.primary");
  await page.waitForFunction(() => window.__gcLast?.ok);
  await page.click('[data-testid="mode-generate"]');
  await page.waitForSelector(".gc-gen-timeline");
  await page.click('[data-testid="generate-run"]');
  await page.waitForFunction(() => {
    const s = window.__gcTimeline.getSnapshot();
    return s.sides?.A && s.sides?.B && s.K >= 3;
  });
  await page.screenshot({ path: join(shotDir, "generation-playing-ab.png") });

  await page.click('[aria-label="Pause"]');
  await page.waitForFunction(() => window.__gcTimeline.getSnapshot().playback === "paused");
  for (let i = 0; i < 3; i++) {
    if (await page.locator('[aria-label="Previous"]').isEnabled()) await page.click('[aria-label="Previous"]');
  }
  await page.screenshot({ path: join(shotDir, "generation-paused-history.png") });

  await page.click(".gt-sampler-trigger");
  await page.waitForSelector(".gt-sampler-pop");
  await page.screenshot({ path: join(shotDir, "generation-sampler.png") });
  console.log(`wrote screenshots to ${shotDir}`);
} finally {
  await browser.close();
}
