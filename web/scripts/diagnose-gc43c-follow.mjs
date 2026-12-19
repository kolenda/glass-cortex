/**
 * Diagnose Follow live / Pause without changing gc43c assertions.
 */
import { chromium } from "playwright";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
page.setDefaultTimeout(90_000);

async function snap() {
  return page.evaluate(() => {
    const t = window.__gcTimeline.getSnapshot();
    const pause = document.querySelector('[aria-label="Pause"]');
    const play = document.querySelector('[aria-label="Play"]');
    return {
      k: t.k,
      K: t.K,
      phase: t.phase,
      playback: t.playback,
      followLive: t.followLive,
      pauseAction: t.actions?.pause,
      playAction: t.actions?.play,
      pausePresent: !!pause,
      pauseDisabled: pause ? pause.disabled : null,
      playPresent: !!play,
      playDisabled: play ? play.disabled : null,
    };
  });
}

try {
  await page.goto(`${base}/`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => window.__gcTimeline?.getSnapshot?.()?.vocabSize === 512);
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
  await page.waitForFunction(() => window.__gcTimeline.getSnapshot().K >= 1);
  await page.waitForFunction(() => !!window.__gcInspection?.getSnapshot?.()?.displayed?.A?.snapshot);

  const explorerTab = page.locator("button.gc-mode, button", { hasText: /^Explorer$/ });
  if (await explorerTab.count()) await explorerTab.first().click();
  const blockL2 = page.locator(".gc-explorer-tree button", { hasText: /^Block L2$/ }).first();
  await blockL2.click();
  await blockL2.dblclick();
  await page.locator(".gc-explorer-tree button", { hasText: /^Wo$/ }).first().click();
  await page.getByTestId("open-matrix-lod3").click();
  await page.waitForFunction(() => window.__gcExplorer?.detail?.pickSx != null);
  const hit = await page.evaluate(() => {
    const canvas = document.querySelector(".scene-stage canvas");
    const d = window.__gcExplorer.detail;
    const box = canvas.getBoundingClientRect();
    return { x: box.x + d.pickSx, y: box.y + d.pickSy };
  });
  await page.mouse.click(hit.x, hit.y);
  await page.getByTestId("explain-value").click();
  await page.waitForFunction(() => window.__gcExplorerDetail?.mode === "operation");

  const playing = await page.evaluate(() => window.__gcTimeline.getSnapshot().playback === "playing");
  if (playing) await page.click('[aria-label="Pause"]');
  await page.waitForFunction(() => window.__gcTimeline.getSnapshot().playback !== "playing");
  console.log("after pause", await snap());

  await page.click('[aria-label="Previous"]');
  await page.click('[aria-label="Next"]');
  console.log("after seek restore", await snap());

  await page.locator('button[title="Follow live tip"]').click();
  console.log("after follow click", await snap());
  const paused = await page.evaluate(() => window.__gcTimeline.getSnapshot().playback !== "playing");
  if (paused) {
    const playBtn = page.locator('[aria-label="Play"]');
    console.log("play button", { count: await playBtn.count(), disabled: await playBtn.isDisabled().catch(() => null) });
    await playBtn.click();
  }
  const fromK = await page.evaluate(() => window.__gcTimeline.getSnapshot().k);
  await page.waitForFunction((k) => window.__gcTimeline.getSnapshot().k !== k, fromK, { timeout: 20_000 });
  console.log("after k advance", await snap());

  const beforePause = await snap();
  console.log("before pause helper", beforePause);
  if (beforePause.playback === "playing") {
    const pauseBtn = page.locator('[aria-label="Pause"]');
    console.log("pause locator", {
      count: await pauseBtn.count(),
      disabled: (await pauseBtn.count()) ? await pauseBtn.isDisabled() : null,
    });
    await pauseBtn.click({ timeout: 8_000 });
  }
  await page.waitForFunction(() => window.__gcTimeline.getSnapshot().playback !== "playing");
  console.log("after follow pause", await snap());
  console.log("DIAG PASS");
} catch (err) {
  console.error("DIAG FAIL", err instanceof Error ? err.message : err);
  try {
    console.error("state", await snap());
  } catch {
    /* page gone */
  }
  process.exitCode = 1;
} finally {
  await browser.close();
}
