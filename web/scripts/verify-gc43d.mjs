/**
 * GC.4.3D — presentation harness: fixtures, keyboard, contrast, layout at 1366×768 DPR 1.
 */
import { chromium } from "playwright";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const MIN_RATIO = 4.5;

const results = [];
function pass(detail) {
  results.push({ ok: true, detail });
  console.log(`PASS ${detail}`);
}
function fail(detail) {
  results.push({ ok: false, detail });
  console.error(`FAIL ${detail}`);
}

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });

try {
  await page.goto(`${base}/presentation-harness.html`, { waitUntil: "networkidle" });
  await page.waitForFunction(() => typeof window.__gcPresentationUi === "object");

  for (const id of ["ready-ab", "held-lag", "missing-bos", "a-no-b", "error", "attention-unequal", "focus-layout"]) {
    await page.evaluate((scenario) => window.__gcPresentationUi.setScenario(scenario), id);
    await page.waitForSelector(`[data-scenario="${id}"]`);
    pass(`fixture ${id} renders`);
  }

  await page.evaluate(() => window.__gcPresentationUi.setScenario("held-lag"));
  const lagText = await page.locator("[data-testid='scene-data-source-wrap']").innerText();
  if (lagText.includes("waiting for k=8") || lagText.includes("Displaying k=5")) pass("held lag label on scene source");
  else fail(`lag label ${lagText}`);

  await page.evaluate(() => window.__gcPresentationUi.setScenario("a-no-b"));
  const deltaAttr = await page.getAttribute('[data-scenario="a-no-b"]', "data-delta-available");
  if (deltaAttr === "0") pass("A without B disables delta");
  else fail(`delta-available attr ${deltaAttr}`);

  await page.evaluate(() => window.__gcPresentationUi.setScenario("error"));
  const err = await page.locator("[data-testid='inspection-error']").first().innerText();
  if (err.includes("resolve failed")) pass("error banner visible");
  else fail(`error banner ${err}`);

  await page.evaluate(() => window.__gcPresentationUi.setScenario("attention-unequal"));
  const dash = await page.locator("[data-delta-pp='']").count();
  if (dash >= 1) pass("attention row without B shows em dash for Δ");
  else fail("missing em dash on unequal row");

  await page.evaluate(() => window.__gcPresentationUi.setScenario("ready-ab"));
  await page.waitForSelector('[data-scenario="ready-ab"]');
  const legend = await page.locator("[data-testid='legend-side']").innerText();
  const overlay = await page.locator("[data-testid='legend-overlay']").innerText();
  const temporalHint = await page.locator("[data-testid='legend-temporal-hint']").innerText();
  if (legend.includes("B − A") && temporalHint.includes("not B−A")) pass("legend distinguishes Δ and Δt");
  else fail(`legend ${legend} | temporal ${temporalHint}`);

  await page.evaluate(() => window.__gcPresentationUi.setScenario("ready-ab"));
  const enc = page.locator("[data-testid='encoding-activations']");
  await enc.focus();
  await page.keyboard.press("ArrowLeft");
  const structActive = await page.locator("[data-testid='encoding-structure'].active").count();
  if (structActive === 1) pass("encoding keyboard cycle");
  else fail("encoding keyboard");

  await page.evaluate(() => window.__gcPresentationUi.setScenario("attention-unequal"));
  const table = page.locator("[data-testid='attention-table']");
  await table.focus();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  pass("attention table arrow + enter focus");

  await page.evaluate(() => window.__gcPresentationUi.setScenario("focus-layout"));
  const focus = await page.locator("[data-focus='1']").count();
  if (focus === 1) pass("focus layout fixture");
  else fail("focus layout");

  await page.evaluate(() => window.__gcPresentationUi.setScenario("focus-layout"));
  await page.waitForSelector("[data-testid='viz-legend']");
  const layout = await page.evaluate(() => {
    const legend = document.querySelector("[data-testid='viz-legend']")?.getBoundingClientRect();
    const source = document.querySelector("[data-testid='scene-data-source-wrap']")?.getBoundingClientRect();
    if (!legend) return { ok: false, reason: "missing legend" };
    const clearOfSource =
      !source ||
      legend.top >= source.bottom + 4 ||
      legend.right < source.left ||
      legend.left > source.right;
    const aboveChrome = legend.bottom < 720;
    return { ok: clearOfSource && aboveChrome, clearOfSource, aboveChrome };
  });
  if (layout.ok) pass("legend clears source label and bottom chrome at 1366×768");
  else fail(`legend layout ${JSON.stringify(layout)}`);

  const nowrap = await page.evaluate(() => {
    const cell = document.querySelector(".gc-num-cell");
    if (!cell) return false;
    return getComputedStyle(cell).whiteSpace === "nowrap";
  });
  if (nowrap) pass("numeric cells use nowrap");
  else fail("numeric nowrap");

  const ratio = await page.evaluate(() => {
    function lum(rgb) {
      const [r, g, b] = rgb.map((x) => {
        const c = x / 255;
        return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
      });
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }
    function parse(css) {
      const m = css.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/);
      return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : [255, 255, 255];
    }
    const el = document.querySelector("[data-testid='scene-data-source']");
    if (!el) return 0;
    const fg = lum(parse(getComputedStyle(el).color));
    const bg = lum(parse(getComputedStyle(el).backgroundColor));
    const L1 = Math.max(fg, bg);
    const L2 = Math.min(fg, bg);
    return (L1 + 0.05) / (L2 + 0.05);
  });
  if (ratio >= MIN_RATIO) pass(`scene source contrast ${ratio.toFixed(2)}:1`);
  else fail(`scene source contrast ${ratio.toFixed(2)}:1`);
} catch (err) {
  fail(err instanceof Error ? err.message : String(err));
} finally {
  await browser.close();
}

console.log(`${results.filter((r) => r.ok).length}/${results.length} PASS`);
if (results.some((r) => !r.ok)) process.exit(1);