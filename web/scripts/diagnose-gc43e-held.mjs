import { chromium } from "playwright";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
page.setDefaultTimeout(60_000);
page.on("dialog", (d) => d.accept());
await page.goto(`${base}/`, { waitUntil: "domcontentloaded" });
await page.waitForFunction(() => window.__gcTimeline?.getSnapshot?.()?.vocabSize === 512);
await page.click('[data-testid="mode-generate"]');
await page.locator(".gt-sides-pick button", { hasText: "A+B" }).click();
await page.click('[data-testid="generate-run"]');
await page.waitForFunction(() => window.__gcTimeline.getSnapshot().K >= 8);
await page.waitForFunction(() => !!window.__gcInspection?.getSnapshot?.()?.displayed?.A?.snapshot);
const playing = await page.evaluate(() => window.__gcTimeline.getSnapshot().playback === "playing");
if (playing) await page.click('[aria-label="Pause"]');
await page.waitForFunction(() => window.__gcTimeline.getSnapshot().playback !== "playing");

async function sample(ms) {
  const seen = { A: new Set(), B: new Set(), lag: new Set() };
  const t0 = Date.now();
  while (Date.now() - t0 < ms) {
    const s = await page.evaluate(() => {
      const f = window.__gcInspection.getSnapshot().displayed;
      const req = window.__gcInspection.getSnapshot().requested;
      return f
        ? {
            a: f.A.status,
            b: f.B.status,
            reqA: req?.A?.status ?? null,
            reqB: req?.B?.status ?? null,
            lag: f.lag?.label ?? null,
          }
        : null;
    });
    if (s) {
      seen.A.add(`${s.a}/${s.reqA}`);
      seen.B.add(`${s.b}/${s.reqB}`);
      if (s.lag) seen.lag.add(s.lag);
    }
    await page.waitForTimeout(20);
  }
  return { A: [...seen.A], B: [...seen.B], lag: [...seen.lag] };
}

const slider = page.locator(".gt-scrub-input");
const box = await slider.boundingBox();
if (!box) throw new Error("no slider");
await page.mouse.move(box.x + 4, box.y + box.height / 2);
await page.mouse.down();
await page.mouse.move(box.x + box.width - 4, box.y + box.height / 2);
await page.mouse.up();
const afterSeek = await sample(1500);

await page.locator(".gt-side, [data-side='A']").first().click().catch(() => {});
const sideA = await page.evaluate(() => window.__gcInspection.getSnapshot().displayed?.A?.status ?? null);
await page.locator("button", { hasText: /^B$/ }).last().click().catch(() => {});
const sideB = await page.evaluate(() => window.__gcInspection.getSnapshot().displayed?.B?.status ?? null);

console.log(JSON.stringify({ afterSeek, sideA, sideB }, null, 2));
await browser.close();
if (!afterSeek.A.length || !afterSeek.B.length) process.exit(1);
