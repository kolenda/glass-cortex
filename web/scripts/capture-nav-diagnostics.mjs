import { chromium } from "playwright";
import { join } from "path";
import { mkdirSync } from "fs";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const shotDir = join(process.cwd(), "..", ".gc", "screenshots-gc3.4a");

async function ready(page) {
  await page.waitForFunction(() => {
    const btn = document.querySelector("button.primary");
    return btn && !btn.disabled && !document.body.innerText.includes("Loading WASM");
  }, undefined, { timeout: 180_000 });
}

async function main() {
  mkdirSync(shotDir, { recursive: true });
  const browser = await chromium.launch({ args: ["--enable-webgl", "--use-gl=angle", "--ignore-gpu-blocklist"] });
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
  const url = new URL(base);
  url.searchParams.set("gcProbe", "1");
  await page.goto(url.toString(), { waitUntil: "domcontentloaded", timeout: 120_000 });
  await ready(page);
  await page.evaluate(() => {
    localStorage.setItem(
      "glasscortex.navDiagnostics.v1",
      JSON.stringify({
        overlayText: true,
        boundingBoxes: true,
        raycastHit: true,
        cameraPivot: true,
        semanticZoomCandidate: true,
        recording: false,
      }),
    );
  });
  await page.reload({ waitUntil: "domcontentloaded" });
  await ready(page);
  await page.click("text=Explorer");
  await page.fill("#prompt-a", "Once upon a time there was a little dog named Max.");
  await page.fill("#prompt-b", "Once upon a time there was a little cat named Max.");
  await page.click("button.primary");
  await page.waitForFunction(() => window.__gcLast?.ok, undefined, { timeout: 180_000 });
  await page.getByTestId("explorer-lod-0").click();
  await page.waitForFunction(() => window.__gcNav?.level === 0, undefined, { timeout: 20_000 });
  for (let i = 0; i < 35; i++) {
    const pt = await page.evaluate(() => {
      const hit = window.__gcNav?.subjects?.find((s) => s.id === "block/2");
      return hit && Number.isFinite(hit.sx) ? { x: hit.sx, y: hit.sy } : null;
    });
    if (!pt) break;
    await page.mouse.move(pt.x, pt.y);
    await page.mouse.wheel(0, -160);
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    const lvl = await page.evaluate(() => window.__gcNav?.level);
    if (lvl === 1) break;
  }
  for (let i = 0; i < 35; i++) {
    const pt = await page.evaluate(() => {
      const hit = window.__gcNav?.subjects?.find((s) => s.id === "panel/2");
      return hit && Number.isFinite(hit.sx) ? { x: hit.sx, y: hit.sy } : null;
    });
    if (!pt) break;
    await page.mouse.move(pt.x, pt.y);
    await page.mouse.wheel(0, -160);
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    if ((await page.evaluate(() => window.__gcNav?.level)) === 2) break;
  }
  const wo = await page.evaluate(() => window.__gcNav?.subjects?.find((s) => s.id === "block/2/10"));
  if (wo) await page.mouse.move(wo.sx, wo.sy);
  await page.waitForTimeout(500);
  await page.screenshot({ path: join(shotDir, "diagnostics-overlay.png"), fullPage: false });
  await browser.close();
  console.log("wrote", join(shotDir, "diagnostics-overlay.png"));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});