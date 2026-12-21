import { chromium } from "playwright";
import assert from "node:assert/strict";
const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
page.setDefaultTimeout(45000);
await page.addInitScript(() => localStorage.setItem("gc.navigation.mode", "Semantic"));
const idle = level => page.waitForFunction(n => window.__gcNav?.level === n && !window.__gcNav.pending && !window.__gcNav.transition, level);
const aim = async id => {
  const pt = await page.evaluate(id => window.__gcNav.subjects.find(x => x.id === id), id);
  assert.ok(pt, `missing ${id}`);
  return [pt.sx, pt.sy];
};
async function drag(label, dx) {
  const box = await page.getByRole("separator", { name: label }).boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down(); await page.mouse.move(box.x + box.width / 2 + dx, box.y + box.height / 2, { steps: 8 }); await page.mouse.up();
}
try {
  await page.goto(`${base}/?gcProbe`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => window.__gcLast?.ok && window.__gcInspection?.getSnapshot().displayed?.A?.snapshot);
  await idle(1);
  const tree = page.locator(".gc-explorer-nav-col"), inspector = page.locator(".gc-explorer-inspector-col"), canvas = page.locator("canvas");
  const leftBefore = (await tree.boundingBox()).width, rightBefore = (await inspector.boundingBox()).width;
  await drag("Resize Explorer panel", 100); await drag("Resize Inspector panel", -100);
  const leftAfter = (await tree.boundingBox()).width, rightAfter = (await inspector.boundingBox()).width;
  assert.ok(leftAfter > leftBefore + 70); assert.ok(rightAfter > rightBefore + 70);
  assert.ok((await canvas.boundingBox()).width > 200);
  const handle = page.getByRole("separator", { name: "Resize Inspector panel" });
  await handle.focus(); await page.keyboard.press("ArrowRight");
  assert.ok((await inspector.boundingBox()).width < rightAfter);
  await page.getByTestId("toggle-tree").click(); assert.equal(await page.getByRole("separator", { name: "Resize Explorer panel" }).count(), 0);
  await page.getByTestId("toggle-tree").click(); assert.ok(Math.abs((await tree.boundingBox()).width - leftAfter) < 2);
  await page.getByTestId("focus-mode").click(); assert.equal(await page.getByRole("separator").count(), 0);
  await page.getByTestId("focus-mode").click(); assert.ok(Math.abs((await tree.boundingBox()).width - leftAfter) < 2);
  console.log("PASS panel drag, keyboard and hide/focus restoration");
  await page.mouse.dblclick(...await aim("panel/0")); await idle(2);
  await page.mouse.dblclick(...await aim("block/0/10")); await idle(3);
  for (let i=0; i<20; i++) {
    const [x,y] = await aim("matrix-center");
    await page.mouse.move(x,y); await page.mouse.wheel(0,-200);
    await page.waitForTimeout(35);
    assert.equal(await page.evaluate(() => window.__gcExplorerDetail?.mode), "matrix", "zoom opened Explain value");
  }
  assert.equal(await page.getByTestId("operation-inspector").count(), 0);
  await page.mouse.dblclick(...await aim("matrix-center")); await idle(4);
  assert.equal(await page.evaluate(() => window.__gcExplorerDetail?.mode), "operation");
  await page.keyboard.press("Escape"); await idle(3);
  await page.mouse.click(...await aim("matrix-center"));
  await page.getByTestId("explain-value").click(); await idle(4);
  console.log("PASS zoom stays on LOD3; explicit double-click and Explain value open LOD4");
} finally { await browser.close(); }
