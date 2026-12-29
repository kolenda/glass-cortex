/**
 * GC.3.4 spatial navigation. Real pointer and wheel only after setup.
 */
import { chromium } from "playwright";
import { mkdirSync } from "fs";
import { join } from "path";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const shotDir = join(process.cwd(), "..", ".gc", "screenshots-gc3.4");

async function ready(page) {
  await page.waitForFunction(() => {
    const btn = document.querySelector("button.primary");
    return btn && !btn.disabled && !document.body.innerText.includes("Loading WASM");
  }, undefined, { timeout: 180_000 });
}

async function level(page) {
  return page.evaluate(() => window.__gcNav?.level ?? -1);
}

async function subject(page, id) {
  await page.waitForFunction(()=>window.__gcNav && !window.__gcNav.transition && !window.__gcNav.pending);
  const pt = await page.evaluate((want) => {
    const hit = window.__gcNav?.subjects?.find((s) => s.id === want);
    return hit && Number.isFinite(hit.sx) ? { x: hit.sx, y: hit.sy } : null;
  }, id);
  if (!pt) throw new Error(`no subject ${id} at level ${await level(page)}`);
  return pt;
}

async function wheelToward(page, id, delta, predicate, steps = 45) {
  const seen = [];
  for (let i = 0; i < steps; i++) {
    const pt = await subject(page, id);
    await page.mouse.move(pt.x, pt.y);
    await page.mouse.wheel(0, delta);
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    const now = await level(page);
    if (seen.at(-1) !== now) seen.push(now);
    if (predicate(now)) return seen;
  }
  const debug = await page.evaluate((want) => ({
    nav: window.__gcNavDebug ?? null,
    subject: window.__gcNav?.subjects?.find((s) => s.id === want) ?? null,
    canvas: document.querySelector("canvas")?.getBoundingClientRect(),
  }), id);
  throw new Error(`wheel ${delta} on ${id} stayed at ${await level(page)} seen ${seen.join(">")} debug ${JSON.stringify(debug)}`);
}

async function main() {
  if (process.env.GC_SHOTS === "1") mkdirSync(shotDir, { recursive: true });
  const browser = await chromium.launch({ args: ["--enable-webgl", "--use-gl=angle", "--ignore-gpu-blocklist"] });
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
  const url = new URL(base);
  url.searchParams.set("gcProbe", "1");
  await page.addInitScript(()=>localStorage.setItem("gc.navigation.mode","Semantic"));
  await page.goto(url.toString(), { waitUntil: "domcontentloaded", timeout: 120_000 });
  await ready(page);
  await page.click("text=Explorer");
  await page.fill("#prompt-a", "Once upon a time there was a little dog named Max.");
  await page.fill("#prompt-b", "Once upon a time there was a little cat named Max.");
  await page.click("button.primary");
  await page.waitForFunction(() => window.__gcLast?.ok, undefined, { timeout: 180_000 });
  await page.getByTestId("explorer-lod-0").click();
  await page.waitForFunction(() => window.__gcNav?.level === 0, undefined, { timeout: 20_000 });

  const down = [];
  down.push(...await wheelToward(page, "block/2", -160, (n) => n === 1));
  down.push(...await wheelToward(page, "panel/2", -160, (n) => n === 2));
  down.push(...await wheelToward(page, "block/2/10", -160, (n) => n === 3));
  await page.waitForFunction(()=>!window.__gcNav.transition);
  const canvas = await page.locator("canvas").boundingBox();
  for (let i = 0; i < 12 && (await level(page)) === 3; i++) {
    const cell = await page.evaluate(() => window.__gcNav?.subjects?.find((s) => s.id === "cell/28/3"));
    const box = await page.locator("canvas").boundingBox();
    const inside = cell && box && cell.sx > box.x + 8 && cell.sx < box.x + box.width - 8 && cell.sy > box.y + 8 && cell.sy < box.y + box.height - 8;
    if (inside) break;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.wheel(0, 140);
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  }
  for (let i = 0; i < 8; i++) {
    const cell = await subject(page, "cell/28/3");
    await page.mouse.move(cell.x, cell.y);
    await page.mouse.wheel(0, -180);
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    if ((await level(page)) !== 3) throw new Error("zoom unexpectedly opened LOD4");
  }
  const cell = await subject(page, "cell/28/3");
  await page.mouse.dblclick(cell.x, cell.y);
  await page.waitForFunction(() => window.__gcNav?.level === 4, undefined, { timeout: 20_000 });
  down.push(4);
  const term = await page.evaluate(() => window.__gcExplorerDetail);
  if (term?.mode !== "operation" || term.outputIndex !== 28 || term.termIndex !== 3) {
    throw new Error(`expected Wo[28] term 3, got ${JSON.stringify(term)}`);
  }
  await page.getByTestId("focus-mode").click();
  if(process.env.GC_SHOTS==="1") await page.screenshot({ path: join(shotDir, "focus-wo28.png"), fullPage: false });
  await page.getByTestId("focus-mode").click();
  void canvas;

  const box = await page.locator("canvas").boundingBox();
  if (!box) throw new Error("canvas missing");
  const up = [4];
  for (let i = 0; i < 80 && (await level(page)) > 0; i++) {
    await page.mouse.move(box.x + box.width / 2, box.y + 30);
    await page.mouse.wheel(0, 180);
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    const now = await level(page);
    if (up.at(-1) !== now) up.push(now);
  }
  if ((await level(page)) !== 0) {
    const wheels = await page.evaluate(() => window.__gcWheels ?? 0);
    throw new Error(`zoom-out ended at ${await level(page)} path ${up.join(">")} wheels ${wheels}`);
  }
  console.log("zoom path", down.join(">"), "back", up.join(">"));

  await page.click("text=Fibers");
  await page.waitForFunction(() => window.__gcViewMode === "fibers");
  if (await page.locator("canvas").count() !== 1) throw new Error("Fibers canvas missing");
  await page.click("text=Explorer");
  await page.waitForFunction(() => window.__gcNav?.level === 1 && !window.__gcNav.transition);
  const panel = await subject(page, "panel/1");
  await page.mouse.move(panel.x, panel.y);
  await page.mouse.dblclick(panel.x, panel.y);
  await page.waitForFunction(() => window.__gcNav?.level === 2 && window.__gcNav?.layer === 1, undefined, { timeout: 10_000 });
  const gate = await subject(page, "block/1/13");
  await page.mouse.click(gate.x, gate.y);
  await page.waitForFunction(() => (document.querySelector(".gc-explorer-inspector-col")?.innerText ?? "").includes("Gate"), undefined, { timeout: 10_000 });
  if(process.env.GC_SHOTS==="1") await page.screenshot({ path: join(shotDir, "fibers-gate.png"), fullPage: false });

  await page.getByTestId("explorer-lod-0").click();
  await page.waitForFunction(() => window.__gcNav?.level === 0);
  // Hold only transition time. Real wheel events still drive both directions.
  await page.evaluate(async () => {
    const {CameraMotion}=await import("/src/scene/CameraMotion.ts");
    document.addEventListener("wheel", () => window.__gcWheelCount++, true);
    const tick=CameraMotion.prototype.tick;
    CameraMotion.prototype.tick=function(now){
      const hold=this.fromLevel===0 && this.level===1 && this.ms && window.__holdAt;
      return tick.call(this,hold?this.t0+this.ms*hold:now);
    };
  });
  for(const fraction of [.25,.5,.75]){
    const block = await subject(page, "block/2");
    await page.mouse.move(block.x, block.y);
    const start=await page.evaluate(f=>{window.__holdAt=f;return window.__gcRoute()},fraction);
    await page.evaluate(() => { window.__gcWheelCount=0; });
    let entered = false;
    for (let i = 0; i < 30; i++) {
      await page.mouse.wheel(0, -160);
      await page.waitForFunction(n => window.__gcWheelCount >= n, i + 1);
      if ((await level(page)) === 1) {
        entered = true;
        break;
      }
    }
    if (!entered) throw new Error("reversal setup did not enter LOD1");
    await page.waitForFunction(f => Math.abs(window.__gcNav?.transition?.progress-f)<.00001 && !window.__gcNav.pending, fraction, {timeout:3000});
    await page.mouse.wheel(0, 220);
    await page.waitForFunction(() => window.__gcNav?.level === 0 && !window.__gcNav.transition, undefined, {timeout:5000});
    const rev = await page.evaluate(() => ({ level: window.__gcNav?.level, transition: window.__gcNav?.transition, wheels: window.__gcWheels, last: window.__gcLastCmd }));
    if (rev.level !== 0) throw new Error(`reversal stayed ${JSON.stringify(rev)}`);

    const end=await page.evaluate(()=>window.__gcRoute());
    if(start.past!==end.past||start.future!==end.future||start.key!==end.key) throw Error("reversal changed history");
    console.log("PASS reversal",fraction,start.past,end.past);
  }
  await browser.close();
  console.log("verify-navigation: OK");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
