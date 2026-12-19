/**
 * Independent WASM oracle for the live L2 Wo[28,3] inspector values.
 */
import { chromium } from "playwright";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
page.setDefaultTimeout(90_000);
page.on("dialog", (d) => d.accept());

await page.goto(`${base}/`, { waitUntil: "domcontentloaded" });
await page.waitForFunction(() => window.__gcTimeline?.getSnapshot?.()?.vocabSize === 512);
await page.click('[data-testid="mode-generate"]');
await page.click('[data-testid="generate-run"]');
await page.waitForFunction(() => window.__gcTimeline.getSnapshot().K >= 1);
await page.click('[aria-label="Pause"]');
await page.waitForFunction(() => window.__gcInspection?.getSnapshot?.()?.displayed?.A?.snapshot);

const blockL2 = page.locator(".gc-explorer-tree button", { hasText: /^Block L2$/ }).first();
await blockL2.click();
await blockL2.dblclick();
await page.waitForFunction(() => window.__gcNode === "block/2" || String(window.__gcNode).startsWith("block/2"));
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
await page.waitForSelector("[data-testid='matrix-cell']");

const live = await page.evaluate(() => {
  const cell = document.querySelector("[data-testid='matrix-cell']");
  const num = (id) => Number(cell.querySelector(`[data-testid='${id}']`)?.getAttribute("data-value"));
  const frame = window.__gcInspection.getSnapshot().displayed;
  return {
    weight: num("weight-value"),
    xA: num("x-a"),
    yA: num("y-a"),
    cA: num("contrib-a"),
    idsA: frame.A.prefixIds,
    idsB: frame.B.prefixIds,
    pA: frame.A.snapshot.position,
    pB: frame.B.snapshot?.position ?? null,
  };
});

const oracle = await page.evaluate(async (sample) => {
  const scriptUrl = new URL("/wasm/glass-cortex.js?v=gc4.1-gen-v1", location.origin).href;
  const imported = await import(scriptUrl);
  const create = imported.default ?? imported.createGlassCortexModule;
  const mod = await create({
    locateFile: (p) => (p.endsWith(".wasm") ? new URL("/wasm/glass-cortex.wasm?v=gc4.1-gen-v1", location.origin).href : p),
  });
  const [modelBuf, tokBuf] = await Promise.all([
    fetch("/models/stories260K/stories260K.bin").then((r) => r.arrayBuffer()),
    fetch("/models/stories260K/tok512.bin").then((r) => r.arrayBuffer()),
  ]);
  const mp = mod._malloc(modelBuf.byteLength);
  const tp = mod._malloc(tokBuf.byteLength);
  mod.HEAPU8.set(new Uint8Array(modelBuf), mp);
  mod.HEAPU8.set(new Uint8Array(tokBuf), tp);
  const err = mod.initEngine(mp, modelBuf.byteLength, tp, tokBuf.byteLength);
  mod._free(mp);
  mod._free(tp);
  if (err) throw new Error(String(err));
  const vec = new mod.VectorInt();
  for (const id of sample.idsA) vec.push_back(id);
  const opened = mod.openSessionIds(vec);
  vec.delete();
  if (opened.error) throw new Error(opened.error);
  const cap = mod.capturePosition(opened.sessionId, sample.pA);
  if (cap.error) throw new Error(cap.error);
  const desc = [];
  const raw = cap.descriptors;
  const n = raw.size ? raw.size() : raw.length;
  for (let i = 0; i < n; i++) desc.push(raw.size ? raw.get(i) : raw[i]);
  const values = cap.values.size ? Array.from({ length: cap.values.size() }, (_, i) => cap.values.get(i)) : Array.from(cap.values);
  const stage = (s) => desc.find((d) => d.stage === s && d.layer === 2);
  const x = values[stage(9).offsetFloats + 3];
  const y = values[stage(10).offsetFloats + 28];
  const tile = mod.readWeightTile(6, 2, 28, 29, 3, 4);
  const w = tile.data.size ? tile.data.get(0) : tile.data[0];
  mod.closeSession(opened.sessionId);
  const f32 = Math.fround;
  return { w, x, y, c: f32(f32(x) * f32(w)) };
}, live);

await browser.close();

const close = (a, b) => Math.abs(a - b) <= 1e-6;
const ok =
  close(live.weight, oracle.w) &&
  close(live.xA, oracle.x) &&
  close(live.yA, oracle.y) &&
  close(live.cA, oracle.c);
console.log(JSON.stringify({ live, oracle, ok }, null, 2));
if (!ok) process.exit(1);
console.log("PASS independent WASM oracle for L2 Wo[28,3]");
