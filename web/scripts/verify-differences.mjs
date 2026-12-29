/**
 * GC.3.3 difference ranking against live capture. Reference numbers stay in the test.
 */
import assert from "node:assert/strict";
import { chromium } from "playwright";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const REF = {
  xA: -0.125008896,
  xB: 0.0616286248,
  w: 0.034370482,
  cA: -0.0042966162,
  cB: 0.0021182057,
};

const browser = await chromium.launch();
const page = await browser.newPage({viewport:{width:1366,height:768},deviceScaleFactor:1});
await page.goto(base, { waitUntil: "domcontentloaded", timeout: 120_000 });
await page.waitForFunction(
  () => {
    const btn = document.querySelector("button.primary");
    return btn && !btn.disabled && !document.body.innerText.includes("Loading WASM");
  },
  undefined,
  { timeout: 180_000 },
);
await page.fill("#prompt-a", "Once upon a time there was a little dog named Max.");
await page.fill("#prompt-b", "Once upon a time there was a little cat named Max.");
await page.click("button.primary");
await page.waitForFunction(() => window.__gcLast?.ok, undefined, { timeout: 300_000 });

const report = await page.evaluate(async (ref) => {
  const api = window.__gcInspectHarness;
  const last = window.__gcLast;
  if (!api?.analyzeDifferences || !last?.ok) throw new Error("harness missing");
  const p = 15;
  const snapA = await api.capture({ sessionId: last.sessionIdA, position: p, runId: last.runId });
  const snapB = await api.capture({ sessionId: last.sessionIdB, position: p, runId: last.runId });
  const d9 = snapA.descriptors.find((d) => d.layer === 2 && d.stage === 9);
  const xA = snapA.values[d9.offsetFloats + 3];
  const xB = snapB.values[d9.offsetFloats + 3];
  const wTile = await api.readWeight({
    weightId: 6,
    layer: 2,
    r0: 28,
    r1: 29,
    c0: 0,
    c1: 64,
    sessionId: last.sessionIdA,
    runId: last.runId,
  });
  const w = wTile.data[3];
  const focused = await api.analyzeDifferences({
    sessionA: last.sessionIdA,
    sessionB: last.sessionIdB,
    positionA: p,
    positionB: p,
    layer: 2,
    stage: 10,
    metrics: ["contribution"],
    filters: { row: 28, col: 3 },
    limit: 5,
    runId: last.runId,
  });
  const same = await api.analyzeDifferences({
    sessionA: last.sessionIdA,
    sessionB: last.sessionIdA,
    positionA: p,
    positionB: p,
    layer: 2,
    stage: 9,
    metrics: ["signFlip"],
    runId: last.runId,
  });
  const ab = await api.analyzeDifferences({
    sessionA: last.sessionIdA,
    sessionB: last.sessionIdB,
    positionA: p,
    positionB: p,
    layer: 2,
    stage: 10,
    metrics: ["contribution"],
    filters: { row: 28, col: 3 },
    runId: last.runId,
  });
  const ba = await api.analyzeDifferences({
    sessionA: last.sessionIdB,
    sessionB: last.sessionIdA,
    positionA: p,
    positionB: p,
    layer: 2,
    stage: 10,
    metrics: ["contribution"],
    filters: { row: 28, col: 3 },
    runId: last.runId,
  });
  const full = await api.analyzeDifferences({
    sessionA: last.sessionIdA,
    sessionB: last.sessionIdB,
    positionA: p,
    positionB: p,
    metrics: ["contribution"],
    limit: 50,
    runId: last.runId,
  });
  return {
    xA,
    xB,
    w,
    hit: focused.hits[0] ?? null,
    same: same.hits.length,
    ab: ab.hits[0]?.delta ?? null,
    ba: ba.hits[0]?.delta ?? null,
    linearPairs: full.linearPairs,
    top: full.hits.length,
    ref,
  };
}, REF);

await browser.close();

assert.ok(Math.abs(report.xA - REF.xA) < 2e-5, `xA ${report.xA}`);
assert.ok(Math.abs(report.xB - REF.xB) < 2e-5, `xB ${report.xB}`);
assert.ok(Math.abs(report.w - REF.w) < 2e-5, `W ${report.w}`);
assert.ok(report.hit, "missing contribution hit");
assert.equal(report.hit.target.flat, 28 * 64 + 3);
assert.ok(Math.abs(report.hit.a - REF.cA) < 2e-5, `cA ${report.hit.a}`);
assert.ok(Math.abs(report.hit.b - REF.cB) < 2e-5, `cB ${report.hit.b}`);
assert.equal(report.same, 0);
assert.ok(report.ab != null && report.ba != null && Math.abs(report.ab + report.ba) < 1e-6);
assert.equal(report.linearPairs, 259328);
assert.ok(report.top <= 50);
console.log("verify-differences: ok", JSON.stringify({ linearPairs: report.linearPairs, top: report.top, cA: report.hit.a, cB: report.hit.b }));
