import { chromium } from "playwright";
import assert from "node:assert/strict";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
page.setDefaultTimeout(45000);
await page.addInitScript(() => {
  const post = Worker.prototype.postMessage;
  window.__startupTraffic = [];
  Worker.prototype.postMessage = function (message, ...args) {
    if (["compare", "computeFibers", "computeSensitivity"].includes(message.type)) {
      window.__startupTraffic.push({ type: message.type, runId: message.runId, promptA: message.promptA, promptB: message.promptB });
    }
    return post.call(this, message, ...args);
  };
});
async function loaded() {
  await page.waitForFunction(() => window.__gcLast?.ok && window.__gcInspection?.getSnapshot().displayed?.A?.snapshot && window.__gcLiveRender?.samples?.length);
  await page.waitForFunction(() => window.__gcNav?.level === 1 && !window.__gcNav.transition);
}
async function verifyDefault() {
  await loaded();
  assert.equal(await page.inputValue("#prompt-a"), "The dog runs");
  assert.equal(await page.inputValue("#prompt-b"), "The cat runs");
  assert.equal(await page.getByTestId("mode-compare").getAttribute("aria-selected"), "true");
  assert.equal(await page.getByTestId("encoding-activations").getAttribute("aria-checked"), "true");
  const state = await page.evaluate(async () => {
    const source = await (await fetch("/src/scene/GlassScene.tsx")).text();
    const { _roots } = await import(source.match(/from "([^"]+@react-three_fiber[^"]+)"/)[1]);
    const { camera } = [..._roots.values()][0].store.getState();
    const { panelCornerPoints } = await import("/src/scene/layoutRuntime.ts");
    const corners = Array.from({ length: 5 }, (_, layer) => panelCornerPoints(layer).map(p => {
      p.project(camera); return [p.x, p.y, p.z];
    })).flat();
    const frame = window.__gcInspection.getSnapshot().displayed;
    const d = frame.A.snapshot.descriptors.find(x => x.layer === 0 && x.stage === 17);
    const sample = window.__gcLiveRender.samples.find(x => x.layer === 0 && x.dim === 10);
    const strip = document.querySelector('[aria-label="Tokens A"]');
    const chips = [...strip.querySelectorAll('[role="option"]')];
    const rect = document.querySelector("canvas").getBoundingClientRect();
    const panels = window.__gcNav.subjects.filter(s => s.id.startsWith("panel/"));
    return { traffic: window.__startupTraffic, mode: window.__gcViewMode, lod: window.__gcLod,
      p: frame.A.snapshot.position, last: frame.A.prefixIds.length - 1,
      selectedLast: chips.at(-1)?.getAttribute("aria-selected"),
      v: frame.A.snapshot.values[d.offsetFloats + 10], sample: sample.value, intensity: sample.intensity,
      panels, corners, rect: { left:rect.left, right:rect.right, top:rect.top, bottom:rect.bottom } };
  });
  assert.equal(state.mode, "explorer"); assert.equal(state.lod, 1);
  assert.equal(state.traffic.filter(x => x.type === "compare").length, 1);
  assert.equal(state.traffic.filter(x => x.type !== "compare").length, 0);
  assert.equal(state.p, state.last); assert.equal(state.selectedLast, "true");
  assert.equal(state.v, state.sample); assert.ok(state.intensity != null);
  assert.equal(state.panels.length, 5);
  assert.ok(state.corners.every(p => p.every(axis => Math.abs(axis) <= 1)));
  assert.ok(state.panels.every(p => p.sx >= state.rect.left && p.sx <= state.rect.right && p.sy >= state.rect.top && p.sy <= state.rect.bottom));
  console.log("PASS first launch defaults, one Compare, last token, activation and LOD1 frame");
}
try {
  await page.goto(`${base}/?gcProbe`, { waitUntil: "domcontentloaded" }); await verifyDefault();
  await page.reload({ waitUntil: "domcontentloaded" }); await verifyDefault();
  await page.fill("#prompt-a", "A different prompt"); await page.click("button.primary");
  await page.waitForFunction(() => window.__startupTraffic.filter(x => x.type === "compare").length === 2 && window.__gcLast?.runId === window.__startupTraffic.filter(x => x.type === "compare").at(-1).runId);
  assert.equal(await page.inputValue("#prompt-a"), "A different prompt");
  assert.equal(await page.evaluate(() => window.__startupTraffic.filter(x => x.type === "compare").at(-1).promptA), "A different prompt");
  console.log("PASS manual Run after startup");

  for (const switchMode of [false, true]) {
    const slow = await browser.newPage();
    let release, notify;
    const blocked = new Promise(resolve => { release = resolve; });
    const requested = new Promise(resolve => { notify = resolve; });
    await slow.addInitScript(() => {
      const post = Worker.prototype.postMessage;
      window.__compares = [];
      Worker.prototype.postMessage = function (message, ...args) {
        if (message.type === "compare") window.__compares.push({ a: message.promptA, b: message.promptB });
        return post.call(this, message, ...args);
      };
    });
    await slow.route("**/models/stories260K/stories260K.bin", async route => {
      notify(); await blocked; await route.continue().catch(() => {});
    });
    try {
      await slow.goto(`${base}/`, { waitUntil: "domcontentloaded" });
      await requested;
      await slow.fill("#prompt-a", "Custom while loading");
      await slow.fill("#prompt-b", "Other while loading");
      if (switchMode) await slow.getByTestId("mode-generate").click();
      else await slow.getByRole("button", { name: "Fibers", exact: true }).click();
      release();
      await slow.waitForFunction(() => window.__gcTimeline?.getSnapshot?.()?.vocabSize === 512);
      if (switchMode) {
        await slow.waitForTimeout(500);
        assert.equal(await slow.getByTestId("mode-generate").getAttribute("aria-selected"), "true");
        assert.deepEqual(await slow.evaluate(() => window.__compares), []);
      } else {
        await slow.waitForFunction(() => window.__gcLast?.ok);
        assert.equal(await slow.evaluate(() => window.__gcViewMode), "fibers");
        assert.deepEqual(await slow.evaluate(() => window.__compares), [{ a: "Custom while loading", b: "Other while loading" }]);
      }
      assert.equal(await slow.inputValue("#prompt-a"), "Custom while loading");
      assert.equal(await slow.inputValue("#prompt-b"), "Other while loading");
      console.log(`PASS edits and ${switchMode ? "Generate" : "view"} during initialization`);
    } finally { release(); await slow.close(); }
  }
} finally { await browser.close(); }
