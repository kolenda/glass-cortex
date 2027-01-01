import assert from "node:assert/strict";
import { browser } from "./r1/browser.mjs";
import { generate } from "./gc43-contract.mjs";

const u = await browser();
const { p } = u;
try {
  await u.test("mode-generate").click();
  await generate(p);
  await p.waitForFunction(() => tl().K >= 3);
  await u.pause();
  await u.button("Explorer").click();
  await u.lod(3);
  await u.lod(4);
  const visible = p.locator('.scene-stage[data-presentation-covered="false"]');
  await visible.waitFor();
  await p.evaluate(() => {
    window.presentationSamples = [];
    const sample = () => {
      const stage = document.querySelector(".scene-stage");
      const inspector = document.querySelector(".gc-explorer-inspector-col");
      window.presentationSamples.push({
        covered: stage?.dataset.presentationCovered === "true",
        inert: stage?.inert && inspector?.inert,
        hidden: getComputedStyle(document.querySelector(".glass-canvas")).visibility === "hidden",
        frame: document.querySelector('[data-testid="address"]')?.dataset.frameId,
        canvas: cv.dataset.gcFrameId,
        cursor: tl().k,
      });
      if (window.presentationSamples.length < 240) requestAnimationFrame(sample);
    };
    requestAnimationFrame(sample);
  });
  const live = p.locator('button[title="Follow live tip"]');
  if (await live.getAttribute("aria-pressed") === "false") await live.click();
  await u.label("Play").click();
  await p.waitForTimeout(5000);
  await u.pause();
  await u.seek(1);
  await visible.waitFor();
  const samples = await p.evaluate(() => window.presentationSamples);
  const shown = samples.filter(s => !s.covered && s.frame && s.canvas);
  assert.ok(new Set(shown.map(s => s.frame)).size >= 2, "Play reveals multiple frames");
  assert.ok(new Set(shown.map(s => s.cursor)).size >= 2, "Play advances the cursor");
  assert.ok(shown.every(s => s.frame === s.canvas), "visible DOM and Canvas agree");
  assert.ok(samples.some(s => s.covered), "observed presentation transition");
  assert.ok(samples.filter(s => s.covered).every(s => s.inert && s.hidden), "transition blocks and hides data");
  assert.equal(await p.evaluate(() => tl().k), 1);
  console.log(`PASS presentation: ${shown.length} visible samples, ${new Set(shown.map(s => s.frame)).size} distinct frames`);
} finally {
  await u.b.close();
}
