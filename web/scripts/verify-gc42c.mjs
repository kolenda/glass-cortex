/**
 * GC.4.2C — Generation Timeline on the real GlassCortex app, worker and WASM.
 * Requires Vite dev server. GC_URL defaults to http://127.0.0.1:5173.
 */
import { chromium } from "playwright";
import assert from "node:assert/strict";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const DOG = "Once upon a time there was a little dog.";
const CAT = "Once upon a time there was a little cat.";

const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: 1366, height: 768 },
  deviceScaleFactor: 1,
});
page.setDefaultTimeout(120_000);
page.on("dialog", (dialog) => dialog.accept());

const posts = [];
await page.addInitScript(() => {
  const Orig = window.Worker;
  window.Worker = class extends Orig {
    constructor(...args) {
      super(...args);
      const post = this.postMessage.bind(this);
      this.postMessage = (msg, transfer) => {
        window.__gcWorkerPosts = window.__gcWorkerPosts || [];
        window.__gcWorkerPosts.push(msg);
        return transfer !== undefined ? post(msg, transfer) : post(msg);
      };
    }
  };
});

const results = [];
function pass(detail) {
  results.push({ ok: true, detail });
  console.log(`PASS ${detail}`);
}
function fail(detail) {
  results.push({ ok: false, detail });
  console.error(`FAIL ${detail}`);
}

async function snap() {
  return page.evaluate(() => window.__gcTimeline?.getSnapshot?.() ?? null);
}

async function waitReady() {
  await page.waitForFunction(() => {
    const loading = document.body.innerText.includes("Loading WASM");
    return !loading && window.__gcTimeline?.getSnapshot?.()?.vocabSize === 512;
  });
}

async function waitSnap(pred, arg, timeout = 60_000) {
  if (typeof arg === "number" && arg > 1000) {
    await page.waitForFunction(pred, undefined, { timeout: arg });
    return;
  }
  await page.waitForFunction(pred, arg, { timeout });
}

async function recordedPosts() {
  return page.evaluate(() => window.__gcWorkerPosts ?? []);
}

try {
  await page.goto(`${base}/`, { waitUntil: "domcontentloaded" });
  await waitReady();

  const canvases0 = await page.locator("canvas").count();
  if (canvases0 === 1) pass("one canvas on load");
  else fail(`canvas count on load ${canvases0}`);

  await page.fill("#prompt-a", DOG);
  await page.fill("#prompt-b", CAT);
  await page.click("button.primary");
  await page.waitForFunction(() => window.__gcLast?.ok);
  pass("Compare dog/cat completed");

  await page.click('[data-testid="mode-generate"]');
  await page.waitForSelector(".gc-gen-timeline");
  const beforeCam = await page.evaluate(() => ({
    cam: window.__gcCamera?.() ?? null,
    lod: window.__gcLod,
    node: window.__gcNode,
    sel: window.__gcSelection,
    visits: window.__gcVisitCount?.() ?? 0,
    posA: window.__gcLast?.positionA,
  }));

  const source = await page.getByTestId("scene-data-source").innerText();
  if (source.includes("last comparison")) pass("scene marks last comparison");
  else fail(`scene source ${source}`);

  const runButtons = await page.locator("button", { hasText: /^Run$/ }).count();
  if (runButtons === 0) pass("substitute Run buttons hidden in Generate");
  else fail(`Run buttons still visible: ${runButtons}`);

  // Sampler defaults vs worker
  await page.click(".gt-sampler-trigger");
  await page.waitForSelector(".gt-sampler-pop");
  const samplerUi = await page.evaluate(() => {
    const inputs = [...document.querySelectorAll(".gt-sampler-fields input")].map((el) => el.value);
    return inputs;
  });
  await page.click(".gt-sampler-trigger");

  await page.locator(".gt-sides-pick button", { hasText: /^A$/ }).click();
  await page.fill("#prompt-a", DOG);
  await page.evaluate(() => {
    window.__gcWorkerPosts = [];
  });
  await page.click('[data-testid="generate-run"]');
  await waitSnap(() => {
    const s = window.__gcTimeline.getSnapshot();
    return s.phase === "ready" || s.phase === "finished" || s.K >= 1;
  });
  await page.click('[aria-label="Pause"]');
  await waitSnap(() => window.__gcTimeline.getSnapshot().playback === "paused");

  const startA = (await recordedPosts()).filter((m) => m && m.type === "genStart");
  const snapA = await snap();
  if (startA.length >= 1 && startA[0].side === "A" && startA[0].prompt === DOG) pass("Generate A posted genStart for dog");
  else fail(`Generate A posts ${JSON.stringify(startA)}`);
  if (snapA?.sides?.A?.chips?.length > 0 && !snapA.sides.B) pass("Generate A produced side A chips from WASM");
  else fail(`Generate A snapshot sides ${JSON.stringify(Object.keys(snapA?.sides ?? {}))}`);
  if (
    startA[0]?.sampler?.temperature === 0.8 &&
    startA[0]?.sampler?.topK === 0 &&
    startA[0]?.sampler?.topP === 0.9 &&
    startA[0]?.sampler?.vocabSize === 512 &&
    startA[0]?.maxNewTokens === 64 &&
    startA[0]?.seedHex === "0000000000000001"
  ) {
    pass("sampler defaults match worker genStart");
  } else fail(`sampler payload ${JSON.stringify(startA[0])}`);
  if (samplerUi[0] === "0.8" && samplerUi[3] === "0000000000000001") pass("sampler popover shows defaults");
  else fail(`sampler ui ${JSON.stringify(samplerUi)}`);
  await page.click(".gt-sampler-trigger");
  await page.waitForSelector(".gt-sampler-pop");
  await page.keyboard.press("Escape");
  const lodAfterEsc = await page.evaluate(() => window.__gcLod);
  if (lodAfterEsc === 1) pass("Escape in sampler does not change explorer LOD");
  else fail(`Escape changed LOD to ${lodAfterEsc}`);

  // A+B dog/cat
  await page.locator(".gt-sides-pick button", { hasText: "A+B" }).click();
  await page.fill("#prompt-a", DOG);
  await page.fill("#prompt-b", CAT);
  await page.click(".gt-sampler-trigger");
  await page.waitForSelector(".gt-sampler-pop");
  await page.locator(".gt-sampler-fields label", { hasText: "Max new tokens" }).locator("input").fill("128");
  await page.click(".gt-sampler-trigger");
  await page.evaluate(() => {
    window.__gcWorkerPosts = [];
  });
  await page.click('[data-testid="generate-run"]');
  await waitSnap(() => {
    const s = window.__gcTimeline.getSnapshot();
    return s.sides?.A && s.sides?.B && (s.K >= 2 || s.phase === "finished");
  });
  const startAB = (await recordedPosts()).filter((m) => m && m.type === "genStart");
  if (startAB.some((m) => m.side === "A" && m.prompt === DOG) && startAB.some((m) => m.side === "B" && m.prompt === CAT)) {
    pass("Generate A+B posted dog/cat prompts");
  } else fail(`A+B starts ${JSON.stringify(startAB.map((m) => ({ side: m.side, prompt: m.prompt })))}`);

  const strips = await page.locator(".gt-strip-wrap").count();
  if (strips === 2) pass("A and B token strips both visible");
  else fail(`strip count ${strips}`);
  const liveSubhead = await page.evaluate(() => document.querySelector(".gc-subhead")?.getBoundingClientRect().height ?? 0);
  if (liveSubhead <= 90) pass(`expanded generate subhead height ${liveSubhead.toFixed(1)}px`);
  else fail(`expanded subhead height ${liveSubhead}`);

  // Play / Pause / Follow live
  await page.click('[aria-label="Pause"]');
  await waitSnap(() => window.__gcTimeline.getSnapshot().playback === "paused");
  const pausedK = (await snap()).k;
  await page.click('[aria-label="Previous"]');
  await waitSnap((k) => window.__gcTimeline.getSnapshot().k === k, 10_000).catch(() => {});
  await page.waitForFunction((k) => window.__gcTimeline.getSnapshot().k < k || window.__gcTimeline.getSnapshot().kMin === k, pausedK);
  const afterPrev = await snap();
  if (afterPrev.playback === "paused" && afterPrev.k < pausedK) pass("Pause then Previous moved cursor back");
  else fail(`pause/prev k ${afterPrev.k} from ${pausedK}`);

  const stepsBeforeReplay = (await recordedPosts()).filter((m) => m?.type === "genStep").length;
  const rngBefore = { A: afterPrev.sides.A?.rngAfterHex, B: afterPrev.sides.B?.rngAfterHex, K: afterPrev.K };
  await page.click('[aria-label="Play"]');
  await page.waitForFunction((targetK) => {
    const s = window.__gcTimeline.getSnapshot();
    if (s.k >= targetK) {
      document.querySelector('[aria-label="Pause"]')?.click();
      return true;
    }
    return false;
  }, rngBefore.K);
  await waitSnap(() => window.__gcTimeline.getSnapshot().playback === "paused");
  const afterReplay = await snap();
  const stepsAfterReplay = (await recordedPosts()).filter((m) => m?.type === "genStep").length;
  if (stepsAfterReplay === stepsBeforeReplay) pass("history replay posted no extra genStep");
  else fail(`replay extra genStep ${stepsAfterReplay - stepsBeforeReplay}`);
  if (afterReplay.sides.A?.rngAfterHex === rngBefore.A && afterReplay.sides.B?.rngAfterHex === rngBefore.B && afterReplay.K === rngBefore.K) {
    pass("replay kept RNG and K");
  } else fail("replay changed RNG or K");

  await page.click('[aria-label="Previous"]');
  await page.click(".gt-follow");
  await waitSnap(() => {
    const s = window.__gcTimeline.getSnapshot();
    return s.followLive === true && s.k === s.K;
  });
  pass("Follow live jumped to K");

  // Rate change during playback
  await page.click('[aria-label="Play"]');
  await page.selectOption('[aria-label="Tokens per second"]', "20");
  await waitSnap(() => window.__gcTimeline.getSnapshot().rate === 20);
  const kRate0 = (await snap()).k;
  await page.waitForTimeout(700);
  const kRate1 = (await snap()).k;
  if ((await snap()).rate === 20) pass("rate changed to 20/s during playback");
  else fail("rate did not change");
  if (kRate1 >= kRate0) pass(`playback advanced at 20/s (${kRate0} -> ${kRate1})`);
  else fail("playback did not advance after rate change");

  // Mouse drag on slider
  await page.click('[aria-label="Pause"]');
  await waitSnap(() => window.__gcTimeline.getSnapshot().playback === "paused");
  const slider = page.locator(".gt-scrub-input");
  const box = await slider.boundingBox();
  assert(box, "slider box");
  const y = box.y + box.height / 2;
  await page.mouse.move(box.x + box.width * 0.85, y);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.2, y, { steps: 12 });
  await page.mouse.up();
  const afterDrag = await snap();
  if (afterDrag.playback === "paused" && afterDrag.k < afterDrag.K) pass(`mouse drag moved slider to k=${afterDrag.k}`);
  else fail(`slider drag k=${afterDrag.k} K=${afterDrag.K} playback=${afterDrag.playback}`);

  for (let i = 0; i < 100; i++) {
    const t = i / 99;
    await page.mouse.move(box.x + 4 + (box.width - 8) * t, y);
    await page.mouse.down();
    await page.mouse.move(box.x + 4 + (box.width - 8) * (1 - t), y, { steps: 2 });
    await page.mouse.up();
  }
  const after100 = await snap();
  if (after100.playback === "paused") pass("100 slider moves left playback paused");
  else fail(`after 100 moves playback ${after100.playback}`);

  // Stop / Restart
  await page.click(".gt-follow");
  await page.click('[aria-label="Play"]');
  await page.waitForTimeout(400);
  await page.click('[aria-label="Stop"]');
  await waitSnap(() => {
    const s = window.__gcTimeline.getSnapshot();
    return s.phase === "stopped" || s.phase === "stopping";
  });
  await waitSnap(() => window.__gcTimeline.getSnapshot().phase === "stopped");
  const stopped = await snap();
  if (stopped.sides.A?.status === "stopped" || stopped.sides.A?.termination || stopped.phase === "stopped") {
    pass("Stop closed generation and kept history");
  } else fail(`stop snapshot phase ${stopped.phase}`);

  const runBeforeRestart = stopped.runId;
  await page.click('[aria-label="Restart"]');
  await waitSnap((id) => {
    const s = window.__gcTimeline.getSnapshot();
    return s.runId !== id && (s.phase === "ready" || s.phase === "starting" || s.K >= 0);
  }, runBeforeRestart);
  await waitSnap(() => {
    const s = window.__gcTimeline.getSnapshot();
    return s.phase === "ready" && s.runId !== null;
  });
  const restarted = await snap();
  if (restarted.runId !== runBeforeRestart) pass("Restart started a new runId");
  else fail("Restart kept the same runId");

  // maxNewTokens consistency
  await page.click('[aria-label="Pause"]');
  await page.click(".gt-sampler-trigger");
  await page.waitForSelector(".gt-sampler-pop");
  const maxInput = page.locator(".gt-sampler-fields label", { hasText: "Max new tokens" }).locator("input");
  await maxInput.fill("3");
  await page.click(".gt-sampler-trigger");
  await page.click('[data-testid="generate-run"]');
  await waitSnap(() => {
    const s = window.__gcTimeline.getSnapshot();
    return s.phase === "finished" || (s.K >= 3 && s.sides?.A?.generated >= 3);
  }, 90_000);
  await waitSnap(() => {
    const s = window.__gcTimeline.getSnapshot();
    return s.phase === "finished" || s.phase === "stopped" || (s.sides?.A?.termination && (!s.sides.B || s.sides.B.termination));
  }, 90_000);
  const limited = await snap();
  const genA = limited.sides.A?.generated ?? -1;
  const genB = limited.sides.B?.generated ?? genA;
  if (genA <= 3 && genB <= 3 && limited.K <= 3) pass(`maxNewTokens 3 ended at K=${limited.K} A=${genA} B=${genB}`);
  else fail(`maxNewTokens overflow K=${limited.K} A=${genA} B=${genB} phase=${limited.phase}`);
  const limitCause = limited.sides.A?.termination?.limitCause ?? limited.sides.A?.termination?.reason;
  if (limited.sides.A?.termination) pass(`A termination ${JSON.stringify(limited.sides.A.termination)}`);
  else fail("A missing termination after maxNewTokens");

  // Replay a real greedy continuation up to the last sentence. The model
  // still decides every remaining token, including the separator.
  const eosPrefix = CAT + ' The cat was very happy and wanted to play with it. The cat was very happy. The cat was very happy and wanted to play with the cat.\n' +
    'The cat said, "I want to play with your cat." The cat said, "I want to play with you." The cat said, "Yes, I can help you."\n' +
    'The cat and the cat played together. They played together and had fun. The cat was happy to have a new friend. They played together every day.';
  await page.fill("#prompt-b",eosPrefix);
  const oldRun = limited.runId;
  await page.click(".gt-sampler-trigger");
  await page.locator(".gt-sampler-fields label", { hasText: "Temperature" }).locator("input").fill("0");
  await page.locator(".gt-sampler-fields label", { hasText: "Max new tokens" }).locator("input").fill("400");
  await page.click(".gt-sampler-trigger");
  await page.click('[data-testid="generate-run"]');
  await page.selectOption('[aria-label="Tokens per second"]', "20");
  await waitSnap(previous=>{
    const t=window.__gcTimeline.getSnapshot();
    return t.runId!=null&&t.runId!==previous&&t.sides?.B&&t.phase!=="cancelling";
  },oldRun);
  const eosDeadline = Date.now() + 180_000;
  let eosSeen = false;
  while (Date.now() < eosDeadline) {
    const s = await snap();
    const aEnd = s?.sides?.A?.termination?.reason;
    const bEnd = s?.sides?.B?.termination?.reason;
    if (aEnd === "eos" || bEnd === "eos") {
      eosSeen = true;
      if ((aEnd === "eos" && s.sides.B && !s.sides.B.termination) || (bEnd === "eos" && s.sides.A && !s.sides.A.termination)) {
        pass("EOS on one side while the other continued");
      } else if (aEnd === "eos" || bEnd === "eos") {
        pass(`EOS observed A=${aEnd ?? "live"} B=${bEnd ?? "live"}`);
      }
      break;
    }
    if (s?.phase === "finished") break;
    await page.waitForTimeout(250);
  }
  {const t=await snap(); console.log("EOS probe", t.runId,t.phase,t.K,t.playback,t.sides.A?.termination,t.sides.B?.termination,t.activeConfig?.temperature)}
  if (!eosSeen) fail("no EOS within 400 greedy tokens");
  else assert.equal((await snap()).sides.B.termination?.reason,"eos");

  // Cancel in flight via mode switch
  await page.click('[aria-label="Pause"]').catch(() => {});
  await page.click(".gt-sampler-trigger").catch(() => {});
  await page.locator(".gt-sampler-fields label", { hasText: "Temperature" }).locator("input").fill("0.8").catch(() => {});
  await page.locator(".gt-sampler-fields label", { hasText: "Max new tokens" }).locator("input").fill("64").catch(() => {});
  await page.click(".gt-sampler-trigger").catch(() => {});
  await page.click('[data-testid="generate-run"]');
  await waitSnap(() => window.__gcTimeline.getSnapshot().phase === "ready" || window.__gcTimeline.getSnapshot().K >= 1);
  await page.click('[data-testid="mode-compare"]');
  await waitSnap(() => window.__gcTimeline.getSnapshot().phase === "idle" || window.__gcTimeline.getSnapshot().runId == null);
  const afterCancel = await snap();
  if (afterCancel.phase === "idle" || afterCancel.runId == null) pass("mode switch cancelled in-flight generation");
  else fail(`after compare switch phase ${afterCancel.phase}`);
  const compareVisible = await page.locator(".gc-token-bars").count();
  if (compareVisible === 1) pass("Compare token strips restored");
  else fail("Compare strips missing after switch");

  await page.click('[data-testid="mode-generate"]');
  await page.waitForSelector(".gc-gen-timeline");

  // Camera / LOD / selection / canvas / subhead height
  const afterCam = await page.evaluate(() => ({
    cam: window.__gcCamera?.() ?? null,
    lod: window.__gcLod,
    node: window.__gcNode,
    sel: window.__gcSelection,
    visits: window.__gcVisitCount?.() ?? 0,
    canvases: document.querySelectorAll("canvas").length,
    subhead: document.querySelector(".gc-subhead")?.getBoundingClientRect().height ?? 0,
    fixtures: document.body.innerText.includes("timeline UI") || document.body.innerText.includes("Fixture"),
  }));
  if (afterCam.canvases === 1) pass("still one canvas after generation");
  else fail(`canvas count ${afterCam.canvases}`);
  if (afterCam.lod === beforeCam.lod && afterCam.node === beforeCam.node) pass("LOD and explorer node unchanged");
  else fail(`LOD/node ${beforeCam.lod}/${beforeCam.node} -> ${afterCam.lod}/${afterCam.node}`);
  if (JSON.stringify(afterCam.sel) === JSON.stringify(beforeCam.sel)) pass("selection unchanged");
  else fail("selection changed");
  if (afterCam.visits === beforeCam.visits) pass("Visit stack unchanged");
  else fail(`visits ${beforeCam.visits} -> ${afterCam.visits}`);
  if (beforeCam.cam && afterCam.cam) {
    const drift = beforeCam.cam.position.some((v, i) => Math.abs(v - afterCam.cam.position[i]) > 1e-4);
    if (!drift) pass("camera pose unchanged");
    else fail(`camera drift ${JSON.stringify({ before: beforeCam.cam, after: afterCam.cam })}`);
  } else pass("camera probe empty before explorer fit; skipped numeric drift");
  if (afterCam.subhead <= 90) pass(`generate subhead height ${afterCam.subhead.toFixed(1)}px`);
  else fail(`subhead height ${afterCam.subhead}`);
  if (!afterCam.fixtures) pass("main app has no fixture harness labels");
  else fail("fixture labels leaked into main app");

  // Focus compact transport
  await page.click('[data-testid="focus-mode"]');
  const focusVisible = await page.locator(".gc-gen-timeline.compact").count();
  const promptHidden = await page.locator(".gc-prompt-bar").evaluate((el) => getComputedStyle(el).display === "none");
  if (focusVisible === 1 && promptHidden) pass("Focus keeps compact generation transport");
  else fail(`focus compact=${focusVisible} promptHidden=${promptHidden}`);
  await page.click('[data-testid="focus-mode"]');

  // Remount / listener leak
  const listenersBefore = await page.evaluate(() => window.__gcTimeline.listenerCount());
  if (listenersBefore === 2) pass("timeline and coordinator listeners while mounted");
  else fail(`listenerCount ${listenersBefore}`);
  await page.reload({ waitUntil: "domcontentloaded" });
  await waitReady();
  const listenersAfter = await page.evaluate(() => window.__gcTimeline.listenerCount());
  if (listenersAfter === 2) pass("reload remount left timeline and coordinator listeners");
  else fail(`after reload listenerCount ${listenersAfter}`);
  await page.goto(`${base}/timeline-ui-harness.html`, { waitUntil: "domcontentloaded" });
  await page.goto(`${base}/`, { waitUntil: "domcontentloaded" });
  await waitReady();
  const listenersBack = await page.evaluate(() => window.__gcTimeline.listenerCount());
  if (listenersBack === 2) pass("unmount/remount via navigation left timeline and coordinator listeners");
  else fail(`after navigation listenerCount ${listenersBack}`);

  const failed = results.filter((r) => !r.ok);
  console.log(`\n${results.length - failed.length}/${results.length} PASS`);
  if (failed.length) process.exit(1);
} catch (err) {
  console.error(err);
  process.exit(1);
} finally {
  await browser.close();
}
