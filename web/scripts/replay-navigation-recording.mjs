/**
 * Replay user inputs; compare LOD, picks, camera (not drive camera from recording).
 */
import { chromium } from "playwright";
import { readFileSync } from "fs";

const recordingPath = process.argv[2];
const base = process.argv[3] ?? process.env.GC_URL ?? "http://127.0.0.1:5173";
if (!recordingPath) {
  console.error("Usage: node scripts/replay-navigation-recording.mjs <recording.json> [url]");
  process.exit(1);
}

const data = JSON.parse(readFileSync(recordingPath, "utf8"));
const initial = data.initialState ?? {};
const isV2 = data.version === 2;
const events = (data.events ?? []).filter((e) => e.kind === "input");

async function ready(page) {
  await page.waitForFunction(() => {
    const btn = document.querySelector("button.primary");
    return btn && !btn.disabled && !document.body.innerText.includes("Loading WASM");
  }, undefined, { timeout: 180_000 });
}

async function applyInitial(page) {
  if (initial.viewMode === "explorer") await page.click("text=Explorer");
  if (initial.viewMode === "fibers") await page.click("text=Fibers");
  if (initial.explorerLod != null) {
    const btn = page.getByTestId(`explorer-lod-${initial.explorerLod}`);
    if (await btn.count()) await btn.click();
  }
  if (initial.focusMode) await page.getByTestId("focus-mode").click();
}

async function main() {
  if (data.replay?.fidelity === "partial") {
    console.warn("WARNING: recording has dropped events — replay may diverge:", data.replay.reason);
  }

  const browser = await chromium.launch({ args: ["--enable-webgl", "--use-gl=angle", "--ignore-gpu-blocklist"] });
  const vp = initial.viewport ?? { width: 1366, height: 768, dpr: 1 };
  const page = await browser.newPage({
    viewport: { width: vp.width, height: vp.height },
    deviceScaleFactor: vp.dpr ?? 1,
  });
  await page.goto(base, { waitUntil: "domcontentloaded", timeout: 120_000 });
  await ready(page);
  await applyInitial(page);
  await page.waitForTimeout(300);

  const divergences = [];
  let lastT = 0;

  const recordedDecisions = (data.events ?? []).filter((e) => e.kind === "decision" || (e.kind === "navigation" && isV2 === false));
  const recordedCameras = (data.events ?? []).filter((e) => e.kind === "camera");

  for (const ev of events) {
    const waitMs = Math.max(0, Math.min(500, ev.t - lastT));
    if (waitMs > 0) await page.waitForTimeout(waitMs);
    lastT = ev.t;

    if (isV2) {
      const x = ev.clientX;
      const y = ev.clientY;
      if (ev.gestureClass === "wheel" && ev.wheel) {
        await page.mouse.move(x, y);
        await page.mouse.wheel(ev.wheel.deltaX ?? 0, ev.wheel.deltaY);
      } else if (ev.gestureClass === "click") {
        await page.mouse.click(x, y);
      } else if (ev.gestureClass === "dblclick") {
        await page.mouse.dblclick(x, y);
      } else if (ev.domType === "pointerdown") {
        await page.mouse.move(x, y);
        await page.mouse.down({ button: ev.button === 2 ? "right" : "left" });
      } else if (ev.domType === "pointerup") {
        await page.mouse.up({ button: ev.button === 2 ? "right" : "left" });
      } else if (ev.domType === "pointermove") {
        await page.mouse.move(x, y);
      }
    } else {
      const input = ev.input;
      if (!input) continue;
      if (input.type === "pointer") {
        const btn = input.button === 2 ? "right" : "left";
        if (input.phase === "move") await page.mouse.move(input.x, input.y);
        else if (input.phase === "down") {
          await page.mouse.move(input.x, input.y);
          await page.mouse.down({ button: btn });
        } else if (input.phase === "up") await page.mouse.up({ button: btn });
      } else if (input.type === "wheel") {
        await page.mouse.move(input.x, input.y);
        await page.mouse.wheel(0, input.deltaY);
      } else if (input.type === "click") {
        await page.mouse.click(input.x, input.y);
      } else if (input.type === "dblclick") {
        await page.mouse.dblclick(input.x, input.y);
      }
    }
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  }

  const live = await page.evaluate(() => ({
    level: window.__gcNav?.level,
    detail: window.__gcExplorerDetail?.mode,
    camera: window.__gcViewCamera,
  }));

  const expectedFinal = data.finalState;
  if (expectedFinal) {
    if (live.level !== undefined && expectedFinal.explorerLod != null && live.level !== expectedFinal.explorerLod) {
      divergences.push({ field: "lod", expected: expectedFinal.explorerLod, live: live.level });
    }
  }

  console.log("Replay finished.");
  console.log("Live LOD:", live.level, "detail:", live.detail);
  console.log("Recorded decisions:", recordedDecisions.length, "camera samples:", recordedCameras.length);
  if (divergences.length) {
    console.log("Divergences:", JSON.stringify(divergences, null, 2));
    process.exitCode = 2;
  } else {
    console.log("No LOD divergence vs finalState (coarse check).");
  }
  await browser.close();
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});