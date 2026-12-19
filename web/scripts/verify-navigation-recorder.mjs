/**
 * GC.3.4A.1 — recorder smoke via Playwright + export validation.
 */
import { chromium } from "playwright";
import { mkdirSync, writeFileSync } from "fs";
import { join } from "path";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const outDir = join(process.cwd(), "..", ".gc", "navigation-recordings");

async function ready(page) {
  await page.waitForFunction(() => {
    const btn = document.querySelector("button.primary");
    return btn && !btn.disabled && !document.body.innerText.includes("Loading WASM");
  }, undefined, { timeout: 180_000 });
}

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

function validateExport(data) {
  assert(data.format === "glasscortex.navigationRecording", "format");
  assert(data.version === 2, `version ${data.version}`);
  assert(data.initialState && typeof data.initialState === "object", "initialState");
  assert(data.finalState && typeof data.finalState === "object", "finalState");
  const evInitial = data.events.filter((e) => e.kind === "meta" && e.name === "initialState");
  assert(evInitial.length === 0, `no initialState meta events, got ${evInitial.length}`);
  const cameras = data.events.filter((e) => e.kind === "camera");
  assert(cameras.length >= 4, `camera events ${cameras.length}`);
  const markers = data.events.filter((e) => e.kind === "marker");
  assert(markers.length >= 1, "marker");
  const emptyClicks = data.events.filter(
    (e) => e.kind === "input" && e.gestureClass === "click" && e.pick?.status === "no_hit",
  );
  assert(emptyClicks.length >= 1, "empty canvas click");
  const wheels = data.events.filter((e) => e.kind === "input" && e.gestureClass === "wheel");
  assert(wheels.length >= 2, "wheel inputs");
  const decisions = data.events.filter((e) => e.kind === "decision");
  assert(decisions.length >= 1, "decisions");
}

async function main() {
  mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch({ args: ["--enable-webgl", "--use-gl=angle", "--ignore-gpu-blocklist"] });
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
  const url = new URL(base);
  url.searchParams.set("gcProbe", "1");
  await page.goto(url.toString(), { waitUntil: "domcontentloaded", timeout: 120_000 });
  await ready(page);
  await page.click("text=Explorer");
  await page.fill("#prompt-a", "Once upon a time there was a little dog named Max.");
  await page.fill("#prompt-b", "Once upon a time there was a little cat named Max.");
  await page.click("button.primary");
  await page.waitForFunction(() => window.__gcLast?.ok, undefined, { timeout: 180_000 });
  await page.waitForFunction(() => window.__gcNavDiagnostics?.startRecording, undefined, { timeout: 10_000 });

  const headerInit = await page.evaluate(() => {
    window.__gcNavDiagnostics.patch({ recordingName: "playwright-smoke" });
    window.__gcNavDiagnostics.startRecording();
    return JSON.stringify(JSON.parse(window.__gcNavDiagnostics.exportJson()).initialState);
  });

  const canvas = page.locator("canvas[data-engine]");
  const box = await canvas.boundingBox();
  assert(box, "canvas box");
  const cx = box.x + box.width / 2;
  const cy = box.y + box.height / 2;

  await page.mouse.move(cx - 80, cy);
  await page.mouse.down();
  await page.mouse.move(cx + 60, cy, { steps: 8 });
  await page.mouse.up();
  await page.mouse.move(cx, cy);
  await page.mouse.down({ button: "right" });
  await page.mouse.move(cx + 40, cy - 30, { steps: 6 });
  await page.mouse.up({ button: "right" });

  for (let i = 0; i < 6; i++) {
    await page.mouse.wheel(0, i % 2 ? 120 : -120);
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  }

  await page.getByTestId("explorer-lod-0").click().catch(() => {});
  await page.waitForTimeout(400);
  const gate = await page.evaluate(() => {
    const g = window.__gcNav?.subjects?.find((s) => s.id === "block/1/13");
    return g ? { x: g.sx, y: g.sy } : null;
  });
  if (gate) {
    await page.mouse.dblclick(gate.x, gate.y);
    await page.waitForTimeout(500);
  }

  await page.mouse.dblclick(box.x + 12, box.y + 12);
  await page.keyboard.press("F8");
  await page.waitForTimeout(300);

  const exported = await page.evaluate(() => {
    window.__gcNavDiagnostics.markProblem("end");
    window.__gcNavDiagnostics.stopRecording();
    return window.__gcNavDiagnostics.exportJson();
  });

  const data = JSON.parse(exported);
  validateExport(data);
  assert(JSON.stringify(data.initialState) === headerInit, "initialState unchanged after gestures");
  writeFileSync(join(outDir, "playwright-smoke-v2.json"), JSON.stringify(data, null, 2));

  await browser.close();
  console.log("verify-navigation-recorder: OK", join(outDir, "playwright-smoke-v2.json"));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});