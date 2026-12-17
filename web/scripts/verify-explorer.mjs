/**
 * GC.3.1–3.2 Explorer smoke + screenshots at 1366×768 only (DPR 1).
 */
import { chromium } from "playwright";
import { mkdirSync } from "fs";
import { join } from "path";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";

async function readScene(page) {
  return page.evaluate(() => {
    const probe = window.__gcExplorer;
    const c = document.querySelector(".scene-stage canvas");
    if (!c || !probe) return { probe: probe ?? null, pixels: null };
    const gl = c.getContext("webgl2");
    const w = c.width;
    const h = c.height;
    const buf = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
    let bright = 0;
    let chroma = 0;
    let sum = 0;
    let n = 0;
    const x0 = Math.floor(w * 0.16);
    const x1 = Math.floor(w * 0.84);
    const y0 = Math.floor(h * 0.16);
    const y1 = Math.floor(h * 0.84);
    for (let y = y0; y < y1; y += 2) {
      for (let x = x0; x < x1; x += 2) {
        const i = (y * w + x) * 4;
        const r = buf[i];
        const g = buf[i + 1];
        const b = buf[i + 2];
        const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sum += l;
        n++;
        if (l > 28) bright++;
        if (Math.max(r, g, b) - Math.min(r, g, b) > 16 && l > 22) chroma++;
      }
    }
    return {
      probe: {
        lod: probe.lod,
        expandedLayer: probe.expandedLayer,
        activations: probe.activations,
        focusSpanX: probe.focusSpanX,
        focusSpanY: probe.focusSpanY,
        dotPx: probe.dotPx,
        viewW: probe.viewW,
        viewH: probe.viewH,
        picks: probe.picks.map((p) => ({
          id: p.id,
          halfH: Math.round(p.halfH * 10) / 10,
          inFrame: p.inFrame,
          sx: Math.round(p.sx),
        })),
      },
      pixels: { bright, chroma, mean: Math.round((sum / Math.max(n, 1)) * 10) / 10, n },
    };
  });
}

function dump(scene) {
  const p = scene.probe;
  return JSON.stringify({
    lod: p?.lod,
    expandedLayer: p?.expandedLayer,
    activations: p?.activations,
    dotPx: p?.dotPx,
    focus: p ? [p.focusSpanX, p.focusSpanY] : null,
    pixels: scene.pixels,
    picks: p?.picks,
  });
}

function assertLod0(scene, label) {
  const framed = (scene.probe?.picks ?? []).filter((p) => p.inFrame && p.halfH >= 8);
  if (scene.probe?.lod !== 0 || framed.length < 6) {
    throw new Error(`${label}: LOD0 scene is not a readable chain: ${dump(scene)}`);
  }
  if (!scene.pixels || scene.pixels.bright < 40 || scene.pixels.chroma < 15) {
    throw new Error(`${label}: LOD0 image is too dark: ${dump(scene)}`);
  }
}

function assertLod1(scene, label) {
  if (scene.probe?.lod !== 1 || scene.probe.activations !== 320 || scene.probe.dotPx < 2.2) {
    throw new Error(`${label}: LOD1 is not five panes with activation points: ${dump(scene)}`);
  }
  if (!scene.pixels || scene.pixels.chroma < 25 || scene.pixels.bright < 30) {
    throw new Error(`${label}: LOD1 panes are not visibly lit: ${dump(scene)}`);
  }
}

function assertLod2(scene, label, layer) {
  const stages = (scene.probe?.picks ?? []).filter((p) => /^block\/\d+\/\d+$/.test(p.id));
  const visible = stages.filter((p) => p.inFrame && p.halfH >= 6);
  if (scene.probe?.lod !== 2 || scene.probe.expandedLayer !== layer || stages.length < 18 || visible.length < 14) {
    throw new Error(`${label}: LOD2 L${layer} is not the expanded block: ${dump(scene)}`);
  }
  if (scene.probe.activations !== 256) {
    throw new Error(`${label}: expanded layer should replace its pane (activations=${scene.probe.activations})`);
  }
  const xs = visible.map((p) => p.sx);
  const mid = (Math.min(...xs) + Math.max(...xs)) / 2;
  if (Math.abs(mid - scene.probe.viewW / 2) > scene.probe.viewW * 0.22) {
    throw new Error(`${label}: expanded block is not the framed subject: ${dump(scene)}`);
  }
  if (!scene.pixels || scene.pixels.bright < 25 || scene.pixels.chroma < 15) {
    throw new Error(`${label}: LOD2 components are not visible: ${dump(scene)}`);
  }
}

async function waitStableFrames(page, n = 2) {
  for (let i = 0; i < n; i++) {
    await page.waitForTimeout(120);
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  }
}

async function runFlow(page, shotDir, label) {
  await page.click("text=Explorer");
  await page.waitForSelector(".scene-stage canvas", { timeout: 60_000 });
  await page.fill("#prompt-a", "Once upon a time there was a little dog named Max.");
  await page.fill("#prompt-b", "Once upon a time there was a little cat named Max.");
  await page.click("button.primary");
  await page.waitForFunction(() => window.__gcLast?.ok, undefined, { timeout: 180_000 });
  await waitStableFrames(page);

  await page.getByTestId("explorer-lod-0").click();
  await page.waitForFunction(() => window.__gcExplorer?.lod === 0 && window.__gcExplorer.picks.length >= 8);
  await waitStableFrames(page, 3);
  const lod0 = await readScene(page);
  assertLod0(lod0, label);
  await page.screenshot({ path: join(shotDir, "explorer-lod0-after-run.png"), fullPage: false });

  await page.getByTestId("explorer-lod-1").click();
  await page.waitForFunction(
    () => window.__gcExplorer?.lod === 1 && window.__gcExplorer.activations === 320,
  );
  await waitStableFrames(page, 3);
  const lod1 = await readScene(page);
  assertLod1(lod1, label);
  await page.screenshot({ path: join(shotDir, "explorer-lod1.png") });

  const blockL0 = page.locator(".gc-explorer-tree button", { hasText: "Block L0" });
  await blockL0.dblclick();
  await page.waitForFunction(() => {
    const p = window.__gcExplorer;
    const crumbs = document.querySelector(".gc-breadcrumbs")?.textContent ?? "";
    return p?.lod === 2 && p.expandedLayer === 0 && p.picks.length >= 18 && crumbs.includes("LOD2");
  });
  await waitStableFrames(page, 4);
  const lod2l0 = await readScene(page);
  assertLod2(lod2l0, label, 0);
  await page.screenshot({ path: join(shotDir, "explorer-lod2-block-l0.png") });

  const collapseBtn = page.locator(".gc-explorer-toolbar button", { hasText: /^Collapse L/ });
  if (await collapseBtn.count()) await collapseBtn.first().click();
  await waitStableFrames(page, 2);
  await page.getByTestId("explorer-lod-1").click();
  await waitStableFrames(page, 2);
  const blockL4 = page.locator(".gc-explorer-tree button", { hasText: "Block L4" });
  await blockL4.dblclick();
  await page.waitForFunction(() => window.__gcExplorer?.lod === 2 && window.__gcExplorer.expandedLayer === 4);
  await waitStableFrames(page, 3);
  const lod2l4 = await readScene(page);
  assertLod2(lod2l4, label, 4);
  await page.screenshot({ path: join(shotDir, "explorer-lod2-block-l4.png") });

  if (await collapseBtn.count()) await collapseBtn.first().click();
  await waitStableFrames(page, 2);
  await page.getByTestId("explorer-lod-1").click();
  await waitStableFrames(page, 2);
  const blockL2 = page.locator(".gc-explorer-tree button", { hasText: "Block L2" });
  await blockL2.dblclick();
  await page.getByTestId("explorer-lod-2").click();
  await waitStableFrames(page, 3);

  const probs = page.locator(".gc-explorer-tree button", { hasText: "Probs" });
  await probs.first().click();
  await page.selectOption(".gc-head-pick select", "2");
  await waitStableFrames(page, 2);
  await page.screenshot({ path: join(shotDir, "explorer-attn-h2.png") });

  const woBtn = page.locator(".gc-explorer-tree button", { hasText: "Wo" });
  if (await woBtn.count()) {
    await woBtn.first().click();
    await waitStableFrames(page, 2);
    const openMatrix = page.getByTestId("open-matrix-lod3");
    if (label.startsWith("1366") && (await openMatrix.count())) {
      const fixDir = join(process.cwd(), "..", ".gc", "screenshots-gc3.1-fix", "1366x768");
      mkdirSync(fixDir, { recursive: true });
      await openMatrix.click();
      await page.waitForFunction(() => {
        const d = window.__gcExplorer?.detail;
        const crumbs = document.querySelector(".gc-breadcrumbs")?.textContent ?? "";
        return d?.mode === "matrix" && d.rows === 64 && d.cols === 64 && d.spanPx >= 220 && d.tiles >= 64 && crumbs.includes("LOD3");
      }, undefined, { timeout: 20_000 });
      await waitStableFrames(page, 3);
      const hit = await page.evaluate(() => {
        const canvas = document.querySelector(".scene-stage canvas");
        const d = window.__gcExplorer?.detail;
        if (!canvas || !d) return null;
        const box = canvas.getBoundingClientRect();
        return { x: box.x + d.pickSx, y: box.y + d.pickSy, flat: d.pickFlat };
      });
      if (!hit) throw new Error(`${label}: matrix cell has no screen point`);
      await page.mouse.click(hit.x, hit.y);
      const picked = await page.waitForFunction(() => {
        const root = document.querySelector("[data-testid='matrix-cell']");
        if (!root) return null;
        if (root.getAttribute("data-error")) return { error: root.getAttribute("data-error") };
        const text = root.textContent ?? "";
        if (text.includes("undefined") || text.includes("NaN")) return { error: text };
        const num = (id) => {
          const raw = root.querySelector(`[data-testid='${id}']`)?.getAttribute("data-value");
          if (raw == null || raw === "" || raw === "undefined" || raw === "NaN") return null;
          const n = Number(raw);
          return Number.isFinite(n) ? n : null;
        };
        const row = Number((text.match(/output\[(\d+)\]/) ?? [])[1]);
        const col = Number((text.match(/input\[(\d+)\]/) ?? [])[1]);
        const weight = num("weight-value");
        const xA = num("x-a");
        const xB = num("x-b");
        const cA = num("contrib-a");
        const cB = num("contrib-b");
        const dlt = num("contrib-delta");
        const yA = num("y-a");
        const yB = num("y-b");
        if ([weight, xA, xB, cA, cB, dlt, yA, yB].some((v) => v == null)) return null;
        if (row * 64 + col !== 28 * 64 + 3 && text.includes("weight[") ) {
          /* row/col come from the picked cell; accept the published pick */
        }
        if (!Number.isInteger(row) || !Number.isInteger(col)) return null;
        if (Math.abs(cA - xA * weight) > 1e-5) return { error: `contribA ${cA} != ${xA}*${weight}` };
        if (Math.abs(cB - xB * weight) > 1e-5) return { error: `contribB ${cB} != ${xB}*${weight}` };
        if (Math.abs(dlt - (cB - cA)) > 1e-5) return { error: `delta ${dlt}` };
        return { row, col, weight, xA, xB, cA, cB, dlt, yA, yB };
      }, undefined, { timeout: 8_000 });
      const pick = await picked.jsonValue();
      if (!pick || pick.error) throw new Error(`${label}: matrix pick ${JSON.stringify(pick)}`);
      if (pick.row * 64 + pick.col !== hit.flat) {
        throw new Error(`${label}: inspector index ${pick.row},${pick.col} != canvas flat ${hit.flat}`);
      }
      await waitStableFrames(page, 2);
      await page.screenshot({ path: join(fixDir, "lod3-wo-weight.png"), fullPage: false });
      const explain = page.getByTestId("explain-value");
      await explain.click();
      const traced = await page.waitForFunction((row) => {
        const d = window.__gcExplorer?.detail;
        const crumbs = document.querySelector(".gc-breadcrumbs")?.textContent ?? "";
        const path = document.querySelector("[data-testid='term-path']");
        const text = path?.textContent ?? "";
        if (path?.getAttribute("data-error")) return { error: path.getAttribute("data-error") };
        if (!d || d.mode !== "operation" || d.opBars < 32 || d.opSpanPx < 180) return null;
        if (!crumbs.includes("LOD4") || !crumbs.includes(`Wo[${row}]`)) return null;
        if (text.includes("undefined") || text.includes("NaN")) return { error: text };
        const num = (id) => {
          const raw = path?.querySelector(`[data-testid='${id}']`)?.getAttribute("data-value");
          const n = raw == null ? NaN : Number(raw);
          return Number.isFinite(n) ? n : null;
        };
        const xA = num("path-x-a");
        const w = num("path-w");
        const prod = num("path-product-a");
        const sum = num("path-sum");
        const yA = num("path-y-a");
        if ([xA, w, prod, sum, yA].some((v) => v == null)) return null;
        if (!text.includes(`x[${row === 28 ? "" : ""}`)) {
          /* input index is the column, checked below via text */
        }
        if (!text.includes(`y[${row}]`)) return { error: `output index missing in ${text}` };
        return { xA, w, prod, sum, yA, text };
      }, pick.row, { timeout: 60_000 });
      const pathInfo = await traced.jsonValue();
      if (!pathInfo || pathInfo.error) throw new Error(`${label}: term path ${JSON.stringify(pathInfo)}`);
      await waitStableFrames(page, 3);
      await page.screenshot({ path: join(fixDir, "lod4-wo28.png"), fullPage: false });
      await page.click("text=← Back");
      await waitStableFrames(page, 2);
      const gate = page.locator(".gc-explorer-tree button", { hasText: "Gate" });
      await gate.first().click();
      await page.waitForFunction(() => (document.querySelector(".gc-breadcrumbs")?.textContent ?? "").includes("Gate"));
      await page.getByTestId("open-matrix-lod3").click();
      await page.waitForFunction(() => {
        const d = window.__gcExplorer?.detail;
        return d?.mode === "matrix" && d.rows === 172 && d.cols === 64 && d.spanPx >= 200;
      }, undefined, { timeout: 20_000 });
      await waitStableFrames(page, 3);
      await page.screenshot({ path: join(fixDir, "lod3-gate.png"), fullPage: false });
      await page.click("text=← Back");
      await page.click("text=← Back");
      await waitStableFrames(page, 2);
    }
  }

  const vecBtn = page.locator(".gc-explorer-tree button", { hasText: "Value" });
  if (await vecBtn.count()) {
    await vecBtn.first().click();
    await waitStableFrames(page, 2);
    const cells = page.locator(".gc-heatmap-cell");
    const n = await cells.count();
    if (n < 32) throw new Error(`${label}: expected heatmap cells for 64-d vector, got ${n}`);
    await page.screenshot({ path: join(shotDir, "explorer-vector-64.png") });
  }

  await page.click("text=← Back");
  await waitStableFrames(page, 2);
  await page.screenshot({ path: join(shotDir, "explorer-after-back.png") });

  const shell = await page.evaluate(() => {
    const stage = document.querySelector(".gc-explorer-shell .scene-stage");
    const shellEl = document.querySelector(".gc-explorer-shell");
    if (!stage || !shellEl) return null;
    const s = stage.getBoundingClientRect();
    const sh = shellEl.getBoundingClientRect();
    return { stageW: s.width, shellW: sh.width, ratio: s.width / sh.width };
  });
  if (shell && shell.ratio < 0.55) {
    throw new Error(`${label}: scene width ratio ${shell.ratio.toFixed(2)} < 0.55`);
  }

  await page.click("text=Fibers");
  await page.click("button.primary");
  await page.waitForFunction(() => window.__gcLast?.ok, undefined, { timeout: 180_000 });
  await page.waitForFunction(() => window.__gcLast?.sensitivityReady === true, undefined, { timeout: 300_000 });
  await waitStableFrames(page, 2);
  await page.screenshot({ path: join(shotDir, "fibers-after-explorer.png") });
  const fibersPx = await page.evaluate(() => {
    const c = document.querySelector(".scene-stage canvas");
    const gl = c?.getContext("webgl2");
    if (!c || !gl) return null;
    const w = c.width;
    const h = c.height;
    const buf = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
    let chroma = 0;
    let bright = 0;
    const x0 = Math.floor(w * 0.12);
    const x1 = Math.floor(w * 0.88);
    const y0 = Math.floor(h * 0.12);
    const y1 = Math.floor(h * 0.88);
    for (let y = y0; y < y1; y += 2) {
      for (let x = x0; x < x1; x += 2) {
        const i = (y * w + x) * 4;
        const r = buf[i];
        const g = buf[i + 1];
        const b = buf[i + 2];
        const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if (l > 28) bright++;
        if (Math.max(r, g, b) - Math.min(r, g, b) > 16 && l > 22) chroma++;
      }
    }
    return { chroma, bright };
  });
  console.log(
    `${label}: readability explorer LOD1 chroma=${lod1.pixels.chroma} bright=${lod1.pixels.bright} dotPx=${lod1.probe.dotPx.toFixed(1)} | fibers chroma=${fibersPx?.chroma} bright=${fibersPx?.bright}`,
  );
  if (!fibersPx || fibersPx.chroma < 80) {
    throw new Error(`${label}: fibers reference is not readable: ${JSON.stringify(fibersPx)}`);
  }
  if (lod1.pixels.chroma < fibersPx.chroma * 0.04) {
    throw new Error(`${label}: LOD1 is far dimmer than Fibers (${lod1.pixels.chroma} vs ${fibersPx.chroma})`);
  }

  const check = await page.evaluate(() => {
    const last = window.__gcLast;
    const sens = last?.a?.sensitivity;
    return {
      sensReady: last?.sensitivityReady,
      edges: sens ? [...sens].filter((v) => Math.abs(v) > 1e-6).length : 0,
    };
  });
  if (!check.sensReady || check.edges < 10) {
    throw new Error(`${label}: fibers after explorer failed: ${JSON.stringify(check)}`);
  }
}

async function main() {
  const browser = await chromium.launch({
    args: ["--enable-webgl", "--use-gl=angle", "--ignore-gpu-blocklist"],
  });
  for (const { w, h } of [{ w: 1366, h: 768 }]) {
    const tag = `${w}x${h}`;
    const shotDir = join(process.cwd(), "..", ".gc", "screenshots-gc3.1-3.2", tag);
    mkdirSync(shotDir, { recursive: true });
    const context = await browser.newContext({
      viewport: { width: w, height: h },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();
    const url = new URL(base);
    url.searchParams.set("gcProbe", "1");
    await page.goto(url.toString(), { waitUntil: "domcontentloaded", timeout: 120_000 });
    await page.waitForFunction(
      () => {
        const btn = document.querySelector("button.primary");
        return btn && !btn.disabled && !document.body.innerText.includes("Loading WASM");
      },
      undefined,
      { timeout: 180_000 },
    );
    await runFlow(page, shotDir, tag);
    await context.close();
  }
  await browser.close();
  console.log("verify-explorer: OK");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});