/**
 * GC.4.3G — live Attention, Differences, FD, cancellation.
 * Screenshots only at 1366×768 DPR 1 from the main app.
 */
import { generate, launchOptions, observeWorker, checkAttention, checkLogit, check } from "./gc43-contract.mjs";
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const DOG = "Once upon a time there was a little dog.";
const CAT = "Once upon a time there was a little cat.";
const LONG_A = "Once upon a time there was a little dog named Max.";
const shotDir = join(dirname(fileURLToPath(import.meta.url)), "..", "..", ".gc", "screenshots-gc4.3g");
if (process.env.GC_SHOTS === "1") mkdirSync(shotDir, { recursive: true });

const results = [];
function pass(detail) {
  results.push({ ok: true, detail });
  console.log(`PASS ${detail}`);
}
function fail(detail) {
  results.push({ ok: false, detail });
  console.error(`FAIL ${detail}`);
}

const browser = await chromium.launch(launchOptions);
const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
await observeWorker(page);
page.setDefaultTimeout(90_000);
page.on("dialog", (d) => d.accept());

function close(a, b, eps = 2e-4) {
  return a != null && b != null && Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= eps;
}

async function waitReady() {
  await page.waitForFunction(() => {
    const loading = document.body.innerText.includes("Loading WASM");
    return !loading && window.__gcTimeline?.getSnapshot?.()?.vocabSize === 512;
  });
}

async function pause() {
  const playing = await page.evaluate(() => window.__gcTimeline.getSnapshot().playback === "playing");
  if (playing) await page.click('[aria-label="Pause"]');
  await page.waitForFunction(() => window.__gcTimeline.getSnapshot().playback !== "playing");
}

async function waitFrame() {
  await page.waitForFunction(() => {
    const frame = window.__gcInspection?.getSnapshot?.()?.displayed;
    return !!frame?.A?.snapshot && (frame.target.sides === "A" || !!frame.B?.snapshot);
  });
}

async function waitIdleInspect() {
  await page.waitForFunction(() => {
    const state = window.__gcInspection?.getSnapshot?.();
    return !!state?.displayed && !state.pending && !state.computeBlocked;
  });
}

async function shot(name) {
  if (process.env.GC_SHOTS === "1") await page.screenshot({ path: join(shotDir, name), fullPage: false });
}

async function startGenerate({ promptA = DOG, promptB = CAT, sides = "A+B" } = {}) {
  await page.goto(`${base}/`, { waitUntil: "domcontentloaded" });
  await waitReady();
  await page.click('[data-testid="mode-generate"]');
  await page.waitForSelector(".gc-gen-timeline");
  await generate(page, { promptA, promptB, sides: sides === "A" ? "A" : "AB" });
  await waitFrame();
  await pause();
  await waitIdleInspect();
  await page.locator(".gt-scrub-input").fill("1");
  await page.locator(".gt-scrub-input").dispatchEvent("pointerup");
  await page.waitForFunction(() => window.__gcInspection.getSnapshot().displayed?.target.k === 1);
  await waitIdleInspect();
}

async function readAttention() {
  return page.evaluate(() => {
    const frame = window.__gcInspection.getSnapshot().displayed;
    const rows = [...document.querySelectorAll("[data-testid='attention-table'] tbody tr")].map((tr) => {
      const cells = [...tr.querySelectorAll(".gc-num-cell")].map((el) => el.textContent ?? "");
      return {
        t: Number(tr.getAttribute("data-row-t")),
        a: cells[0],
        b: cells[1],
        d: cells[2],
        dpp: tr.querySelector("[data-delta-pp]")?.getAttribute("data-delta-pp") ?? "",
      };
    });
    return {
      k: window.__gcTimeline.getSnapshot().k,
      pA: frame?.A?.snapshot?.position ?? null,
      pB: frame?.B?.snapshot?.position ?? null,
      statusA: frame?.A?.status ?? null,
      statusB: frame?.B?.status ?? null,
      idsA: frame?.A?.prefixIds ?? null,
      idsB: frame?.B?.prefixIds ?? null,
      rows,
      cam: window.__gcCamera?.() ?? null,
      canvas: document.querySelectorAll("canvas").length,
    };
  });
}

async function oracleAttention(ids, p, layer, head) {
  return page.evaluate(
    async ({ ids, p, layer, head }) => {
      const scriptUrl = new URL("/wasm/glass-cortex.js?v=gc4.1-gen-v1", location.origin).href;
      const imported = await import(scriptUrl);
      const create = imported.default ?? imported.createGlassCortexModule;
      const mod = await create({
        locateFile: (path) =>
          path.endsWith(".wasm") ? new URL("/wasm/glass-cortex.wasm?v=gc4.1-gen-v1", location.origin).href : path,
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
      for (const id of ids) vec.push_back(id);
      const opened = mod.openSessionIds(vec);
      vec.delete();
      if (opened.error) throw new Error(opened.error);
      const cap = mod.capturePosition(opened.sessionId, p);
      if (cap.error) throw new Error(cap.error);
      const desc = [];
      const raw = cap.descriptors;
      const n = raw.size ? raw.size() : raw.length;
      for (let i = 0; i < n; i++) desc.push(raw.size ? raw.get(i) : raw[i]);
      const values = cap.values.size ? Array.from({ length: cap.values.size() }, (_, i) => cap.values.get(i)) : Array.from(cap.values);
      const d = desc.find((x) => x.stage === 8 && x.layer === layer);
      const w = p + 1;
      const row = [];
      for (let t = 0; t < w; t++) row.push(values[d.offsetFloats + head * w + t]);
      const rng = null;
      mod.closeSession(opened.sessionId);
      return { row, w, rng };
    },
    { ids, p, layer, head },
  );
}

function parseProb(text) {
  if (!text || text.includes("—") || text.includes("N/A")) return null;
  const n = Number(String(text).replace("%", ""));
  return Number.isFinite(n) ? n / 100 : null;
}

try {
  await startGenerate();
  const live = await page.getByTestId("scene-data-source").innerText();
  if (live.includes("live generation") && !live.includes("last comparison")) pass("Generate without prior Compare");
  else fail(`source ${live}`);

  const beforePlay = await page.evaluate(() => {
    const t = window.__gcTimeline.getSnapshot();
    return {
      idsA: t.sides?.A?.chips?.map((c) => c.tokenId) ?? [],
      idsB: t.sides?.B?.chips?.map((c) => c.tokenId) ?? [],
      rngA: t.sides?.A?.rngAfterHex ?? null,
      rngB: t.sides?.B?.rngAfterHex ?? null,
      cam: window.__gcCamera?.() ?? null,
    };
  });

  await page.locator("button", { hasText: /^Attention$/ }).click();
  await page.waitForSelector("[data-testid='attention-table']");
  await page.selectOption('select[aria-label="Attention layer"]', "2");
  await page.getByTestId("attention-head").selectOption("0");
  await waitIdleInspect();
  const h0 = await readAttention();
  const oracleH0A = await oracleAttention(h0.idsA, h0.pA, 2, 0);
  const oracleH0B = h0.idsB ? await oracleAttention(h0.idsB, h0.pB, 2, 0) : null;
  const row0 = h0.rows[0];
  if (row0 && close(parseProb(row0.a), oracleH0A.row[0], 5e-4)) pass(`H0 t0 A matches oracle ${oracleH0A.row[0]}`);
  else fail(`H0 A ${row0?.a} vs ${oracleH0A.row[0]}`);
  if (oracleH0B && row0 && close(parseProb(row0.b), oracleH0B.row[0], 5e-4)) pass("H0 t0 B matches oracle");
  else fail(`H0 B ${row0?.b} vs ${oracleH0B?.row?.[0]}`);

  await page.getByTestId("attention-head").selectOption("7");
  const h7 = await readAttention();
  const oracleH7A = await oracleAttention(h7.idsA, h7.pA, 2, 7);
  if (h7.rows[0] && close(parseProb(h7.rows[0].a), oracleH7A.row[0], 5e-4)) pass("H7 t0 A matches oracle");
  else fail(`H7 A ${h7.rows[0]?.a} vs ${oracleH7A.row[0]}`);
  await shot("live-attention.png");

  const histK = Math.max(0, h7.k - 1);
  await page.click('[aria-label="Previous"]');
  await waitFrame();
  await waitIdleInspect();
  const hist = await readAttention();
  if (hist.k === histK && hist.pA != null && hist.pA < (h7.pA ?? 99)) pass(`attention follows historical k=${hist.k}`);
  else fail(`historical attention ${JSON.stringify({ histK, now: hist.k, pA: hist.pA, prev: h7.pA })}`);
  if (hist.rows.length === Math.max((hist.pA ?? 0) + 1, (hist.pB ?? 0) + 1)) {
    pass("historical attention row count matches prefix");
  } else fail(`historical rows ${hist.rows.length} pA=${hist.pA} pB=${hist.pB}`);

  await page.locator("button", { hasText: /^Explorer$/ }).click();
  await page.getByTestId("open-differences").click();
  await page.waitForSelector("[data-testid='difference-panel']");
  await page.getByRole("button", { name: /^Update$/ }).click();
  await page.waitForFunction(() => {
    const status = document.querySelector("[data-testid='difference-panel'] .gc-inspector-meta")?.textContent ?? "";
    return /hits/.test(status);
  });
  const ranked = await page.evaluate(() => ({
    status: document.querySelector("[data-testid='difference-panel'] .gc-inspector-meta")?.textContent ?? "",
    hits: document.querySelectorAll("[data-testid='difference-panel'] .gc-diff-list li").length,
    k: window.__gcTimeline.getSnapshot().k,
    pA: window.__gcInspection.getSnapshot().displayed?.A?.snapshot?.position ?? null,
  }));
  if (/hits/.test(ranked.status) && ranked.hits > 0) pass(`historical ranking ${ranked.status}`);
  else fail(`ranking ${JSON.stringify(ranked)}`);
  await shot("live-differences.png");

  const labels = await page.evaluate(() =>
    [...document.querySelectorAll("[data-testid='diff-hit']")].map((el) => el.textContent ?? ""),
  );
  if (labels.some((t) => /W\[378,\s*378\]/.test(t) || /Output projection · W\[378,378\]/.test(t))) {
    fail(`logit labeled as weight ${labels.find((t) => /378/.test(t))}`);
  } else pass("ranking does not label logit 378 as W[378,378]");
  if (labels.some((t) => /Scores\[7\]/.test(t) && !/H\d/.test(t))) fail(`score label missing head ${labels.join(" | ")}`);
  else pass("score labels include head when scores are ranked");

  const fieldStyle = await page.evaluate(() => {
    const row = document.querySelector("[data-testid='diff-row']");
    const col = document.querySelector("[data-testid='diff-col']");
    const bg = (el) => (el ? getComputedStyle(el).backgroundColor : "");
    const color = (el) => (el ? getComputedStyle(el).color : "");
    return { rowBg: bg(row), colBg: bg(col), rowColor: color(row), colColor: color(col) };
  });
  const whitish = (c) => /rgba?\(\s*255,\s*255,\s*255/.test(c);
  if (fieldStyle.rowBg && fieldStyle.colBg && !whitish(fieldStyle.rowBg) && !whitish(fieldStyle.colBg)) pass("Differences i/j fields are not white");
  else fail(`i/j fields ${JSON.stringify(fieldStyle)}`);

  await page.selectOption('[aria-label="Difference metric"]', "score");
  await page.getByRole("button", { name: /^Update$/ }).click();
  await page.waitForFunction(() => /hits/.test(document.querySelector("[data-testid='difference-panel'] .gc-inspector-meta")?.textContent ?? ""));
  const scoreLabels = await page.evaluate(() =>
    [...document.querySelectorAll("[data-testid='diff-hit']")].map((el) => el.textContent ?? ""),
  );
  if (scoreLabels.length && scoreLabels.every((t) => /H\d/.test(t) && /t\d/.test(t))) pass("Scores ranking labels include H and t");
  else fail(`score labels ${scoreLabels.slice(0, 3).join(" | ")}`);

  await page.selectOption('[aria-label="Difference metric"]', "logit");
  await page.getByRole("button", { name: /^Update$/ }).click();
  await page.waitForFunction(() => /hits/.test(document.querySelector("[data-testid='difference-panel'] .gc-inspector-meta")?.textContent ?? ""));
  const logitLabels = await page.getByTestId("diff-hit").allInnerTexts();
  const logitHit = page.getByTestId("diff-hit").nth(checkLogit(logitLabels, 378));
  {
    const title = await logitHit.innerText();
    if (/W\[/.test(title)) fail(`logit title still weight ${title}`);
    else pass(`logit ranking title ${title}`);
    await shot("diff-ranking-fixed.png");
    await logitHit.click();
    await page.waitForFunction(() => document.querySelector("[data-testid='address']")?.getAttribute("data-owner") === "output/logits");
    const opened = await page.evaluate(() => ({
      owner: document.querySelector("[data-testid='address']")?.getAttribute("data-owner"),
      mode: document.querySelector("[data-testid='address']")?.getAttribute("data-mode"),
      detail: window.__gcExplorerDetail ?? null,
      result: document.querySelector("[data-testid='nav-result']")?.textContent ?? null,
    }));
    if (opened.owner === "output/logits" && opened.detail?.outputIndex === 378) pass("click opens logit 378");
    else fail(`logit click ${JSON.stringify(opened)}`);
    await shot("diff-logit-378.png");
    await page.locator('button[title="Previous view"]').click();
    await page.waitForSelector("[data-testid='difference-panel']");
    const backHits = await page.locator("[data-testid='diff-hit']").count();
    checkLogit(await page.getByTestId("diff-hit").allInnerTexts(), 378);
    if (backHits === logitLabels.length) pass("Back restores Differences ranking");
    else fail("Back lost Differences ranking");
  }

  await page.click('[aria-label="Next"]');
  await waitFrame();
  await page.waitForFunction(k => window.__gcInspection.getSnapshot().displayed?.target.k === k, histK + 1);
  const afterSeek = await page.evaluate(() => ({
    status: document.querySelector("[data-testid='difference-panel'] .gc-inspector-meta")?.textContent ?? "",
    hits: document.querySelectorAll("[data-testid='difference-panel'] .gc-diff-list li").length,
  }));
  if (afterSeek.hits === 0) pass("stale ranking hidden after time change");
  else fail(`stale hits remained ${JSON.stringify(afterSeek)}`);

  await page.locator("button", { hasText: /^Fibers$/ }).click();
  const sensBefore = await page.getByTestId("sensitivity-inspector").getAttribute("data-sensitivity-ready");
  if (sensBefore === "0") pass("FD not computed automatically");
  else fail(`sensitivity already ready ${sensBefore}`);
  await page.getByTestId("compute-sensitivity").click();
  await page.waitForFunction(() => document.querySelector("[data-testid='sensitivity-inspector']")?.getAttribute("data-sensitivity-ready") === "1", null, {
    timeout: 180_000,
  });
  pass("FD finished on explicit request");
  await shot("live-sensitivity.png");

  await page.getByTestId("compute-sensitivity").click();
  await page.waitForTimeout(80);
  const prevBtn = page.locator('[aria-label="Previous"]');
  if (await prevBtn.isEnabled()) await prevBtn.click();
  else await page.click('[aria-label="Next"]');
  await waitFrame();
  await page.waitForTimeout(200);
  const sensAfterSeek = await page.getByTestId("sensitivity-inspector").getAttribute("data-sensitivity-ready");
  if (sensAfterSeek === "0") pass("stale FD hidden after time change");
  else fail(`FD still ready after seek ${sensAfterSeek}`);

  await page.waitForFunction(() => window.gcTraffic.filter(e => e.type === "sensitivityDone").length === 2);
  const fdMark = await page.evaluate(() => window.gcTraffic.length);
  await page.getByTestId("compute-sensitivity").click();
  await page.click('[aria-label="Play"]');
  await page.waitForFunction(mark => window.gcTraffic.slice(mark).some(e => e.type === "sensitivityDone"), fdMark);
  const fd = await page.evaluate(mark => window.gcTraffic.slice(mark), fdMark);
  const sent = fd.findIndex(e => e.type === "computeFibers");
  const cancelled = fd.findIndex(e => e.type === "cancelAnalysis");
  const done = fd.findIndex(e => e.type === "sensitivityDone");
  check("FD in flight", sent >= 0 && sent < cancelled && cancelled < done, true);
  check("FD reply", [fd[done].runId, fd[done].ok, fd[done].error], [fd[sent].runId, false, "cancelled"]);
  await page.waitForTimeout(400);
  await pause();
  await waitIdleInspect();
  const afterPlay = await page.getByTestId("sensitivity-inspector").getAttribute("data-sensitivity-ready");
  if (afterPlay === "0") pass("Play cancelled in-flight FD");
  else fail(`FD survived Play ${afterPlay}`);

  const after = await page.evaluate(() => {
    const t = window.__gcTimeline.getSnapshot();
    return {
      idsA: t.sides?.A?.chips?.map((c) => c.tokenId) ?? [],
      rngA: t.sides?.A?.rngAfterHex ?? null,
      canvas: document.querySelectorAll("canvas").length,
      cam: window.__gcCamera?.() ?? null,
    };
  });
  if (after.canvas === 1) pass("single canvas kept");
  else fail(`canvas count ${after.canvas}`);
  if (beforePlay.idsA.length > 0 && beforePlay.idsA.every((id, i) => after.idsA[i] === id)) pass("history kept through analyses");
  else fail("history missing or changed");

  await startGenerate({ sides: "A" });
  await page.locator("button", { hasText: /^Attention$/ }).click();
  await page.waitForSelector("[data-testid='attention-table']");
  const aOnly = await readAttention();
  if (aOnly.statusB === "absent" && aOnly.rows[0]?.b.includes("—")) pass("A without B shows N/A on B");
  else fail(`A-only ${JSON.stringify({ statusB: aOnly.statusB, row: aOnly.rows[0] })}`);

  await startGenerate({ promptA: LONG_A, promptB: CAT });
  await page.locator("button", { hasText: /^Attention$/ }).click();
  await page.waitForSelector("[data-testid='attention-table']");
  await page.getByTestId("attention-head").selectOption("7");
  await page.selectOption('select[aria-label="Attention layer"]', "4");
  const unequal = await readAttention();
  if (unequal.pA != null && unequal.pB != null && unequal.pA !== unequal.pB) pass(`unequal prefixes pA=${unequal.pA} pB=${unequal.pB}`);
  else fail(`prefixes not unequal ${unequal.pA}/${unequal.pB}`);
  const common = Math.min(unequal.pA ?? 0, unequal.pB ?? 0);
  const extra = unequal.rows.find((r) => r.t === common + 1);
  if (extra && ((unequal.pA ?? 0) > (unequal.pB ?? 0) ? extra.b.includes("—") : extra.a.includes("—"))) {
    pass("Δ only on common t, longer side keeps its own row");
  } else fail(`unequal row ${JSON.stringify(extra)}`);
  const oracleUnequal = await oracleAttention(unequal.idsA, unequal.pA, 4, 7);
  const oracleB = await oracleAttention(unequal.idsB, unequal.pB, 4, 7);
  checkAttention(unequal.rows, oracleUnequal.row, oracleB.row);
  pass("unequal H7 all A and B probabilities and masks");
  await shot("live-unequal-prefix.png");

  await page.locator("button", { hasText: /^Explorer$/ }).click();
  await page.getByTestId("open-differences").click();
  await page.waitForSelector("[data-testid='difference-panel']");
  await page.getByRole("button", { name: /^Update$/ }).click();
  await page.waitForFunction(() => /hits/.test(document.querySelector("[data-testid='difference-panel'] .gc-inspector-meta")?.textContent ?? ""));
  const unequalLabels = await page.evaluate(() =>
    [...document.querySelectorAll("[data-testid='diff-hit']")].map((el) => el.textContent ?? ""),
  );
  check("unequal ranking populated", unequalLabels.length > 0, true);
  if (unequalLabels.some((t) => /W\[\d+,\s*\d+\]/.test(t))) fail(`unequal sign-flip labeled as W ${unequalLabels.find((t) => /W\[/.test(t))}`);
  else pass("unequal prefix ranking keeps activation/logit addresses");
  // Start a new, expensive ranking and cancel it in the same browser task.
  const mark = await page.evaluate(() => window.gcTraffic.length);
  await page.evaluate(() => {
    const select = document.querySelector('[aria-label="Difference metric"]');
    select.value = "contribution";
    select.dispatchEvent(new Event("change", { bubbles: true }));
    document.querySelector('[data-testid="diff-cancel"]').click();
  });
  await page.waitForFunction(mark => window.gcTraffic.slice(mark).some(e =>
    e.type === "analyzeDifferences" && e.direction === "in"), mark);
  const traffic = await page.evaluate(mark => window.gcTraffic.slice(mark), mark);
  const req = traffic.find(e => e.direction === "out" && e.type === "analyzeDifferences");
  const pair = traffic.filter(e => e.requestId === req.requestId);
  check("cancel.order", pair.map(e => e.type), ["analyzeDifferences", "cancelAnalysis", "analyzeDifferences"]);
  check("cancel.reply", [pair[2].ok, pair[2].error], [false, "cancelled"]);
  check("cancel.status", await page.locator("[data-testid='difference-panel'] .gc-inspector-meta").first().innerText(), "Ranking cancelled.");
  check("cancel.hits", await page.getByTestId("diff-hit").count(), 0);
  pass("Cancel matched in-flight ranking and cleared results");

  await page.click('[data-testid="mode-compare"]');
  await page.waitForSelector("button.primary");
  await page.fill("#prompt-a", DOG);
  await page.fill("#prompt-b", CAT);
  await page.click("button.primary");
  await page.waitForFunction(() => window.__gcLast?.ok, null, { timeout: 180_000 });
  await page.locator("button", { hasText: /^Explorer$/ }).click();
  await page.getByTestId("open-differences").click();
  await page.waitForSelector("[data-testid='difference-panel']");
  await page.selectOption('[aria-label="Difference metric"]', "logit");
  await page.getByRole("button", { name: /^Update$/ }).click();
  await page.waitForFunction(() => /hits/.test(document.querySelector("[data-testid='difference-panel'] .gc-inspector-meta")?.textContent ?? ""));
  checkLogit(await page.getByTestId("diff-hit").allInnerTexts(), 378);
  const compareLogit = await page.locator("[data-testid='diff-hit']").first().innerText();
  if (/Logit/.test(compareLogit) && !/W\[/.test(compareLogit)) pass(`Compare logit label ${compareLogit}`);
  else fail(`Compare logit label ${compareLogit}`);

  const ready = await page.evaluate(() => window.__gcInspection.getSnapshot().displayed);
  check("Compare slots", [ready.A.status, ready.B.status], ["ready", "ready"]);
  pass("completed Compare pair is ready");
} catch (err) {
  fail(err instanceof Error ? err.message : String(err));
} finally {
  await browser.close();
}

console.log(`${results.filter((r) => r.ok).length}/${results.length} PASS`);
if (results.some((r) => !r.ok)) process.exit(1);
