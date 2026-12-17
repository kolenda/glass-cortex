/**
 * Browser golden test: compares default A/B prompts against tests/golden.json.
 * Run with dev server up: npm run dev (root web/) then npm run test:golden
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const golden = JSON.parse(readFileSync(join(root, "tests", "golden.json"), "utf8"));

function tol(actual, expected) {
  return Math.abs(actual - expected) <= 1e-4 + 1e-4 * Math.abs(expected);
}

async function waitForResult(page) {
  await page.waitForFunction(() => window.__gcLast?.ok, undefined, { timeout: 300_000 });
  return page.evaluate(() => window.__gcLast);
}

function flattenLogits(side) {
  return [...side.logits];
}

function flattenAttention(side) {
  return side.attention.map((row) => [...row]);
}

async function runOnce(page, promptA, promptB) {
  await page.fill("#prompt-a", promptA);
  await page.fill("#prompt-b", promptB);
  const run = page.locator("button.primary");
  await run.waitFor({ state: "visible" });
  await expectEnabled(run, 120_000);
  await run.click();
  return waitForResult(page);
}

async function expectEnabled(locator, timeout) {
  await locator.waitFor({ state: "visible", timeout });
  await locator.page().waitForFunction(
    (el) => el && !el.disabled,
    await locator.elementHandle(),
    { timeout },
  );
}

async function main() {
  const base = process.env.GC_URL ?? "http://localhost:5173";
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto(base, { waitUntil: "domcontentloaded", timeout: 120_000 });
  const runBtn = page.locator("button.primary");
  await runBtn.waitFor({ timeout: 120_000 });
  await runBtn.waitFor({ state: "visible" });
  await page.waitForFunction(
    () => {
      const t = document.body.innerText;
      if (t.includes("Loading WASM")) return false;
      const btn = document.querySelector("button.primary");
      return btn && !btn.disabled;
    },
    undefined,
    { timeout: 120_000 },
  );

  let maxErr = 0;
  let maxAt = "";

  const baseResult = await runOnce(page, golden[0].prompt, golden[1].prompt);
  for (let i = 0; i < 2; i++) {
    const side = i === 0 ? baseResult.a : baseResult.b;
    const ref = golden[i];
    if (JSON.stringify(side.ids) !== JSON.stringify(ref.ids)) {
      throw new Error(`ids mismatch prompt ${i}`);
    }
    const logits = flattenLogits(side);
    for (let j = 0; j < logits.length; j++) {
      const d = Math.abs(logits[j] - ref.logits[j]);
      if (d > maxErr) {
        maxErr = d;
        maxAt = `logits[${i},${j}]`;
      }
      if (!tol(logits[j], ref.logits[j])) {
        throw new Error(`logits[${i},${j}] ${logits[j]} vs ${ref.logits[j]}`);
      }
    }
    const att = flattenAttention(side);
    for (let h = 0; h < 8; h++) {
      for (let p = 0; p < ref.ids.length; p++) {
        const d = Math.abs(att[h][p] - ref.last_layer_attention[h][p]);
        if (d > maxErr) {
          maxErr = d;
          maxAt = `att[${i},${h},${p}]`;
        }
        if (!tol(att[h][p], ref.last_layer_attention[h][p])) {
          throw new Error(`att[${i},${h},${p}]`);
        }
      }
    }
  }
  console.log(`PASS golden default prompts, max error ${maxErr} at ${maxAt}`);

  await runOnce(page, golden[0].prompt, golden[0].prompt);
  await page.click("text=Swap");
  await runOnce(page, golden[1].prompt, golden[0].prompt);
  await page.click("text=Reset");
  await runOnce(page, golden[0].prompt, golden[1].prompt);
  console.log("PASS swap / A=A / reset flows");

  await browser.close();
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});