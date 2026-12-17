/**
 * Inspection contract: native capture_native + WASM schema and logits via UI.
 * Prerequisites: WASM built (tools/build_wasm.ps1), native capture_native built, dev server.
 */
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const golden = JSON.parse(readFileSync(join(root, "tests", "golden.json"), "utf8"));

function tol(a, b) {
  return Math.abs(a - b) <= 1e-4 + 1e-4 * Math.abs(b);
}

async function runNativeCapture() {
  const capExe = join(root, "build-native", "Release", "capture_native.exe");
  const refExe = join(root, "build-native", "Release", "gc_tensor_reference.exe");
  return new Promise((resolve, reject) => {
    const p = spawn(capExe, [root, refExe], { stdio: ["ignore", "pipe", "pipe"] });
    let out = "";
    let err = "";
    p.stdout.on("data", (d) => (out += d));
    p.stderr.on("data", (d) => (err += d));
    p.on("close", (code) => {
      if (code !== 0) reject(new Error(err || out || `capture_native exit ${code}`));
      else resolve(out);
    });
  });
}

async function main() {
  console.log("Native 92-tensor reference…");
  const nativeLog = await runNativeCapture();
  if (!nativeLog.includes("PASS capture_native all")) throw new Error("native capture failed");
  console.log("PASS capture_native (92 descriptors vs llama2 reference)");

  const base = process.env.GC_URL ?? "http://localhost:5173";
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto(base, { waitUntil: "domcontentloaded", timeout: 120_000 });
  const runBtn = page.locator("button.primary");
  await runBtn.waitFor({ timeout: 120_000 });
  await page.waitForFunction(
    () => {
      const btn = document.querySelector("button.primary");
      if (!btn || btn.disabled) return false;
      return !document.body.innerText.includes("Loading WASM");
    },
    undefined,
    { timeout: 120_000 },
  );

  await page.fill("#prompt-a", golden[0].prompt);
  await page.fill("#prompt-b", golden[1].prompt);
  await runBtn.click();
  await page.waitForFunction(() => window.__gcLast?.ok, undefined, { timeout: 300_000 });
  const result = await page.evaluate(() => window.__gcLast);

  const meta = result.inspectionMeta;
  if (!meta) throw new Error("missing inspectionMeta from worker");
  if (meta.schemaVersion !== 2) throw new Error(`WASM schema ${meta.schemaVersion} expected 2`);
  if (meta.descCount !== 92) throw new Error(`WASM descCount ${meta.descCount} expected 92`);
  console.log(`PASS WASM inspection meta schema=2 desc=${meta.descCount} floats=${meta.floatCount}`);

  for (const side of [result.a, result.b]) {
    for (let j = 0; j < side.logits.length; j++) {
      const ref = side === result.a ? golden[0].logits[j] : golden[1].logits[j];
      if (!tol(side.logits[j], ref)) throw new Error(`WASM logits mismatch`);
    }
  }
  console.log("PASS WASM logits vs golden.json");

  await browser.close();
  console.log("PASS verify-inspection");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});