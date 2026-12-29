/**
 * GC.4.3R3 · production inference.worker via Vite (real worker module graph).
 */
import { chromium } from "playwright";
import { writeFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { patchInferenceWorkerSource } from "./embind-ledger-patch.mjs";

const base = process.env.GC_URL ?? "http://127.0.0.1:5183";
const browser = await chromium.launch({
  headless: true,
  args: [
    "--ignore-gpu-blocklist",
    "--use-angle=d3d11",
    "--disable-software-rasterizer",
    "--force-high-performance-gpu",
  ],
});
const context = await browser.newContext({viewport:{width:1366,height:768},deviceScaleFactor:1});
await context.route(/inference\.worker\.ts/, async (route) => {
  const response = await route.fetch();
  let body = await response.text();
  const patched = patchInferenceWorkerSource(body);
  if (!patched) {
    console.error("worker-embind: ledger patch miss", route.request().url());
  }
  if (patched) body = patched;
  await route.fulfill({
    status: response.status(),
    headers: { ...response.headers(), "content-type": "text/javascript" },
    body,
  });
});
const page = await context.newPage();
page.setDefaultTimeout(300_000);
const pageErrors = [];
page.on("pageerror", (err) => pageErrors.push(String(err)));

let report;
try {
  await page.goto(`${base}/worker-embind-harness.html`, { waitUntil: "domcontentloaded", timeout: 120_000 });
  await page.waitForFunction(() => typeof window.__gcWorkerEmbindAudit === "object", undefined, { timeout: 30_000 });
  report = await page.evaluate(() => window.__gcWorkerEmbindAudit);
} catch (err) {
  for (const line of pageErrors) console.error(line);
  throw err;
} finally {
  await browser.close();
}

let failed = false;
for (const item of report.checks) {
  console.log(`${item.pass ? "PASS" : "FAIL"} ${item.name}: ${item.detail}`);
  if (!item.pass) failed = true;
}
if (!report.ledgerEnabled) {
  console.log("FAIL ledger instrumentation missing");
  failed = true;
}
if (pageErrors.length) {
  console.log("page errors:", pageErrors.join("; "));
  failed = true;
}

if (process.env.GC_NO_REPORT !== "1") {
  const outDir = fileURLToPath(new URL("../../../.gc/R/R3.2", import.meta.url));
  mkdirSync(outDir, { recursive: true });
  writeFileSync(fileURLToPath(new URL("../../../.gc/R/R3.2/green-worker-embind.json", import.meta.url)), `${JSON.stringify(report, null, 2)}\n`);
}

if (failed) process.exit(1);
console.log("worker-embind PASS");