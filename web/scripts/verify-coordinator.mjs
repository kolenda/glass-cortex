/**
 * GC.4.3B — live worker coordinator acceptance.
 */
import { chromium } from "playwright";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const browser = await chromium.launch();
const page = await browser.newPage();
page.setDefaultTimeout(300_000);
const pageErrors = [];
page.on("pageerror", (err) => pageErrors.push(String(err)));
let report;
try {
  await page.goto(`${base}/coordinator-harness.html`, { waitUntil: "domcontentloaded", timeout: 120_000 });
  await page.waitForFunction(() => typeof window.__gcCoordinatorAudit === "object", undefined, { timeout: 30_000 });
  report = await page.evaluate(() => window.__gcCoordinatorAudit);
} catch (err) {
  for (const line of pageErrors) console.error(line);
  throw err;
} finally {
  await browser.close();
}

let failed = false;
console.log("GC.4.3B verify-coordinator");
for (const item of report.checks) {
  console.log(`${item.id} ${item.pass ? "PASS" : "FAIL"} ${item.name}: ${item.detail}`);
  if (!item.pass) failed = true;
}
console.log("stats", JSON.stringify(report.stats));
if (failed) process.exit(1);
