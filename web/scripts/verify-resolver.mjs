/**
 * GC.4.3A — live worker resolver acceptance.
 * Requires the Vite dev server (default http://127.0.0.1:5173).
 */
import { chromium } from "playwright";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const browser = await chromium.launch();
const page = await browser.newPage({viewport:{width:1366,height:768},deviceScaleFactor:1});
page.setDefaultTimeout(300_000);
const pageErrors = [];
const consoleLines = [];
page.on("pageerror", (err) => pageErrors.push(String(err)));
page.on("console", (msg) => consoleLines.push(`${msg.type()}: ${msg.text()}`));
let report;
try {
  await page.goto(`${base}/resolver-harness.html`, { waitUntil: "domcontentloaded", timeout: 120_000 });
  await page.waitForFunction(() => typeof window.__gcResolverAudit === "object", undefined, { timeout: 30_000 });
  report = await page.evaluate(() => window.__gcResolverAudit);
} catch (err) {
  console.error("harness failed");
  for (const line of consoleLines) console.error(line);
  for (const line of pageErrors) console.error(line);
  throw err;
} finally {
  await browser.close();
}

let failed = false;
console.log("GC.4.3A verify-resolver");
for (const item of report.checks) {
  console.log(`${item.id} ${item.pass ? "PASS" : "FAIL"} ${item.name}: ${item.detail}`);
  if (!item.pass) failed = true;
}
console.log("measurements", JSON.stringify(report.measurements));
if (pageErrors.length) {
  console.log("page errors:");
  for (const err of pageErrors) console.log(err);
}
if (failed) process.exit(1);
