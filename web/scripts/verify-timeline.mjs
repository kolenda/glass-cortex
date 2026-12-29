/**
 * GC.4.2A — timeline controller against a real worker and WASM.
 * Requires the Vite dev server. GC_URL defaults to http://127.0.0.1:5173.
 */
import { chromium } from "playwright";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const browser = await chromium.launch();
const page = await browser.newPage({viewport:{width:1366,height:768},deviceScaleFactor:1});
page.setDefaultTimeout(120_000);
const logs = [];
page.on("pageerror", (err) => logs.push(String(err)));
try {
  await page.goto(`${base}/timeline-harness.html`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => typeof window.__gcTimelineAudit === "object");
  const checks = await page.evaluate(() => window.__gcTimelineAudit);
  let failed = false;
  for (const check of checks) {
    console.log(`${check.pass ? "PASS" : "FAIL"} ${check.detail}`);
    if (!check.pass) failed = true;
  }
  if (failed) process.exit(1);
} catch (err) {
  for (const line of logs) console.error(line);
  throw err;
} finally {
  await browser.close();
}
