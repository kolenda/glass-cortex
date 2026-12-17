import { chromium } from "playwright";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const browser = await chromium.launch();
const page = await browser.newPage();
page.on("console", (m) => console.log("console:", m.text()));
page.on("pageerror", (e) => console.error("pageerror:", e.message));
await page.goto(base, { waitUntil: "domcontentloaded", timeout: 120_000 });
await page.waitForFunction(
  () => {
    const btn = document.querySelector("button.primary");
    return btn && !btn.disabled;
  },
  undefined,
  { timeout: 120_000 },
);
await page.fill("#prompt-a", "Once upon a time there was a little dog.");
await page.fill("#prompt-b", "Once upon a time there was a little cat.");
await page.click("button.primary");
try {
  await page.waitForFunction(() => window.__gcLast?.ok || window.__gcLast?.ok === false, undefined, {
    timeout: 120_000,
  });
  const last = await page.evaluate(() => window.__gcLast);
  console.log("result", last?.ok, last?.error);
  if (!last?.ok) process.exit(1);
  console.log("PASS browser compare");
} catch (e) {
  const err = await page.locator(".gc-error").textContent().catch(() => "");
  console.error("FAIL", e.message, "ui error:", err);
  process.exit(1);
} finally {
  await browser.close();
}