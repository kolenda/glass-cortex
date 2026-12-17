import { chromium } from "playwright";

const counts = [1000, 10000, 100000];
const base = process.env.GC_URL ?? "http://localhost:5173";

async function runCase(page, count, orbit) {
  const timeout = count >= 100_000 ? 600_000 : count >= 10_000 ? 300_000 : 180_000;
  await page.goto(`${base}/?bench=${count}&orbit=${orbit ? 1 : 0}`, {
    waitUntil: "domcontentloaded",
    timeout: 120_000,
  });
  await page.waitForFunction(() => window.__gcBenchDone === true, null, {
    timeout,
  });
  return page.evaluate(() => window.__gcBenchReport);
}

async function main() {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  const results = [];
  for (const count of counts) {
    for (const orbit of [false, true]) {
      const report = await runCase(page, count, orbit);
      results.push(report);
      console.log(JSON.stringify(report));
    }
  }
  await browser.close();
  return results;
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});