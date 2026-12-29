/**
 * Fibers FD regression: compare completes without FD; fibers finish with real S edges.
 */
import { chromium } from "playwright";

const DOG = "Once upon a time there was a little dog.";
const REF_S_L0_42_TO_L2_28 = -0.307769; // GC.2.3 reference (analyze_prompt)
const DIM = 64;
function pairIndex(L, M) {
  let idx = 0;
  for (let a = 0; a < 5; a++) {
    for (let b = a + 1; b < 5; b++) {
      if (a === L && b === M) return idx;
      idx++;
    }
  }
  return -1;
}
const TOL = 0.02;

async function main() {
  const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
  const browser = await chromium.launch();
  const page = await browser.newPage({viewport:{width:1366,height:768},deviceScaleFactor:1});
  await page.goto(base, { waitUntil: "domcontentloaded", timeout: 120_000 });
  await page.waitForFunction(
    () => {
      const btn = document.querySelector("button.primary");
      return btn && !btn.disabled && !document.body.innerText.includes("Loading WASM");
    },
    undefined,
    { timeout: 120_000 },
  );

  await page.click("text=Fibers");
  await page.fill("#prompt-a", DOG);
  await page.fill("#prompt-b", DOG);
  const t0 = Date.now();
  await page.click("button.primary");
  await page.waitForFunction(() => window.__gcLast?.ok, undefined, { timeout: 120_000 });
  const compareMs = Date.now() - t0;
  if (await page.evaluate(() => window.__gcLast?.sensitivityReady === true)) {
    throw new Error("Compare unexpectedly computed sensitivity");
  }
  await page.waitForFunction(() => !!window.__gcInspection?.getSnapshot().displayed?.A?.source, undefined, { timeout: 120_000 });
  await page.getByTestId("compute-sensitivity").click();
  await page.waitForFunction(
    () => window.__gcLast?.sensitivityReady === true,
    undefined,
    { timeout: 300_000 },
  );
  const fibersMs = Date.now() - t0 - compareMs;

  const sensOff = pairIndex(0, 2) * DIM * DIM + 42 * DIM + 28;
  const check = await page.evaluate(
    ({ ref, off }) => {
    const last = window.__gcLast;
    const sens = last?.a?.sensitivity;
    if (!sens || sens.length < 40960) return { ok: false, reason: "missing sensitivity" };
    const offIdx = off;
    const s = sens[offIdx];
    const finite = Number.isFinite(s);
    const hasEdges = [...sens].some((v) => Math.abs(v) > 1e-6);
    return {
      ok: finite && hasEdges && Math.abs(s - ref) < 0.02,
      s,
      hasEdges,
      compareMs: last.timingCompareMs,
      fibersMs: last.timingFibersMs,
    };
  },
    { ref: REF_S_L0_42_TO_L2_28, off: sensOff },
  );

  if (!check.ok) {
    throw new Error(`fibers check failed: ${JSON.stringify(check)}`);
  }

  console.log(
    `PASS fibers compare≈${Math.round(check.compareMs ?? compareMs)}ms FD≈${Math.round(check.fibersMs ?? fibersMs)}ms S[L0:42→L2:28]=${check.s.toFixed(6)}`,
  );
  await browser.close();
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});