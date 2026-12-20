/**
 * GC.3.2 §4 operations: node smoke + native catalog + one worker verify batch.
 */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, join } from "node:path";
import { chromium } from "playwright";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const repo = join(root, "..");
const src = (rel) => pathToFileURL(join(root, rel)).href;

const { softmaxDistribution } = await import(src("src/inspection/distribution.ts"));
const { validateSnapshot } = await import(src("src/inspection/validateSnapshot.ts"));
const { INSPECTION_SCHEMA_VERSION, GC_INSPECTION_DESC_COUNT } = await import(src("src/inspection/stages.ts"));
const { refLinearRow, refRopePair, refSilu, tolOk, tolWasmOk } = await import(src("src/inspection/referenceFp32.ts"));
const { compareTraces } = await import(src("src/inspection/traceCompare.ts"));

{
  const d = softmaxDistribution([1, 2, 3, 0]);
  let sum = 0;
  for (const p of d.probs) sum += p;
  assert.ok(Math.abs(sum - 1) <= 1e-12);
}

{
  const ref = refLinearRow([0.5, -0.25], [2, 4]);
  assert.equal(ref.terms.length, 2);
  assert.ok(tolOk(ref.sum, ref.prefixes[ref.prefixes.length - 1]));
}

{
  const [e, o] = refRopePair(1, 0, 0, 0);
  assert.ok(Math.abs(e - 1) < 1e-6 && Math.abs(o) < 1e-6);
}

assert.ok(tolOk(refSilu(0.5), refSilu(0.5)));

{
  const a = { resultValue: 1, terms: [0.5, 0.5], prefixes: [0, 0.5, 1] };
  const b = { resultValue: 1, terms: [0.5, 0.5], prefixes: [0, 0.5, 1] };
  const d = compareTraces(a, b);
  assert.equal(d.resultDelta, 0);
}

{
  const desc = Array.from({ length: GC_INSPECTION_DESC_COUNT }, (_, i) => {
    const layer = i < 90 ? Math.floor(i / 18) : -1;
    const stage = i < 90 ? i % 18 : 18 + (i - 90);
    const attention = stage === 7 || stage === 8;
    return { stage, layer, head: -1, offsetFloats: i * 64, rows: 8, cols: attention ? 4 : 8, rank: 2 };
  });
  const snap = {
    sessionId: 1,
    position: 3,
    schemaVersion: INSPECTION_SCHEMA_VERSION,
    floatCount: GC_INSPECTION_DESC_COUNT * 64,
    values: new Float32Array(GC_INSPECTION_DESC_COUNT * 64),
    descriptors: desc,
    timingMs: 0,
  };
  assert.equal(validateSnapshot(snap).ok, true);
}

const capBin = join(repo, "build-native", "Release", "capture_native.exe");
const model = join(repo, "public", "models", "stories260K", "stories260K.bin");
const tok = join(repo, "public", "models", "stories260K", "tok512.bin");
await new Promise((resolve, reject) => {
  const p = spawn(capBin, ["--test-catalog", "--weights", model, "--tok", tok], {
    stdio: ["ignore", "pipe", "pipe"],
    cwd: repo,
  });
  let err = "";
  p.stderr.on("data", (d) => (err += d));
  p.on("close", (code) => (code === 0 ? resolve() : reject(new Error(err || `catalog exit ${code}`))));
});
console.log("PASS native catalog weights kv");

const golden = JSON.parse(readFileSync(join(repo, "tests", "golden.json"), "utf8"));
const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const browser = await chromium.launch();
const page = await browser.newPage();
await page.goto(base, { waitUntil: "domcontentloaded", timeout: 120_000 });
await page.waitForFunction(
  () => {
    const btn = document.querySelector("button.primary");
    return btn && !btn.disabled && !document.body.innerText.includes("Loading WASM");
  },
  undefined,
  { timeout: 180_000 },
);

await page.fill("#prompt-a", golden[0].prompt);
await page.fill("#prompt-b", golden[1].prompt);
await page.click("button.primary");
await page.waitForFunction(() => window.__gcLast?.ok, undefined, { timeout: 300_000 });

const report = await page.evaluate(async () => {
  const api = window.__gcInspectHarness;
  const last = window.__gcLast;
  if (!api?.runOperationsVerify || !last?.ok) throw new Error("harness.runOperationsVerify missing");
  return api.runOperationsVerify(last.runId);
});

await browser.close();

if (!report.ok) {
  console.error("Mismatches:", report.mismatchCount);
  for (const m of report.mismatches) {
    console.error(`  [${m.op}] ${m.label} (${m.kind}): ${m.message}`, m.expected, m.actual);
  }
  throw new Error(`operations verify failed: ${report.mismatchCount} mismatches`);
}

console.log("\n=== GC.3.2 operation coverage (worker batch) ===");
console.log("totalCases", report.totalCases);
assert.equal(report.totalCases, 33_616, "baseline component checks and reconstructions");
console.log(
  "globalMax",
  JSON.stringify({
    captureVsRecon: report.globalMax.capture,
    refVsRecon: report.globalMax.ref,
    prefix: report.globalMax.prefix,
    term: report.globalMax.term,
  }),
);
const rows = Object.entries(report.coverage).sort((a, b) => a[0].localeCompare(b[0]));
console.log("\n| operation | cases | max |cap−recon| | max |ref−recon| | max |prefix| |");
console.log("| --- | ---: | ---: | ---: | ---: |");
for (const [op, s] of rows) {
  console.log(
    `| ${op} | ${s.cases} | ${s.maxCapErr.toExponential(3)} | ${s.maxRefErr.toExponential(3)} | ${s.maxPrefixErr.toExponential(3)} |`,
  );
}
console.log("\nverify-operations: ok");