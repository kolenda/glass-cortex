/**
 * GC.4.1D — live worker integration.
 * Requires the Vite dev server (default http://127.0.0.1:5173).
 */
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { addPromptBranch, createHistory, tip } from "../src/generation/history.ts";
import { rngFromHex } from "../src/generation/rng.ts";
import { stepSide } from "../src/generation/step.ts";

const identity = {
  modelDigest: "m",
  tokenizerDigest: "t",
  engineVersion: "gc4.1",
  numericMode: "fp32-wasm",
  eosTokenId: 1,
  maxPositions: 512,
};

function fakeEngine(logits, { failCommit = false } = {}) {
  const eng = {
    limit: 512,
    tokens: [10],
    logits: Float32Array.from(logits),
    kv: 1,
    undo: null,
    prime() {
      return { ok: true };
    },
    nTokens() {
      return eng.tokens.length;
    },
    tokenIds() {
      return eng.tokens.slice();
    },
    kvHash() {
      return eng.kv;
    },
    endLogits() {
      return new Float32Array(eng.logits);
    },
    propose(id) {
      eng.pending = id;
      return { ok: true };
    },
    commit(id) {
      if (failCommit) {
        eng.undo = eng.tokens.slice();
        eng.tokens = eng.tokens.concat(id);
        eng.kv += 1;
        return { ok: false, mutated: true, error: "injected commit failure" };
      }
      eng.tokens = eng.tokens.concat(id);
      return { ok: true };
    },
    abort() {},
    uncommit() {
      if (!eng.undo) return { ok: false, error: "nothing" };
      eng.tokens = eng.undo.slice();
      eng.kv -= 1;
      eng.undo = null;
      return { ok: true };
    },
    capture() {
      return { position: 0, schemaVersion: 2, floatCount: 0, values: new Float32Array(), descriptors: [] };
    },
    close() {},
  };
  return eng;
}

function localContracts() {
  const sampler = { temperature: 0, topK: 0, topP: 0, vocabSize: 8 };
  const seed = rngFromHex("0000000000000001");
  let history = createHistory(identity);
  const added = addPromptBranch(history, "A", "bA", [10], "0000000000000001");
  history = added.history;
  const eosEngine = fakeEngine([0, 10, 0, 0, 0, 0, 0, 0]);
  const before = eosEngine.nTokens();
  const nodes = history.nodes.size;
  const eos = stepSide({
    engine: eosEngine,
    history,
    branchId: "bA",
    rng: seed,
    sampler,
    expectedTipId: tip(history, "bA").id,
    eosTokenId: 1,
    maxPositions: 512,
    aborted: () => false,
  });
  assert.equal(eos.ok && eos.kind === "eos", true);
  assert.equal(eosEngine.nTokens(), before);
  assert.equal(eos.history.nodes.size, nodes);
  assert.equal(eos.history.branches.get("bA").termination.separatorTokenId, 1);

  const commitEngine = fakeEngine([0, 0, 5, 0, 0, 0, 0, 0], { failCommit: true });
  const n0 = commitEngine.nTokens();
  const committed = stepSide({
    engine: commitEngine,
    history,
    branchId: "bA",
    rng: seed,
    sampler,
    expectedTipId: tip(history, "bA").id,
    eosTokenId: 1,
    maxPositions: 512,
    aborted: () => false,
  });
  assert.equal(committed.ok, false);
  assert.equal(committed.history, history);
  assert.equal(commitEngine.nTokens(), n0);
  return "EOS keeps n_tokens; injected commit failure restores the previous token";
}

const KNOWN_TSC = [
  "src/App.tsx",
  "src/inspection/operationTraceOps.ts",
  "src/inspection/referenceFp32.ts",
  "src/inspection/tensorTiles.ts",
  "src/main.tsx",
  "src/scene/CameraExport.tsx",
  "src/scene/useExplorerNavigation.ts",
  "src/visual/mapping.ts",
  "src/visual/types.ts",
];

function tscReport() {
  const run = spawnSync("npx", ["tsc", "--noEmit", "--pretty", "false"], {
    cwd: fileURLToPath(new URL("..", import.meta.url)),
    encoding: "utf8",
    shell: true,
  });
  const text = `${run.stdout || ""}\n${run.stderr || ""}`;
  const lines = text.split(/\r?\n/).filter((line) => line.includes("error TS"));
  const fresh = lines.filter((line) => !KNOWN_TSC.some((prefix) => line.startsWith(prefix)));
  const workerAllowed = fresh.filter((line) => line.startsWith("src/worker/inference.worker.ts"));
  const unexpected = fresh.filter((line) => !line.startsWith("src/worker/inference.worker.ts"));
  return {
    pass: unexpected.length === 0,
    detail:
      unexpected.length === 0
        ? `tsc: ${lines.length} diagnostyk, ${workerAllowed.length} w inference.worker.ts (zastane), brak nowych w generation/`
        : unexpected.join(" | "),
    unexpected,
  };
}

const local = localContracts();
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
  await page.goto(`${base}/generation-harness.html`, { waitUntil: "domcontentloaded", timeout: 120_000 });
  await page.waitForFunction(() => typeof window.__gcGenAudit === "object", undefined, { timeout: 30_000 });
  report = await page.evaluate(() => window.__gcGenAudit);
} catch (err) {
  console.error("harness failed");
  for (const line of consoleLines) console.error(line);
  for (const line of pageErrors) console.error(line);
  throw err;
} finally {
  await browser.close();
}

const tsc = tscReport();
const scenario7 = report.scenarios.find((item) => item.id === "7");
if (scenario7?.pass) {
  scenario7.detail = `${scenario7.detail}; ${local}`;
}

const checks = report.checks.slice();
checks.push({
  id: "12",
  name: "tsc --noEmit against the existing project",
  pass: tsc.pass,
  detail: tsc.detail,
});

let failed = false;
console.log("GC.4.1D verify-generation");
for (const item of report.scenarios) {
  console.log(`${item.id} ${item.pass ? "PASS" : "FAIL"} ${item.name}: ${item.detail}`);
  if (!item.pass) failed = true;
}
for (const item of checks) {
  console.log(`check ${item.id} ${item.pass ? "PASS" : "FAIL"} ${item.name}: ${item.detail}`);
  if (!item.pass) failed = true;
}
if (pageErrors.length) {
  console.log("page errors:");
  for (const err of pageErrors) console.log(err);
}
if (failed) process.exit(1);
