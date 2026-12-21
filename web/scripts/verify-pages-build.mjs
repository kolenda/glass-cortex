import { chromium } from "playwright";
import assert from "node:assert/strict";

const base = new URL(process.env.GC_URL ?? "http://127.0.0.1:5191/glass-cortex/");
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
page.setDefaultTimeout(45000);
await page.addInitScript(() => {
  const post = Worker.prototype.postMessage;
  window.__testWorkerMessages = [];
  Worker.prototype.postMessage = function (message, ...args) {
    if (["compare", "computeFibers", "computeSensitivity"].includes(message.type)) window.__testWorkerMessages.push(message.type);
    return post.call(this, message, ...args);
  };
});
let requests = [], bad = [];
page.on("request", request => { if (request.url().startsWith(base.origin)) requests.push(request.url()); });
page.on("response", response => { if (response.url().startsWith(base.origin) && response.status() >= 400) bad.push(`${response.status()} ${response.url()}`); });
page.on("requestfailed", request => { if (request.url().startsWith(base.origin)) bad.push(`${request.failure()?.errorText} ${request.url()}`); });
async function verify() {
  await page.waitForFunction(() => window.__gcLast?.ok && window.__gcInspection?.getSnapshot().displayed?.A?.snapshot && window.__gcLiveRender?.samples?.length);
  await page.waitForTimeout(500);
  assert.deepEqual(await page.evaluate(() => window.__testWorkerMessages), ["compare"]);
  assert.equal(await page.inputValue("#prompt-a"), "The dog runs");
  assert.equal(await page.inputValue("#prompt-b"), "The cat runs");
  assert.equal(await page.getByTestId("encoding-activations").getAttribute("aria-checked"), "true");
  const expected = ["assets/inference.worker-", "wasm/glass-cortex.js", "wasm/glass-cortex.wasm", "models/stories260K/stories260K.bin", "models/stories260K/tok512.bin"];
  for (const resource of expected) assert.ok(requests.some(url => url.startsWith(new URL(resource, base).href)), `missing ${resource}: ${requests.join(", ")}`);
  assert.deepEqual(bad, []);
  assert.ok(requests.every(url => new URL(url).pathname.startsWith(base.pathname)), `request escaped base: ${requests.join(", ")}`);
  console.log(`PASS production ${base.pathname}: one Compare and all worker, WASM and model resources`);
}
try {
  await page.goto(`${base.href}?gcProbe`, { waitUntil: "domcontentloaded" }); await verify();
  requests = []; bad = [];
  await page.reload({ waitUntil: "domcontentloaded" }); await verify();
} finally { await browser.close(); }
