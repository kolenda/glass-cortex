// Test-only checks. Missing evidence is never a measured mismatch.
import assert from "node:assert/strict";

export function sample(value, where) {
  if (value == null || (typeof value === "number" && !Number.isFinite(value))) {
    throw Object.assign(new Error(`COVERAGE: ${where}`), { code: "COVERAGE" });
  }
  return value;
}

export function check(key, actual, expected, tolerance = 0) {
  sample(actual, key);
  sample(expected, key + ".expected");
  if (tolerance && typeof actual === "number" && typeof expected === "number" &&
      Math.abs(actual - expected) <= tolerance) return;
  try {
    assert.deepStrictEqual(actual, expected, key);
  } catch (error) {
    error.check = key;
    error.message = `${key}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`;
    throw error;
  }
}

export const launchOptions = process.env.H_GPU ? {
  args: ["--enable-webgl", "--ignore-gpu-blocklist", "--use-angle=d3d11",
    "--disable-software-rasterizer", "--force-high-performance-gpu"],
} : {};

export const profile = Object.freeze({
  promptA: "Once upon a time there was a little dog.",
  promptB: "Once upon a time there was a little cat.",
  seedHex: "0000000000000001", temperature: 0.8, topK: 0, topP: 0.9,
  maxNewTokens: 128, sides: "AB", rate: 2,
});

export async function startRun(page, config = profile) {
  await page.fill("#prompt-a", config.promptA);
  await page.fill("#prompt-b", config.promptB);
  await page.locator(".gt-sides-pick button", { hasText: config.sides === "AB" ? /^A\+B$/ : /^A$/ }).click();
  await page.click(".gt-sampler-trigger");
  for (const [label, key] of [["Temperature", "temperature"], ["Top-K", "topK"], ["Top-P", "topP"],
    ["Seed (hex)", "seedHex"], ["Max new tokens", "maxNewTokens"]]) {
    const field = page.getByLabel(label, { exact: true });
    if (await field.inputValue() !== String(config[key])) await field.fill(String(config[key]));
  }
  await page.click(".gt-sampler-trigger");
  await page.getByTestId("generate-run").click();
  await page.getByLabel("Tokens per second").selectOption(String(config.rate));
  await page.waitForFunction(() => {
    const t = window.__gcTimeline.getSnapshot();
    const d = window.__gcInspection.getSnapshot().displayed;
    return t.K >= 1 && d?.A?.source?.kind === "generate" && d.A.source.runId === t.runId;
  });
}

export async function readProfile(page) {
  return page.evaluate(() => {
    const t = window.__gcTimeline.getSnapshot();
    return { ...t.activeConfig, rate: t.rate, selected: document.querySelector('[aria-label="Tokens per second"]')?.value,
      viewport: [innerWidth, innerHeight, devicePixelRatio] };
  });
}

export function checkProfile(actual, expected = profile) {
  for (const [key, value] of Object.entries(expected)) check("config." + key, actual[key], value);
  check("config.selected", actual.selected, String(expected.rate));
  check("config.viewport", actual.viewport, [1366, 768, 1]);
}

export async function generate(page, overrides = {}) {
  const expected = { ...profile, ...overrides };
  await startRun(page, expected);
  checkProfile(await readProfile(page), expected);
}

// H/drag: count trusted events delivered at the range, independently of loop iterations.
export async function drag(page, moves = 100) {
  const slider = page.locator(".gt-scrub-input");
  await slider.evaluate(el => {
    const events = { down: 0, moves: 0, up: 0, inputs: [] };
    const controller = new AbortController();
    for (const [event, key] of [["pointerdown", "down"], ["pointermove", "moves"], ["pointerup", "up"], ["input", "inputs"]]) {
      el.addEventListener(event, e => {
        if (!e.isTrusted) return;
        if (key === "inputs") events.inputs.push(Number(el.value));
        else if (key !== "moves" || e.buttons === 1) events[key]++;
      }, { capture: true, signal: controller.signal });
    }
    el.finishDrag = () => { controller.abort(); delete el.finishDrag; return events; };
  });
  const box = sample(await slider.boundingBox(), "slider");
  const x = box.x + 10, y = box.y + box.height / 2, dx = box.width - 20;
  await page.mouse.move(x + dx, y);
  await page.mouse.down();
  try {
    for (let i = 0; i < moves; i++) await page.mouse.move(x + dx * ((i * 47) % 101) / 100, y);
  } finally {
    await page.mouse.up();
  }
  return slider.evaluate(el => el.finishDrag());
}

export function checkDrag(events) {
  check("slider.down", events.down, 1);
  check("slider.up", events.up, 1);
  sample(events.inputs.at(-1), "slider.input");
  check("slider.moves", events.moves, 100);
}

export async function readPath(page) {
  return page.getByTestId("term-path").first().evaluate(root =>
    ["path-sum", "path-y-a"].map(id => {
      const field = root.querySelector('[data-testid="' + id + '"]');
      const text = field?.innerText.trim().replace("−", "-");
      const raw = field?.dataset.value;
      return { raw: raw ? Number(raw) : null, text: text ? Number(text) : null };
    }));
}

export function checkPath([sum, y], oracle) {
  for (const [key, field, expected] of [["y", y, oracle.y], ["sum", sum, oracle.prefixes[4]]]) {
    check("path." + key, field.raw, expected);
    check("text." + key, field.text, expected, 5.1e-7);
  }
}

export function checkLogit(labels, id) {
  sample(labels, "ranking response");
  const matches = labels.filter(label => /^Logit\b/.test(label) && new RegExp("\\bid " + id + "\\b").test(label));
  check("ranking.logit", matches.length, 1);
  return labels.indexOf(matches[0]);
}

export function checkAttention(rows, a, b) {
  check("attention.rows", rows.length, Math.max(a.length, b.length));
  for (const [t, row] of rows.entries()) {
    check("attention.t", row.t, t);
    for (const [side, values] of [["a", a], ["b", b]]) {
      const text = sample(row[side], "attention." + side).trim();
      if (t >= values.length) check("attention.mask." + side, text, "—");
      else {
        check("attention.unit." + side, /^\d+(\.\d+)?%$/.test(text), true);
        check("attention." + side + "." + t, Number(text.slice(0, -1)) / 100, values[t], 5e-4);
      }
    }
  }
}

// Attach before goto. Keep only scalar routing data, never prompts or transferable views.
export async function observeWorker(page) {
  await page.addInitScript(() => {
    const events = window.gcTraffic = [];
    const seen = new WeakSet(), post = Worker.prototype.postMessage;
    function record(direction, m) {
      const { type, requestId, runId, ok, error, source } = m;
      events.push({ direction, type, requestId, runId, ok, error, source: source && { ...source }, at: performance.now() });
    }
    Worker.prototype.postMessage = function (msg, ...rest) {
      if (!seen.has(this)) {
        seen.add(this);
        this.addEventListener("message", e => record("in", e.data));
      }
      record("out", msg);
      return post.call(this, msg, ...rest);
    };
  });
}

export function sameCamera(a, b) {
  return ["position", "target"].every(key => a?.[key]?.length === 3 && b?.[key]?.length === 3 &&
    a[key].every((v, i) => Math.abs(v - b[key][i]) < 1e-5));
}
