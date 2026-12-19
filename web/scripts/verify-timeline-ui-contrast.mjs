/**
 * GC.4.2B — contrast checks on timeline UI harness (WCAG 2.1 relative luminance).
 * Requires Vite dev server. GC_URL defaults to http://127.0.0.1:5173.
 */
import { chromium } from "playwright";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const MIN_RATIO = 4.5;

const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: 1366, height: 768 },
  deviceScaleFactor: 1,
});

try {
  await page.goto(`${base}/timeline-ui-harness.html`, { waitUntil: "networkidle" });
  await page.waitForFunction(() => typeof window.__gcTimelineUi === "object");

  await page.evaluate(() => window.__gcTimelineUi.setScenario("playing-ab"));
  await page.waitForSelector('[data-scenario="playing-ab"]');

  const tokenResolved = await page.evaluate(() => {
    const html = getComputedStyle(document.documentElement).getPropertyValue("--gc-text").trim();
    const color = getComputedStyle(document.documentElement).color;
    return { htmlColor: color, gcTextVar: html };
  });
  if (!tokenResolved.gcTextVar || tokenResolved.htmlColor === "rgb(0, 0, 0)") {
    console.error("FAIL CSS tokens: --gc-text not applied", tokenResolved);
    process.exit(1);
  }
  console.log(`PASS CSS tokens resolved (--gc-text ${tokenResolved.gcTextVar || "via cascade"})`);

  const samplesPlaying = await contrastSamples(page, [
    { sel: ".gt-tbtn:not(:disabled)", name: "transport button" },
    { sel: ".gt-tbtn-primary:not(:disabled)", name: "play/pause primary" },
    { sel: ".gt-chip.gt-zone-current", name: "current token" },
    { sel: ".gt-chip.gt-zone-past", name: "past token", first: true },
    { sel: ".gt-k-counter", name: "k counter" },
    { sel: ".gt-mode-switch button.on", name: "mode tab active" },
    { sel: ".gt-sides-pick button.on", name: "sides pick active" },
    { sel: ".gc-prompt-input", name: "prompt input" },
    { sel: ".gt-chip.gt-zone-future", name: "future token", first: true },
    { sel: ".gt-chip-lab", name: "token label", first: true },
  ]);

  await page.evaluate(() => window.__gcTimelineUi.setScenario("paused-mid"));
  await page.waitForSelector('[data-scenario="paused-mid"]');
  await page.evaluate(() => window.__gcTimelineUi.openSampler());
  await page.waitForSelector(".gt-sampler-pop-portal");

  const samplesSampler = await contrastSamples(page, [
    { sel: ".gt-sampler-pop-portal .gt-field span:first-child", name: "sampler label", first: true },
    { sel: ".gt-sampler-pop-portal .gt-field input", name: "sampler input", first: true },
    { sel: ".gt-sampler-pop-portal .gt-draft-note", name: "draft note" },
    { sel: ".gt-sampler-trigger", name: "sampler trigger" },
  ]);

  const all = [...samplesPlaying, ...samplesSampler];
  let failed = false;
  for (const row of all) {
    const ok = row.ratio >= MIN_RATIO;
    console.log(`${ok ? "PASS" : "FAIL"} ${row.name}: ${row.ratio.toFixed(2)}:1 (fg ${row.fg}, bg ${row.bg})`);
    if (!ok) failed = true;
  }
  if (failed) process.exit(1);
} finally {
  await browser.close();
}

async function contrastSamples(page, specs) {
  return page.evaluate(
    ({ specs, minRatio }) => {
      function parseRgb(css) {
        if (!css || css === "transparent") return null;
        const el = document.createElement("div");
        el.style.color = css;
        document.body.appendChild(el);
        const computed = getComputedStyle(el).color;
        document.body.removeChild(el);
        const m = computed.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?\)/);
        if (!m) return null;
        return {
          r: Number(m[1]),
          g: Number(m[2]),
          b: Number(m[3]),
          a: m[4] !== undefined ? Number(m[4]) : 1,
        };
      }

      function lum({ r, g, b }) {
        const f = (c) => {
          c /= 255;
          return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
        };
        return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
      }

      function blend(fg, bg) {
        const a = fg.a + bg.a * (1 - fg.a);
        if (a <= 0) return bg;
        return {
          r: (fg.r * fg.a + bg.r * bg.a * (1 - fg.a)) / a,
          g: (fg.g * fg.a + bg.g * bg.a * (1 - fg.a)) / a,
          b: (fg.b * fg.a + bg.b * bg.a * (1 - fg.a)) / a,
          a,
        };
      }

      function effectiveBackground(el) {
        let base = { r: 8, g: 12, b: 18, a: 1 };
        const chain = [];
        let node = el;
        while (node && node instanceof Element) {
          const st = getComputedStyle(node);
          const bg = parseRgb(st.backgroundColor);
          const op = Number(st.opacity);
          if (bg && bg.a > 0) chain.push({ ...bg, a: bg.a * (Number.isFinite(op) ? op : 1) });
          node = node.parentElement;
        }
        for (const layer of chain.reverse()) {
          base = blend(layer, base);
        }
        return base;
      }

      function ratio(fgCss, bgRgb) {
        const fg = parseRgb(fgCss);
        if (!fg || !bgRgb) return 0;
        const fgEff = blend({ ...fg, a: fg.a }, bgRgb);
        const l1 = lum(fgEff);
        const l2 = lum(bgRgb);
        const lighter = Math.max(l1, l2);
        const darker = Math.min(l1, l2);
        return (lighter + 0.05) / (darker + 0.05);
      }

      const out = [];
      for (const spec of specs) {
        const nodes = [...document.querySelectorAll(spec.sel)];
        const el = spec.first ? nodes[0] : nodes.find((n) => {
          const st = getComputedStyle(n);
          return st.display !== "none" && st.visibility !== "hidden";
        });
        if (!el) {
          out.push({ name: spec.name, ratio: 0, fg: "missing", bg: "missing" });
          continue;
        }
        const st = getComputedStyle(el);
        const bg = effectiveBackground(el);
        const fgCss = st.color;
        const op = Number(st.opacity);
        const fg = parseRgb(fgCss);
        if (fg && Number.isFinite(op)) fg.a *= op;
        const r = ratio(fg ? `rgba(${fg.r},${fg.g},${fg.b},${fg.a})` : fgCss, bg);
        out.push({
          name: spec.name,
          ratio: r,
          fg: fgCss,
          bg: `rgb(${Math.round(bg.r)},${Math.round(bg.g)},${Math.round(bg.b)})`,
          minRatio,
        });
      }
      return out;
    },
    { specs, minRatio: MIN_RATIO },
  );
}