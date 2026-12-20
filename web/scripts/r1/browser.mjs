import { chromium } from '../../node_modules/playwright/index.mjs';
export const dir = new URL('.', import.meta.url);
export async function browser(prod = false, headed = false) {
  const b = await chromium.launch({
    headless: true,
    args: [...(headed || process.env.H_GPU ? ['--ignore-gpu-blocklist', '--use-angle=d3d11', '--disable-software-rasterizer', '--force-high-performance-gpu'] : []), '--enable-webgl', '--disable-background-timer-throttling']
  });
  const p = await b.newPage({
    viewport: {
      width: 1366,
      height: 768
    },
    deviceScaleFactor: 1
  });
  const errors = [];
  p.on('pageerror', e => errors.push(e.message.slice(0, 200)));
  p.on('dialog', d => d.accept());
  p.setDefaultTimeout(45000);
  await p.addInitScript(() => {
    window.h = {
      traffic: [],
      posts: [],
      workers: 0,
      buffers: 0,
      programs: 0,
      allocated: 0,
      uploads: 0,
      bytes: 0,
      freeze: false,
      blocked: 0
    };
    const native = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (m, ...a) {
      if (!this.seen) {
        h.workers++;
        this.seen = true;
        this.addEventListener('message', e => {
          let d = e.data;
          if (d.type === 'sensitivityDone') h.fd = [d.sensitivityA?.[4096 + 42 * 64 + 28], d.sensitivityB?.[4096 + 42 * 64 + 28]];
          h.traffic.push({
            t: performance.now(),
            id: d.requestId,
            type: d.type,
            hit: d.cacheHit,
            p: d.source?.p,
            side: d.source?.side,
            ms: d.snapshot?.timingMs,
            bytes: (d.snapshot?.values?.byteLength || 0) + (d.logits?.byteLength || 0) + (d.data?.byteLength || 0) + (d.sensitivityA?.byteLength || 0) + (d.sensitivityB?.byteLength || 0) + (d.trace ? JSON.stringify(d.trace).length : 0)
          });
        });
      }
      h.posts.push({
        t: performance.now(),
        id: m.requestId,
        type: m.type,
        side: m.source?.side,
        p: m.source?.p
      });
      return native.call(this, m, ...a);
    };
  });
  const load = async () => {
    await p.goto(process.env.GC_URL ?? 'http://127.0.0.1:' + (prod ? 4183 : 5183) + '/?gcProbe=1', {
      waitUntil: 'domcontentloaded'
    });
    await p.waitForFunction(() => window.__gcTimeline?.getSnapshot().vocabSize === 512 && document.querySelector('.scene-stage canvas'));
    await p.evaluate(() => {
      window.tl = () => __gcTimeline.getSnapshot();
      window.fr = () => __gcInspection.getSnapshot().displayed;
      window.cv = document.querySelector('.scene-stage canvas');
      let gl = cv.getContext('webgl2');
      h.backend = gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL);
    });
  };
  try {
    await load();
  } catch (error) {
    await b.close();
    throw error;
  }
  const test = id => p.getByTestId(id),
    label = name => p.locator('[aria-label="' + name + '"]'),
    button = name => p.getByRole('button', {
      name,
      exact: true
    }).first(),
    wait = async (ms = 650) => {
      await p.waitForTimeout(ms);
      await p.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r()))));
    };
  const pause = async () => {
    if (await label('Pause').count()) await label('Pause').click();
    await p.waitForFunction(() => {
      if (tl().playback !== 'paused' || !fr()?.A.snapshot) return false;
      const d = fr();
      const run = tl().runId;
      if (d.A.source?.runId === run && d.B.source?.runId === run && d.A.status === 'ready' && d.B.status === 'ready') return true;
      return d.target.k === tl().k;
    });
  };
  const seek = async k => {
    await p.locator('.gt-scrub-input').fill(String(k));
    await p.locator('.gt-scrub-input').dispatchEvent('pointerup');
    await p.waitForFunction(k => tl().k === k && fr()?.target.k === k, k);
    await wait(250);
  };
  async function lod(l) {
    if (l <= 2) {
      await test('explorer-lod-' + l).click();
      await wait();
      return;
    }
    if (l === 3) {
      let tree = s => p.locator('.gc-explorer-tree button', {
        hasText: s
      }).first();
      await tree(/^Block L2$/).click();
      await tree(/^Block L2$/).dblclick();
      await p.waitForFunction(() => window.__gcLod === 2 && window.__gcNode?.startsWith('block/2'));
      await tree(/^Wo$/).click();
      await p.waitForFunction(() => window.__gcNode === 'block/2/10');
      await test('open-matrix-lod3').click();
      await p.waitForFunction(() => window.__gcExplorer?.detail?.pickFlat === 1795);
      await wait(800);
      let hit = await p.evaluate(() => {
        let d = __gcExplorer.detail,
          b = cv.getBoundingClientRect();
        return [d.pickSx + b.left, d.pickSy + b.top];
      });
      await p.mouse.click(...hit);
      await test('matrix-cell').waitFor();
      await wait(300);
    }
    if (l === 4) {
      await test('explain-value').click();
      await test('term-path').first().waitFor();
      await wait(750);
    }
  }
  return {
    b,
    p,
    load,
    test,
    label,
    button,
    wait,
    pause,
    seek,
    errors,
    lod
  };
}
