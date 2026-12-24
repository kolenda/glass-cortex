import { run, start, check } from './base.mjs';
import { installDraw } from './strip.mjs';

// Block real replies in the inference worker, preserving transfer lists and order.
await run('H27', async (u, t, e) => {
  const {
    p
  } = u;
  for (const action of ['restart', 'cancel']) for (const phase of ['resolveInspection', 'inspectOperation']) {
    const key = action + ' ' + phase;
    await u.load();
    await start(u, 2);
    await u.button('Explorer').click();
    await u.lod(3);
    await u.lod(4);
    const old = await p.evaluate(() => tl().runId);
    const w = p.workers().find(w => w.url().includes('inference'));
    await w.evaluate(({
      old,
      phase
    }) => {
      const send = self.postMessage.bind(self);
      self.held = [];
      self.fresh = [];
      self.postMessage = (m, ...a) => {
        if (m.runId === old && m.type === phase) return void held.push([m, ...a]);
        if (m.runId !== old && m.type === 'resolveInspection') return void fresh.push([m, ...a]);
        send(m, ...a);
      };
      self.release = () => {
        self.postMessage = send;
        for (const args of fresh) send(...args);
      };
      self.late = () => {
        for (const args of held) send(...args);
      };
    }, {
      old,
      phase
    });
    await installDraw(p);
    await p.evaluate(() => {
      window.rows = [];
      const probe = window.gcDraw;
      // Record actual post-draw attribute values even when the frame has no term mesh.
      probe.monitor = (rgb, error) => rows.push({
        error,
        run: tl().runId,
        phase: tl().phase,
        source: fr()?.A.source?.runId,
        sourceKind: fr()?.A.source?.kind,
        B: fr()?.B.source?.runId,
        BKind: fr()?.B.source?.kind,
        k: fr()?.target.k,
        dom: document.querySelector('[data-testid=nav-result]')?.innerText,
        rgb
      });
    });
    await u.wait(300);
    const before = await p.evaluate(() => rows.findLast(r => r.rgb));
    check('positive draw', before?.source, old);
    await p.locator('.gt-scrub-input').fill('-2');
    await p.locator('.gt-scrub-input').dispatchEvent('pointerup');
    const pair = await w.evaluate(async () => {
      for (let i = 0; i < 200 && held.length < 2; i++) await new Promise(r => setTimeout(r, 50));
      return held.map(([m]) => [m.requestId, m.runId, m.ok]);
    });
    check('held pair', pair.map(r => r.slice(1)), [[old, true], [old, true]]);
    await p.evaluate(() => rows.length = 0);
    if (action === 'restart') await u.label('Restart').click();else await u.test('mode-compare').click();
    await p.waitForFunction(old => tl().runId !== old, old);
    if (action === 'restart') {
      await p.waitForFunction(() => tl().phase === 'ready');
      if (await u.label('Pause').count()) await u.label('Pause').click();
    }
    await u.wait(400);
    const split = await p.evaluate(old => rows.filter(r => r.run !== old).length, old);
    await w.evaluate(() => self.late());
    await u.wait(500);
    await p.waitForFunction(pair => pair.every(([id]) => h.traffic.some(m => m.id === id)), pair);
    const draws = await p.evaluate(old => rows.splice(0).filter(r => r.run !== old), old);
    check('draws around late pair', split > 0 && draws.length > split, true);
    const stale = r => (r.sourceKind === 'generate' && r.source === old) || (r.BKind === 'generate' && r.B === old) || !!(r.dom && r.dom === before.dom) || !!(r.rgb && r.rgb.every((v, i) => Math.abs(v - before.rgb[i]) < 1e-6));
    check('old DOM measured', !!before.dom, true);
    check('independent source control', stale({
      source: old, sourceKind: 'generate'
    }), true);
    check('independent DOM control', stale({
      dom: before.dom
    }), true);
    check('independent color control', stale({
      rgb: before.rgb
    }), true);
    check('no GL probe errors', draws.every(r => !r.error), true);
    e.control = true;
    e[key] = {
      old,
      pair,
      before,
      split,
      draws
    };
    for (const [name, list] of [['pending', draws.slice(0, split)], ['late', draws.slice(split)]]) t('address', key + ' ' + name, 0, list.filter(stale).length);
    await w.evaluate(() => self.release());
    if (action === 'restart') {
      await p.waitForFunction(old => fr()?.A.source?.runId === tl().runId && tl().runId !== old && fr()?.detail.traceA, old);
      await u.pause();
      await u.wait();
      const end = e[key].end = await p.evaluate(() => rows.at(-1));
      check('new run drawn', !!end.rgb && end.source === end.run && end.B === end.run, true);
    }
  }
});
