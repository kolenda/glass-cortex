import { run, start, forward, capture, check, sut, tile, dot, f } from './base.mjs';
import { setup, open, snap, back } from './ui.mjs';
await run('H06', async (u, t, e) => {
  const api = await sut();
  await start(u, 0);
  check('k', await u.p.evaluate(() => fr().target.k), 0);
  await setup(u);
  const ids = await u.p.evaluate(() => ['A', 'B'].map(s => tl().sides[s].chips.slice(0, 12).map(c => c.tokenId)));
  const sides = ids.map(v => {
    const s = capture(v),
      r = forward(v).R[-1],
      x = s.T(-1, 18);
    s.floatCount = s.values.length;
    const logits = Array.from({
      length: 512
    }, (_, j) => dot(x, tile(0, 0, j, j + 1, 0, 64)).sum);
    const den = logits.reduce((a, l) => a + Math.exp(l), 0),
      probs = logits.map(l => Math.exp(l) / den);
    const log = logits.map((_, j) => api.logitTrace(s, j, {
        readWeight: tile
      })),
      prob = logits.map((_, j) => api.probTrace(s, j).resultValue);
    return {
      logits,
      probs,
      log: log.map(z => z.resultValue),
      prob,
      rms: x[52],
      x: x[3],
      w: tile(0, 0, 378, 379, 3, 4)[0],
      c: log[378].terms[3],
      series: !!log[378].series,
      forwardMax: Math.max(...logits.map((l, j) => Math.abs(l - r[19][j]))),
      rmsMax: Math.max(...x.map((y, j) => Math.abs(y - r[18][j])))
    };
  });
  e.sides = sides;
  for (let s of sides) {
    check('own forward', s.forwardMax < .0002 && s.rmsMax < .0002, true);
    check('c', s.c, f(s.x * s.w));
  }
  e.control = true;
  for (let [metric, ref, got] of [['logit', 'logits', 'log'], ['probability', 'probs', 'prob']]) {
    for (let i = 0; i < 3; i++) {
      const val = (field, j) => i === 2 ? sides[1][field][j] - sides[0][field][j] : sides[i][field][j];
      t('numbers', metric + ' 512 ' + ['A', 'B', 'delta'][i], 0, Math.max(...Array.from({
        length: 512
      }, (_, j) => Math.abs(val(ref, j) - val(got, j)))), metric === 'logit' ? 0 : 1e-13);
    }
  }
  t('address', 'Wcls 19 input', 18, api.LINEAR_INPUT_STAGE[19] ?? 'unmapped');
  for (let i of [0, 1]) t('address', 'Wcls x/w series ' + i, true, sides[i].series);
  for (let [metric, scope, re, stage, field] of [['logit', null, /^logit\/378 /, 19, 'logits'], ['probability', {
    limit: 512
  }, /^prob\/378 /, 19, 'probs'], ['activation', {
    layer: -1,
    stage: 18,
    limit: 64
  }, /s18\[52\]/, 18, 'rms'], ['contribution', {
    layer: -1,
    filters: {
      row: 378,
      col: 3
    }
  }, /W\[378,3\]/, 19, 'logits']]) {
    let r = e[metric] = {};
    r.hit = await open(u, metric, scope, re);
    if (r.hit.missing) {
      t('DOM', metric + ' hit', true, null);
      continue;
    }
    const values = sides.map(s => field === 'rms' ? s.rms : s[field][378]);
    for (let i of [0, 1, 2, 0]) {
      await u.p.locator('.gc-side-toggle button').nth(i).click();
      await u.wait(420);
      const z = await snap(u),
        key = metric + ' ' + z.side;
      (r.views ??= []).push(z);
      check('selected side', z.side, ['A', 'B', 'Δ'][i]);
      if (metric === 'contribution') {
        t('address', key + ' term', 3, z.detail?.termIndex);
        for (let n of [0, 1]) {
          const trace = z[n ? 'B' : 'A'];
          t('numbers', key + ' c' + n, sides[n].c, trace?.c);
          t('numbers', key + ' x' + n, sides[n].x, trace?.x);
          t('numbers', key + ' w' + n, sides[n].w, trace?.w);
        }
      }
      t('address', key + ' stage', stage, z.detail?.tensor?.stage);
      t('DOM', key + ' result', i === 2 ? values[1] - values[0] : values[i], z.result ? Number(z.result) : null, 1e-6);
      if (i === 0) for (let [n, side] of ['A', 'B'].entries()) t('numbers', key + ' trace ' + side, values[n], z[side]?.value, 1e-10);
    }
    await back(u);
    r.back = await snap(u);
    t('DOM', metric + ' back list', true, await u.test('difference-panel').isVisible());
    await back(u, true);
    r.reopen = await snap(u);
    t('address', metric + ' forward', [stage, field === 'rms' ? 52 : 378], [r.reopen.detail?.tensor?.stage, r.reopen.detail?.outputIndex]);
    await back(u);
  }
});
