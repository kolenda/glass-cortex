import { run, start, forward, capture, check } from './base.mjs';
import { setup, open, snap, back } from './ui.mjs';
await run('H01', async (u, t, e) => {
  await start(u, 3, {
    promptB: 'Cat.'
  });
  await setup(u);
  const ids = await u.p.evaluate(() => ['A', 'B'].map(s => tl().sides[s].chips.map(c => c.tokenId)));
  const refs = {};
  for (let k of [3, 1]) refs[k] = ids.map((v, i) => {
    const a = v.slice(0, (i ? 5 : 12) + k);
    return {
      r: forward(a).R[1],
      s: capture(a)
    };
  });
  for (let stage of [7, 8]) for (let [h, j] of [[5, 4], [7, 4], [3, 7], [0, 1]]) {
    let key = stage + ' H' + h + ' t' + j,
      r = e[key] = {};
    await u.seek(3);
    r.hit = await open(u, stage === 7 ? 'score' : 'attention', h === 5 && stage === 7 ? null : {
      layer: 1,
      limit: 64
    }, new RegExp('L1/[^ ]+/h=' + h + '/t=' + j + ' '));
    if (r.hit.missing) {
      t('DOM', key + ' hit', true, null);
      continue;
    }
    for (let step of ['open', 'seek', 'return', 'history']) {
      if (step !== 'open') await u.p.evaluate(() => requests.length = 0);
      if (step === 'seek') await u.seek(1);
      if (step === 'return') await u.seek(3);
      if (step === 'history') {
        await back(u);
        r.back = await snap(u);
        t("address", key + " back k", 3, r.back.k);
        t("address", key + " back list", true, await u.test("difference-panel").isVisible());
        await back(u, true);
      }
      await u.wait(350);
      let z = r[step] = await snap(u),
        k = step === 'seek' ? 1 : 3;
      check('k', z.k, k);
      const label = key + ' ' + step;
      t('address', label + ' owner', 'block/1/' + stage, z.owner);
      const expected = [];
      for (let i of [0, 1]) {
        const {
            r: ref,
            s
          } = refs[k][i],
          w = s.position + 1,
          ix = h * w + j,
          side = i ? 'B' : 'A';
        let value = j < w ? ref[stage][ix] : null;
        expected.push(value);
        if (j < w) {
          check('own forward', Math.abs(value - s.T(1, stage)[ix]) < .0002, true);
          e.control = true;
        }
        if (j < w) t("address", label + " ref " + side, [stage, ix, j], z[side]?.ref ? [z[side].ref.stage, z[side].ref.index, z[side].ref.t] : null);
        let req = z.requests.filter(a => a[0] === side && a[1] === w - 1 && a[3] === stage).at(-1);
        t('address', label + ' ' + side, j < w ? ix : 'N/A', req?.[4] ?? z[side]?.ref?.index ?? (j >= w ? 'N/A' : null));
        if (j < w) {
          t('numbers', label + ' ' + side, value, z[side]?.value, stage === 7 ? .0002 : 1e-6);
          t('numbers', label + ' capture ' + side, s.T(1, stage)[ix], z[side]?.value);
          if (step === 'open' || step === 'seek') t('address', label + ' sent ' + side, ix, req?.[4]);
        } else {
          t('address', label + ' unavailable ' + side, true, !z[side] && !req);
          t('DOM', label + ' missing ' + side, true, z.dom?.includes(side + ' N/A'));
        }
      }
      z.expected = expected;
      if (expected[1] != null) {
        t('address', label + ' trace', 'ready', z.status);
        t('numbers', label + ' delta', expected[1] - expected[0], z.A && z.B ? z.B.value - z.A.value : null, .0004);
      }
      if (step === 'history') t('address', label + ' restored', r.open.detail, z.detail);
      t('DOM', label + ' A', expected[0], z.result ? Number(z.result) : null, .0002);
      if (h === 5 || h === 7) {
        for (const i of [1, 2, 0]) {
          await u.p.locator('.gc-side-toggle button').nth(i).click();
          const view = await snap(u);
          check('side', view.side, ['A', 'B', 'Δ'][i]);
          t('DOM', label + ' ' + view.side + ' selected', i === 2 ? expected[1] - expected[0] : expected[i], view.result ? Number(view.result) : null, stage === 7 ? .0004 : 2e-6);
        }
      }
    }
    await back(u);
  }
});
