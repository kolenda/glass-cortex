import { run, start, check } from './base.mjs';
await run('forwards', async (u, t, e) => {
  const {
    p
  } = u;
  await p.route('**/inference.worker.ts*', async route => {
    const response = await route.fetch();
    const body = (await response.text()).replace('mod = await loadModule();', 'mod = await loadModule(); self.count = () => mod.forwardCount();');
    await route.fulfill({
      response,
      body
    });
  });
  for (const mode of ['none', 'temporal']) {
    await u.load();
    await start(u, 2);
    await u.button('Explorer').click();
    await u.seek(1);
    await u.test('overlay-' + mode).click();
    await u.wait();
    const worker = p.workers().find(w => w.url().includes('inference'));
    const count = () => worker.evaluate(() => self.count());
    check('overlay active', await u.test('overlay-' + mode).getAttribute('aria-checked'), 'true');
    check('same start', await p.evaluate(() => [tl().k, tl().K, fr().target.k]), [1, 2, 1]);
    const begin = await count();
    check('native counter live', begin > 0, true);
    await u.label('Tokens per second').selectOption('1');
    await u.label('Play').click();
    await p.waitForFunction(() => fr()?.target.k === 4 && tl().playback === 'playing');
    const end = await count();
    const k = await p.evaluate(() => [tl().k, tl().K, fr().target.k]);
    await u.pause();
    check('same play window', k, [4, 4, 4]);
    e[mode] = {
      begin,
      end,
      k,
      delta: end - begin
    };
  }
  check('positive native forwards', e.none.delta > 0, true);
  e.control = true;
  t('numbers', 'no additional WASM forward', e.none.delta, e.temporal.delta);
});
