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
  // Pause on the acknowledged round, before the next timer can issue a step.
  // The target is armed per run and cleared immediately after the click.
  await p.addInitScript(() => {
    window.__gcR1PauseAt = 2;
    const post = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (message, ...transfer) {
      if (!this.__gcR1PauseListener) {
        this.__gcR1PauseListener = true;
        this.addEventListener('message', event => {
          const m = event.data;
          if (m?.type !== 'genAck' || m.command !== 'genStep') return;
          const state = window.__gcTimeline?.getSnapshot();
          if (state?.K !== window.__gcR1PauseAt || state.stepInFlight || state.playback !== 'playing') return;
          const pause = document.querySelector('[aria-label="Pause"]');
          if (!pause) return;
          window.__gcR1PauseAt = null;
          pause.click();
        });
      }
      return post.call(this, message, ...transfer);
    };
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
    if (mode === 'temporal') {
      const readyParents = () => {
        const frame = fr();
        return frame?.target.k === 1 && frame.A.status === 'ready' && frame.B.status === 'ready' &&
          frame.parentA.status === 'ready' && frame.parentB.status === 'ready';
      };
      await p.waitForFunction(readyParents);
      const before = await count();
      await u.test('overlay-none').click();
      await u.test('overlay-temporal').click();
      await p.waitForFunction(readyParents);
      const after = await count();
      check('warm snapshot inspection adds no forwards', after, before);
      e.warm = { before, after };
    }
    const begin = await count();
    check('native counter live', begin > 0, true);
    await u.label('Tokens per second').selectOption('1');
    await p.evaluate(() => { window.__gcR1PauseAt = 4; });
    await u.label('Play').click();
    await p.waitForFunction(mode => {
      const timeline = tl(), frame = fr();
      return timeline.playback === 'paused' && !timeline.stepInFlight &&
        timeline.k === 4 && timeline.K === 4 && frame?.target.k === 4 &&
        frame.A.status === 'ready' && frame.B.status === 'ready' &&
        (mode !== 'temporal' || (frame.parentA.status === 'ready' && frame.parentB.status === 'ready'));
    }, mode);
    const end = await count();
    const k = await p.evaluate(() => [tl().k, tl().K, fr().target.k]);
    check('same play window', k, [4, 4, 4]);
    e[mode] = {
      begin,
      end,
      k,
      delta: end - begin
    };
  }
  console.log('forward windows', JSON.stringify({ none: e.none, temporal: e.temporal, warm: e.warm }));
  check('positive native forwards', e.none.delta > 0, true);
  e.control = true;
  t('numbers', 'no additional WASM forward', e.none.delta, e.temporal.delta);
});
