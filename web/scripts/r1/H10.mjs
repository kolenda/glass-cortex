import { run, start, forward, f, check } from './base.mjs';
function fd(ids) {
  let [a, b] = [.002, -.002].map(h => forward(ids, {
    l: 0,
    i: 42,
    h
  }).R[2][17][28]);
  return f(f(a - b) / f(.004));
}
await run('H10', async (u, t, e) => {
  const {
    p,
    test,
    button,
    wait
  } = u;
  async function state() {
    return p.evaluate(() => ({
      p: fr().A.snapshot.position,
      kind: fr().A.source.kind,
      ids: ['A', 'B'].map(s => Array.from(fr()[s].prefixIds)),
      ready: document.querySelector('[data-testid=sensitivity-inspector]')?.dataset.sensitivityReady,
      text: document.querySelector('[data-testid=sensitivity-inspector]')?.innerText,
      values: ['a', 'b'].map(s => window.__gcLast?.[s]?.sensitivity?.[6812] ?? null),
      available: window.__gcLast?.sensitivityReady,
      fd: h.fd,
      requests: h.posts.filter(x => x.type === 'computeFibers').length
    }));
  }
  async function compute() {
    const n = await p.evaluate(() => h.traffic.filter(v => v.type === 'sensitivityDone').length);
    await test('compute-sensitivity').click();
    await p.waitForFunction(n => h.traffic.filter(v => v.type === 'sensitivityDone').length > n, n, {
      timeout: 90000
    });
    await wait(300);
    return state();
  }
  for (let mode of ['different', 'equal', 'cancel', 'late']) {
    await u.load();
    await p.evaluate(() => {
      window.replies = [];
      const send = Worker.prototype.postMessage;
      Worker.prototype.postMessage = function (m, ...a) {
        if (m.type === 'computeFibers' && !this.listener) {
          this.listener = true;
          this.addEventListener('message', ({
            data: d
          }) => {
            if (d.type === 'sensitivityDone') replies.push([d.ok, d.error]);
          });
        }
        return send.call(this, m, ...a);
      };
    });
    await button('Explorer').click();
    await p.fill('#prompt-a', 'A');
    await p.fill('#prompt-b', 'A');
    await p.click('button.primary');
    await p.waitForFunction(() => window.__gcLast?.ok);
    await button('Fibers').click();
    await wait();
    let r = e[mode] = {
      before: await state()
    };
    check('compare p', r.before.p, 2);
    check('initial', r.before.ready, '0');
    check('initial requests', r.before.requests, 0);
    await start(u, mode === 'different' ? 1 : -9, {});
    await button('Fibers').click();
    await wait();
    r.gen = await state();
    check('p', r.gen.p, mode === 'different' ? 12 : 2);
    check('source', r.gen.kind, 'generate');
    check('different ids', r.gen.ids.every((x, i) => String(x) !== String(r.before.ids[i])), true);
    r.ref = r.gen.ids.map(fd);
    r.compare = r.before.ids.map(fd);
    if (mode === 'late') {
      const worker = p.workers().find(w => w.url().includes('inference')) ?? p.workers()[0];
      await worker.evaluate(() => {
        let post = self.postMessage.bind(self);
        self.postMessage = (m, ...a) => {
          if (m.type === 'sensitivityDone' && m.ok) {
            self.release = () => {
              self.postMessage = post;
              post(m, ...a);
            };
            return;
          }
          return post(m, ...a);
        };
      });
      await test('compute-sensitivity').click();
      await worker.evaluate(() => new Promise((resolve, reject) => {
        let n = 0;
        function poll() {
          if (self.release) return resolve();
          if (++n > 900) return reject(Error('no completed FD'));
          setTimeout(poll, 50);
        }
        poll();
      }));
      await test('mode-compare').click();
      await wait();
      await worker.evaluate(() => {
        self.release();
        return true;
      });
    } else if (mode === 'cancel') {
      await p.evaluate(() => {
        document.querySelector('[data-testid=compute-sensitivity]').click();
        document.querySelector('[aria-label=Play]').click();
      });
      await p.waitForFunction(() => h.traffic.some(x => x.type === 'sensitivityDone'));
      await u.pause();
      r.cancel = await p.evaluate(() => ({
        posts: h.posts.slice(-15).map(x => x.type),
        fd: h.fd,
        replies
      }));
      check("cancel reply", r.cancel.replies[0], [false, "cancelled"]);
      await test('mode-compare').click();
    } else {
      r.done = await compute();
      for (let i of [0, 1]) {
        check('FD control', Math.abs(r.done.fd[i] - r.ref[i]) < .003, true);
        t('numbers', mode + ' gen ' + i, r.ref[i], r.done.fd[i], .003);
      }
      e.control = true;
      await test('mode-compare').click();
    }
    await wait(850);
    await button('More').click();
    await u.label('Pick dimension').selectOption('28');
    await wait(350);
    r.back = await state();
    check('back', r.back.kind, 'compare');
    check('prefix', r.back.ids, r.before.ids);
    t('address', mode + ' requests', 1, r.back.requests);
    check('selected dimension', r.back.text.includes('Dim 28'), true);
    t('DOM', mode + ' visible incoming without request', false, r.back.text.includes('Incoming'));
    t('DOM', mode + ' readiness attribute', '0', r.back.ready);
    for (let i of [0, 1]) {
      t('address', mode + ' foreign S ' + i, false, r.back.values[i] !== r.before.values[i]);
      if (r.back.values[i] !== r.before.values[i]) t('numbers', mode + ' active S ' + i, r.compare[i], r.back.values[i], .003);
    }
    r.own = await compute();
    check('explicit request', r.own.requests, 2);
    check('ready after compute', r.own.ready, '1');
    for (let i of [0, 1]) t('numbers', mode + ' Compare S ' + i, r.compare[i], r.own.values[i], .003);
    t('DOM', mode + ' visible own FD', true, r.own.text.includes('Incoming'));
    for (let i of [0, 1]) t('numbers', mode + ' recompute ' + i, r.compare[i], r.own.fd?.[i], .003);
  }
});
