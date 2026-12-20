import { run, start, wo, capture, check } from './base.mjs';
import { setup, open, snap } from './ui.mjs';
import { harness } from './transport.mjs';
import { createTimelineController } from '../../src/generation/timelineController.ts';
import { installDraw, readDraw } from './strip.mjs';
import * as op from '../gc43-draw.mjs';
function timeline() {
  let receive,
    frame,
    q = [];
  let c = createTimelineController({
    post: m => q.push(m),
    subscribe: f => {
      receive = f;
      return () => {};
    },
    now: () => 0,
    schedule: () => () => {}
  }, {
    vocabSize: 512
  });
  c.subscribeFrame(f => frame = f);
  c.dispatch({
    type: 'editDraft',
    patch: {
      promptA: 'a',
      promptB: 'b',
      sides: 'AB',
      temperature: 0,
      topK: 0,
      topP: 1,
      seedHex: '1',
      maxNewTokens: 10
    }
  });
  c.dispatch({
    type: 'generate'
  });
  let runId = q[0].runId;
  for (let side of ['A', 'B']) {
    const n = side === 'A' ? 3 : 5,
      nodeIds = Array.from({
        length: n
      }, (_, i) => side + i);
    receive({
      type: 'genAck',
      command: 'genStart',
      runId,
      requestId: q.at(-1).requestId,
      revision: 0,
      mode: 'paused',
      branch: {
        side,
        branchId: side,
        tipId: nodeIds.at(-1),
        nodeIds,
        tokenIds: nodeIds.map((_, i) => i + 1),
        labels: nodeIds,
        promptLength: 1,
        tokenCount: n,
        rngAfterHex: '01',
        termination: side === 'A' ? {
          reason: 'eos',
          atNodeId: 'A2'
        } : null
      }
    });
  }
  c.dispatch({
    type: 'pause'
  });
  let frames = [];
  for (let k of [0, 1, 2, 3, 4, 1]) {
    c.dispatch({
      type: 'beginScrub'
    });
    c.dispatch({
      type: 'updateScrub',
      k
    });
    c.dispatch({
      type: 'endScrub'
    });
    check('seek', frame.k, k);
    frames.push(structuredClone(frame));
  }
  c.dispose();
  return frames;
}
function sync(t, e) {
  const h = harness();
  e.eos = [];
  for (let n of [0, 1, 2, 3, 4, 1]) {
    h.send(n, n, n >= 2 ? 'ended' : 'ready', Math.min(n, 2));
    h.settle();
    let d = h.state().displayed;
    check('position', d.A.source.p, Math.min(n, 2));
    check('B', d.B.source.p, n);
    e.eos.push({
      n,
      end: d.target.A.endStep,
      parent: d.parentA.status,
      p: d.parentA.source?.p,
      b: d.parentB.source?.p
    });
    if (n === 0) {
      check('BOS', d.parentA.status, 'missing');
      t('address', 'BOS parents', ['missing', 'missing'], [d.parentA.status, d.parentB.status]);
    }
    if (n >= 2) t('address', 'A end ' + n, 2, d.target.A.endStep);
    if (n > 2) t('address', 'A parent still ready after EOS ' + n, false, d.parentA.status === 'ready');
    if (n) t('address', 'B parent ' + n, n - 1, d.parentB.source?.p);
  }
  e.control = true;
  h.c.dispose();
  const g = harness();
  g.mode('playing');
  g.c.setTemporalWanted(true);
  g.send(6);
  g.settle();
  t('address', 'Play only current A/B', [6, 6], g.log.filter(z => z.out).map(z => z.out.source.p));
  t('address', 'uncached parent', 'missing', g.state().displayed.parentA.status);
  g.send(7);
  g.send(8);
  t('address', 'held', 'held', g.state().displayed.A.status);
  g.c.dispose();
  e.timeline = timeline();
  t('address', 'before EOS after rewind', 'ready', e.timeline.at(-1).A.status);
}
await run('H15', async (u, t, e) => {
  sync(t, e);
  await start(u, 3);
  await u.seek(2);
  await u.seek(3);
  await u.button('Explorer').click();
  await u.lod(3);
  const {
    p,
    test,
    wait
  } = u;
  await installDraw(p);
  const ids = await p.evaluate(() => ['A', 'B'].map(s => tl().sides[s].chips.slice(0, 15).map(c => c.tokenId)));
  const refs = ids.map(v => [wo(capture(v)), wo(capture(v.slice(0, -1)))]);
  const meta = () => p.evaluate(() => ({
    k: tl().k,
    parents: ['A', 'B'].map(s => [fr()['parent' + s].status, fr()['parent' + s].source?.nodeId, tl().sides[s].chips[13].address.nodeId]),
    dt: cv.dataset.gcTemporalLabel,
    side: document.querySelector('.gc-side-toggle .active')?.innerText,
    overlay: document.querySelector('[data-testid=overlay-temporal]').getAttribute('aria-checked')
  }));
  for (let i of [0, 1]) {
    let side = i ? 'B' : 'A';
    await p.locator('.gc-side-toggle button').nth(i).click();
    await wait();
    let r = e[side] = {
      plain: await readDraw(p)
    };
    await test('overlay-temporal').click();
    await wait(850);
    r.temporal = await readDraw(p);
    r.meta = await meta();
    check('overlay', r.meta.overlay, 'true');
    check('side', r.meta.side, side);
    let [a, b] = refs[i];
    r.x = a.x[3];
    r.dx = a.x[3] - b.x[3];
    r.dy = a.y - b.y;
    let [status, node, parent] = r.meta.parents[i];
    t('address', side + ' parent', ['ready', parent], [status, node]);
    const hot = [248, 250, 252].map(v => ((v / 255 + .055) / 1.055) ** 2.4);
    const rgb = op.termColor(r.x).map((v, i) => v + .35 * (hot[i] - 1));
    const distance = (a, b) => Math.max(...b.map((v, i) => Math.abs(a[i] - v)));
    for (const [axis, delta] of [['x', r.dx], ['y', r.dy]]) {
      const expected = (delta < 0 ? [251, 191, 36] : [45, 212, 191]).map(v => ((v / 255 + .055) / 1.055) ** 2.4);
      const actual = r.temporal.outlines?.[axis];
      t('GPU', side + ' outline ' + axis, 0, actual && distance(actual, expected), 1e-5);
    }
    check('projected instance', r.temporal.xy, r.plain.xy);
    check('selected strip', r.plain.count, 64);
    t('GPU', side + ' isolated control', 0, distance(r.plain.isolated, rgb.map(v => 255 * v)), 2);
    t('GPU', side + ' reference RGB', 0, distance(r.plain.rgb, rgb), 1e-5);
    for (let field of ['rgb', 'visible', 'isolated']) t('GPU', side + ' unchanged ' + field, 0, distance(r.temporal[field], r.plain[field]), field === 'rgb' ? 1e-5 : 2);
    await test('overlay-none').click();
    await wait();
    r.restored = await readDraw(p);
    t('GPU', side + ' recovery', 0, distance(r.restored.rgb, r.plain.rgb), 1e-5);
  }
  await p.locator('.gc-side-toggle button').nth(2).click();
  await wait();
  e.delta = await meta();
  if (await test('overlay-temporal').isEnabled()) await test('overlay-temporal').click();
  await wait();
  e.combined = await meta();
  t('DOM', 'no simultaneous delta', false, e.combined.side === 'Δ' && e.combined.overlay === 'true');
  await test('overlay-none').click();
  await p.locator('.gc-side-toggle button').first().click();
  await u.lod(4);
  await test('overlay-temporal').click();
  await wait();
  for (let i of [0, 1]) {
    await p.locator('.gc-side-toggle button').nth(i).click();
    await wait();
    let s = i ? 'B' : 'A';
    e[s].operation = await meta();
    t('numbers', s + ' temporal label', e[s].dy.toFixed(3), e[s].operation.dt);
  }
  await u.load();
  await start(u, 3);
  await u.seek(2);
  await u.seek(3);
  await setup(u);
  e.edge = await open(u, 'attention', {
    layer: 1,
    limit: 120
  }, /L1\/P\/h=0\/t=14 /);
  if (e.edge.missing) {
    t('address', 'edge hit', true, null);
    return;
  }
  await test('overlay-temporal').click();
  await wait();
  e.noT = {
    snap: await snap(u),
    meta: await meta(),
    positions: await p.evaluate(() => [fr().A.snapshot.position, fr().parentA.snapshot?.position])
  };
  check('edge position', e.noT.positions, [14, 13]);
  check('t', e.noT.snap.A.ref.t, 14);
  t('address', 'no t14 in parent, no numeric label', false, Number.isFinite(parseFloat(e.noT.meta.dt)));
  await u.seek(-11);
  await wait();
  e.bos = await p.evaluate(() => [fr().A.snapshot.position, fr().parentA.status, fr().parentB.status, cv.dataset.gcTemporalLabel ?? null]);
  t('address', 'UI BOS', [0, 'missing', 'missing', null], e.bos);
});
