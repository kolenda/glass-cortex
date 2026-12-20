export async function setup(u) {
  await u.button('Explorer').click();
  await u.p.evaluate(() => {
    window.requests = [];
    const send = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (m, ...args) {
      if (m.type === 'inspectOperation') requests.push([m.side, m.position, m.layer, m.stage, m.outputIndex, m.requestId]);
      if (m.type === 'analyzeDifferences' && window.scope) m = {
        ...m,
        ...window.scope
      };
      return send.call(this, m, ...args);
    };
  });
  await u.test('open-differences').click();
  await u.wait(450);
}
export async function open(u, metric, scope, pattern) {
  const {
    p,
    test,
    wait
  } = u;
  await p.evaluate(s => {
    window.scope = s;
    requests.length = 0;
  }, scope);
  await u.label('Difference metric').selectOption(metric);
  await u.button('Update').click();
  await p.waitForFunction(() => /hits/.test(document.querySelector('[data-testid=difference-panel] .gc-inspector-meta')?.innerText));
  await wait(300);
  const labels = await test('diff-hit').evaluateAll(es => es.map(e => [e.title, e.innerText]));
  const i = labels.findIndex(([title, text]) => pattern.test(title + ' ' + text));
  if (i < 0) return {
    missing: true,
    first: labels.slice(0, 2)
  };
  await test('diff-hit').nth(i).click();
  await wait(700);
  return labels[i];
}
export async function snap(u) {
  return u.p.evaluate(() => {
    let d = fr(),
      tr = s => {
        let a = d.detail['trace' + s];
        return a && {
          ref: a.resultRef,
          value: a.resultValue,
          x: a.series?.x?.[3],
          w: a.series?.w?.[3],
          c: a.terms?.[3]
        };
      };
    return {
      k: d.target.k,
      owner: window.__gcNode,
      detail: window.__gcExplorerDetail,
      status: d.detail.status,
      reason: d.detail.reason,
      A: tr('A'),
      B: tr('B'),
      requests: requests.slice(),
      dom: document.querySelector('[data-testid=address]')?.innerText,
      result: document.querySelector('[data-testid=nav-result]')?.innerText,
      side: document.querySelector('.gc-side-toggle .active')?.innerText
    };
  });
}
export async function back(u, forward = false) {
  await u.p.locator(forward ? 'button[title="Next view"]' : 'button[title="Previous view"]').click();
  await u.wait(500);
}
