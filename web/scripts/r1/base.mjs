import fs from 'node:fs';
import { browser } from './browser.mjs';
import { generate, check } from '../gc43-contract.mjs';
export { capture, forward, wo, dot, tile, W, f } from './ref.mjs';
export { check };
export async function run(id, fn, web = true) {
  let u,
    rows = [],
    evidence = {},
    out = {
      id,
      rows,
      evidence
    };
  const test = (layer, key, expected, actual, tol = 0) => {
    let gap = actual == null || expected == null || [actual, expected].some(v => typeof v === 'number' && !Number.isFinite(v));
    let ok = tol ? Math.abs(actual - expected) <= tol : JSON.stringify(actual) === JSON.stringify(expected);
    rows.push({
      layer,
      key,
      expected,
      actual,
      tol,
      status: gap ? 'COVERAGE' : ok ? 'PASS' : 'RED'
    });
  };
  try {
    if (web) {
      u = await browser();
      u.p.setDefaultTimeout(16000);
      out.backend = await u.p.evaluate(() => h.backend);
    }
    await fn(u, test, evidence);
    if (u?.errors.length) throw Error(u.errors.join(' | '));
  } catch (e) {
    out.issue = {
      kind: e.name === 'TimeoutError' || e.code === 'COVERAGE' ? 'COVERAGE' : /browserType.launch|ERR_CONNECTION/.test(e.message) ? 'ENV' : 'TEST',
      message: e.stack.slice(0, 600)
    };
  } finally {
    await u?.b.close();
  }
  out.status = out.issue?.kind ?? (!evidence.control || !rows.length ? 'TEST' : rows.some(x => x.status === 'RED') ? 'RED' : rows.some(x => x.status === 'COVERAGE') ? 'COVERAGE' : 'PASS');
  if (process.env.OUT) fs.writeFileSync(process.env.OUT + id + '.json', JSON.stringify(out, null, 2), {
    flag: 'wx'
  });
  console.log(rows.filter(r => r.status !== 'PASS'));
  console.log(id, out.status, rows.length, out.issue);
  process.exitCode = out.status === 'RED' ? 1 : out.status === 'PASS' ? 0 : 2;
}
export async function start(u, k, opt = {}) {
  await u.test('mode-generate').click();
  await generate(u.p, opt);
  await u.p.waitForFunction(k => tl().K >= k, k);
  await u.pause();
  await u.seek(k);
}
export async function sut() {
  const es = (await import('../../node_modules/esbuild/lib/main.js')).default;
  const build = await es.build({
    stdin: {
      contents: ['operationTrace', 'operationTraceOps', 'differences', 'validateSnapshot', 'selectionAddress'].map(n => "export * from './src/inspection/" + n + ".ts'").join('\n'),
      resolveDir: process.cwd()
    },
    bundle: true,
    format: 'esm',
    write: false
  });
  return import('data:text/javascript;base64,' + Buffer.from(build.outputFiles[0].contents).toString('base64'));
}
