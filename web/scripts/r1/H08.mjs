import { harness } from './transport.mjs';
import { run, capture, check, sut } from './base.mjs';
await run('H08', async (_, t, e) => {
  const {
    validateSnapshot
  } = await sut();
  for (let key of ['control', 'side', 'branchId', 'nodeId', 'model', 'schemaVersion', 'runId', 'kind', 'p', 'overlap', 'stage99', 'duplicate', 'shape', 'envelopeRun', 'requestId', 'type', 'operation']) {
    const h = harness(),
      seen = [];
    const stop = h.c.store.subscribe(() => {
      let d = h.state().displayed;
      if (d) seen.push([d.target.k, d.A.snapshot?.values[0], d.detail?.traceA?.resultValue]);
    });
    try {
      h.send(2);
      h.flush(34);
      if (key === 'operation') {
        h.settle();
        h.c.setDetail({
          layer: 2,
          stage: 10,
          outputIndex: 28,
          lod: 4
        });
        h.flush(34);
      }
      const q = h.q.splice(0),
        a = q.find(m => m.source.side === 'A'),
        b = q.find(m => m.source.side === 'B');
      check('requests', q.length, 2);
      check('source', a.source.p, 2);
      const cap = capture([0, 1, 2]),
        {
          values,
          descriptors,
          position,
          schemaVersion
        } = cap;
      const snapshot = {
        values,
        descriptors,
        position,
        schemaVersion,
        floatCount: values.length,
        sessionId: 1
      };
      const patch = {
        snapshot
      };
      if (key !== 'control') values[0] = 997;
      const changes = {
        side: 'B',
        branchId: 'B',
        nodeId: 'B2',
        model: 'other',
        schemaVersion: 99,
        runId: 73,
        kind: 'compare',
        p: 1
      };
      if (key in changes) patch.source = {
        ...a.source,
        [key]: changes[key]
      };
      if (key === 'overlap') descriptors[1].offsetFloats = 0;
      if (key === 'stage99') descriptors[1].stage = 99;
      if (key === 'duplicate') descriptors[1].stage = descriptors[0].stage;
      if (key === 'shape') descriptors[1].rows = 99;
      if (key === 'envelopeRun') patch.runId = 73;
      if (key === 'requestId') patch.requestId = 999999;
      if (key === 'type') patch.type = 'inspectOperation';
      if (key === 'operation') patch.trace = {
        resultRef: {
          layer: 2,
          stage: 10,
          index: 29
        },
        resultValue: 997
      };
      const valid = validateSnapshot(snapshot);
      h.reply(b);
      h.reply(a, patch);
      h.flush(100);
      const r = e[key] = {
        sent: h.log.find(x => x.out?.requestId === a.requestId).out,
        reply: h.log.at(-1),
        valid,
        seen: structuredClone(seen),
        error: h.state().error,
        pending: h.state().pending,
        rejected: h.c.getStats().rejected
      };
      if (key === 'control') {
        check('positive', seen.some(v => v[1] === values[0]) && valid.ok, true);
        e.control = true;
        continue;
      }
      if (['overlap', 'stage99', 'duplicate', 'shape'].includes(key)) t('address', key + ' validator', false, valid.ok);
      t('address', key + ' published', false, seen.some(row => row.includes(997)));
      if (key === 'requestId') h.reply(a);
      t('address', key + ' signalled', true, !!r.error || r.rejected > 0);
      t('address', key + ' drained', false, h.state().pending);
      h.send(3);
      h.settle();
      r.next = h.state().displayed?.target.k ?? 'no publication';
      t('address', key + ' next', 3, r.next);
    } finally {
      stop();
      h.c.dispose();
    }
  }
}, false);
