// H/sync extracted without its top-level scenarios or writes into H.
// Values are side markers, not model results. Descriptors follow the actual prefix.
import { createInspectionCoordinator } from "../../src/inspection/inspectionCoordinator.ts";
import { capture } from "./ref.mjs";
const ids = Array.from({
  length: 512
}, (_, i) => i);
const shapes = new Map();
export function harness() {
  let receive,
    publish,
    run = 5,
    k = 0,
    mode = "paused",
    now = 0;
  const timers = [],
    q = [],
    log = [];
  const timeline = {
    getSnapshot: () => ({
      runId: run,
      k,
      playback: mode,
      activeConfig: {
        sides: "AB"
      },
      sides: Object.fromEntries(["A", "B"].map(side => [side, {
        chips: ids.map(p => ({
          position: p,
          address: {
            runId: run,
            branchId: side,
            nodeId: side + p
          }
        }))
      }]))
    }),
    subscribeFrame(fn) {
      publish = fn;
      return () => {};
    }
  };
  const transport = {
    post(m) {
      log.push({
        at: now,
        out: structuredClone(m)
      });
      q.push(m);
    },
    subscribe(fn) {
      receive = fn;
      return () => {};
    },
    now: () => now,
    schedule(fn, ms) {
      const t = {
        fn,
        at: now + ms
      };
      timers.push(t);
      return () => {
        t.dead = true;
      };
    }
  };
  const c = createInspectionCoordinator({
    transport,
    timeline
  });
  c.setMode("generate");
  const state = () => c.store.getSnapshot();
  function flush(dt = 0) {
    now += dt;
    for (let i = 0; i < 20; i++) {
      const t = timers.find(item => !item.dead && item.at <= now);
      if (!t) return;
      t.dead = true;
      t.fn();
    }
    throw Error("clock did not drain");
  }
  function send(n, b = n, status = "ready", a = n) {
    k = n;
    const slot = (s, position, status) => ({
      position,
      status,
      address: {
        runId: run,
        nodeId: s + position,
        branchId: s
      }
    });
    publish({
      k,
      cursorVersion: n + 1,
      A: slot("A", a, status),
      B: slot("B", b, "ready")
    });
    flush();
  }
  function reply(m, patch = {}) {
    const {
        requestId,
        source,
        runId,
        type
      } = m,
      p = source.p;
    if (!shapes.has(p)) {
      const cap = capture(ids.slice(0, p + 1));
      shapes.set(p, {
        descriptors: cap.descriptors,
        floatCount: cap.values.length
      });
    }
    const shape = structuredClone(shapes.get(p));
    const values = new Float32Array(shape.floatCount);
    values[0] = p + (source.side === "B" ? 1000 : 0);
    const snapshot = {
      ...shape,
      values,
      position: p,
      sessionId: source.side === "A" ? 1 : 2,
      schemaVersion: 2
    };
    const message = {
      type,
      runId,
      source,
      requestId,
      ok: true,
      snapshot,
      session: {
        ids: ids.slice(0, p + 1),
        tokenLabels: []
      },
      revision: m.revision,
      operator: m.operator,
      trace: {
        resultRef: {
          layer: m.layer,
          stage: m.stage,
          index: m.outputIndex
        },
        resultValue: m.outputIndex
      },
      ...patch
    };
    log.push({
      at: now,
      in: requestId,
      ok: message.ok,
      source: structuredClone(message.source)
    });
    receive(message);
  }
  function settle() {
    for (let i = 0; i < 12; i++) {
      flush(34);
      if (!q.length) return;
      for (const m of q.splice(0).reverse()) reply(m);
    }
    throw Error("transport did not drain");
  }
  return {
    c,
    q,
    log,
    send,
    flush,
    reply,
    settle,
    state,
    mode: value => {
      mode = value;
    },
    run: id => {
      run = id;
    }
  };
}
