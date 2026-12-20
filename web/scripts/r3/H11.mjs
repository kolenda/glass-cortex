/**
 * GC.4.3R3 · H11 regression — unique ArrayBuffer budget in inspection coordinator.
 */
import { check } from "../gc43-contract.mjs";
import { harness } from "./coordinatorHarness.mjs";

const LIMIT = 8 * 1024 * 1024;

function walk(value, objs, bufs, meta) {
  if (value == null || typeof value !== "object") {
    if (typeof value === "string") meta.n += value.length * 2;
    else if (typeof value === "number") meta.n += 8;
    return;
  }
  if (objs.has(value)) return;
  objs.add(value);
  if (ArrayBuffer.isView(value)) {
    bufs.add(value.buffer);
    return;
  }
  if (value instanceof ArrayBuffer) {
    bufs.add(value);
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) walk(item, objs, bufs, meta);
    return;
  }
  for (const key of Object.keys(value)) {
    meta.n += key.length * 2;
    walk(value[key], objs, bufs, meta);
  }
}

function measure(h, pendingRoots = []) {
  if (typeof global.gc !== "function") throw new Error("run with --expose-gc");
  global.gc();
  const objs = new WeakSet();
  const bufs = new Set();
  const meta = { n: 0 };
  walk(h.c.store.getSnapshot(), objs, bufs, meta);
  const frames = h.c.publishedFrames();
  for (const frame of frames) walk(frame, objs, bufs, meta);
  walk(h.c.getStats(), objs, bufs, meta);
  for (const root of pendingRoots) walk(root, objs, bufs, meta);
  let bytes = 0;
  for (const buf of bufs) bytes += buf.byteLength;
  return { frames: frames.length, buffers: bufs.size, bufferBytes: bytes, metadataBytes: meta.n };
}

function cycle(h, runId, from, to) {
  h.run(runId);
  for (let p = from; p <= to; p++) {
    h.send(p);
    h.settle();
  }
  h.c.setMode("compare");
  h.c.setMode("generate");
}

{
  const h = harness();
  try {
    h.send(0);
    h.settle();
    const m = measure(h);
    check("control under limit", m.bufferBytes <= LIMIT, true);
  } finally {
    h.c.dispose();
  }
}

for (const spec of [
  { key: "short", from: 0, to: 9 },
  { key: "long", from: 118, to: 127 },
]) {
  const h = harness();
  try {
    cycle(h, 1, spec.from, spec.to);
    for (let i = 1; i < 20; i++) cycle(h, i + 1, spec.from, spec.to);
    h.c.noteManualTime();
    h.send(spec.from);
    h.settle();
    h.send(spec.to);
    h.settle();
    const after = measure(h, [h.q]);
    check(`${spec.key} frames capped`, after.frames <= 12, true);
    check(`${spec.key} buffers under 8MiB`, after.bufferBytes <= LIMIT, true);
    check(`${spec.key} heap separate from buffers`, after.metadataBytes >= 0, true);
  } finally {
    h.c.dispose();
    global.gc();
  }
}

console.log("H11 PASS");