import test from "node:test";
import assert from "node:assert/strict";
import { attentionRowsFromSnapshots } from "./attentionRowModel.ts";

function snap(position, cols, fill) {
  const values = new Float32Array(8 * cols);
  for (let h = 0; h < 8; h++) {
    for (let t = 0; t < cols; t++) values[h * cols + t] = fill(h, t);
  }
  return {
    sessionId: 1,
    position,
    schemaVersion: 2,
    floatCount: values.length,
    values,
    descriptors: [{ stage: 8, layer: 4, head: -1, offsetFloats: 0, rows: 8, cols, rank: 2 }],
    timingMs: 0,
  };
}

test("attention rows use independent strides and mask future t", () => {
  const a = snap(2, 3, (h, t) => (h === 7 ? 0.2 + t * 0.01 : 0.1));
  const b = snap(4, 5, (h, t) => (h === 7 ? 0.4 + t * 0.01 : 0.3));
  const rows = attentionRowsFromSnapshots(a, b, 2, 4, 4, 7);
  assert.equal(rows.length, 5);
  assert.equal(rows[2].probA, Math.fround(0.22));
  assert.equal(rows[2].probB, Math.fround(0.42));
  assert.ok(Math.abs(rows[2].deltaPp - (0.42 - 0.22) * 100) < 1e-4);
  assert.equal(rows[4].probA, null);
  assert.equal(rows[4].probB, Math.fround(0.44));
  assert.equal(rows[4].deltaPp, null);
});

test("missing side stays N/A without inventing B", () => {
  const a = snap(1, 2, () => 0.5);
  const rows = attentionRowsFromSnapshots(a, null, 1, 0, 4, 0);
  assert.equal(rows[0].probA, 0.5);
  assert.equal(rows[0].probB, null);
  assert.equal(rows[0].deltaPp, null);
});
