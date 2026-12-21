import assert from "node:assert/strict";
import test from "node:test";
import { componentActivationAt } from "./liveMeasures.ts";
import { GC_STAGE_BLOCK_OUTPUT } from "./stages.ts";

test("componentActivationAt reads stage-17 slice from snapshot", () => {
  const dim = 64;
  const values = new Float32Array(dim);
  values[37] = 1.25;
  const snap = {
    schemaVersion: 2,
    position: 3,
    floatCount: dim,
    values,
    descriptors: [
      { stage: GC_STAGE_BLOCK_OUTPUT, layer: 2, head: -1, offsetFloats: 0, rows: dim, cols: 1, rank: 1 },
    ],
    timingMs: 0,
  };
  const act = componentActivationAt(snap, null, 2, 37, "A", false);
  assert.equal(act.a, 1.25);
  assert.equal(act.display, 1.25);
});

test("componentActivationAt falls back to blockOutputs cache", () => {
  const blocks = new Float32Array(5 * 64);
  blocks[2 * 64 + 5] = -0.5;
  const act = componentActivationAt(null, null, 2, 5, "A", false, blocks, null);
  assert.equal(act.a, -0.5);
  assert.equal(act.display, -0.5);
});

test("component A, B and delta use the same stage and component without sensitivity", () => {
  const snapshot = (layer, dim, value) => {
    const values = new Float32Array(64); values[dim] = value;
    return { position: 4, values, descriptors: [{ stage: GC_STAGE_BLOCK_OUTPUT, layer, head: -1, offsetFloats: 0, rows: 64, cols: 1 }] };
  };
  for (const [layer, dim] of [[0, 0], [2, 37], [4, 63]]) {
    const a = snapshot(layer, dim, 0.125), b = snapshot(layer, dim, -0.375);
    assert.deepEqual(componentActivationAt(a, b, layer, dim, "diff", true), { a: 0.125, b: -0.375, display: -0.5 });
    assert.deepEqual(componentActivationAt(a, b, layer, dim, "B", true), { a: 0.125, b: -0.375, display: -0.375 });
    assert.deepEqual(componentActivationAt(a, null, layer, dim, "diff", false), { a: 0.125, b: null, display: null });
    assert.deepEqual(componentActivationAt(null, b, layer, dim, "B", false), { a: null, b: -0.375, display: -0.375 });
  }
});
