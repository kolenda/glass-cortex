import test from "node:test";
import assert from "node:assert/strict";
import { activationFieldsForComponent } from "./componentEncoding.ts";
import { GC_STAGE_BLOCK_OUTPUT } from "../inspection/stages.ts";

test("activationFields vary with block output and match diff semantics", () => {
  const a = new Float32Array(5 * 64);
  const b = new Float32Array(5 * 64);
  a[2 * 64 + 3] = 0.8;
  a[2 * 64 + 4] = -0.8;
  b[2 * 64 + 10] = 3;
  a[2 * 64 + 10] = 1;
  const pos = activationFieldsForComponent(2, 3, "A", false, null, null, a, b, 64);
  const neg = activationFieldsForComponent(2, 4, "A", false, null, null, a, b, 64);
  assert.equal(pos.intensity, neg.intensity);
  assert.ok(Math.abs(pos.activation - 0.8) < 1e-5);
  const diff = activationFieldsForComponent(2, 10, "diff", true, null, null, a, b, 64);
  assert.equal(diff.activation, 2);
});

test("activationFields missing for diff when delta unavailable", () => {
  const blocks = new Float32Array(5 * 64);
  blocks[2 * 64 + 1] = 1;
  const fields = activationFieldsForComponent(2, 1, "diff", false, null, null, blocks, blocks, 64);
  assert.equal(fields.missing, true);
  assert.equal(fields.intensity, undefined);
});

test("activationFields prefer snapshot stage 17 over block cache", () => {
  const dim = 64;
  const values = new Float32Array(dim);
  values[7] = -1.5;
  const snap = {
    schemaVersion: 2,
    position: 2,
    floatCount: dim,
    values,
    descriptors: [
      { stage: GC_STAGE_BLOCK_OUTPUT, layer: 1, head: -1, offsetFloats: 0, rows: dim, cols: 1, rank: 1 },
    ],
    timingMs: 0,
  };
  const blocks = new Float32Array(5 * 64);
  blocks[1 * 64 + 7] = 999;
  const fields = activationFieldsForComponent(1, 7, "A", false, snap, null, blocks, null, 64);
  assert.equal(fields.activation, -1.5);
});