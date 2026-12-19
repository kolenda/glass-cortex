import test from "node:test";
import assert from "node:assert/strict";
import { contributionRibbons, contributionScale } from "./contributionRibbons.ts";

test("contribution ribbons keep sign, zero, and monotonic brightness", () => {
  const values = [0, 0.5, -1, 0.25];
  const { fibers, scale } = contributionRibbons({
    xInput: -1,
    xWeight: 0,
    xProduct: 1,
    ys: [3, 2, 1, 0],
    z: 0,
    values,
    selected: 2,
  });
  assert.equal(scale, 1);
  assert.equal(fibers.length, 8);
  const byTerm = (i) => fibers.filter((f) => f.edge.sourceDim === i);
  assert.equal(byTerm(0)[0].visual, 0);
  assert.equal(byTerm(0)[0].sign, 0);
  assert.equal(byTerm(0)[0].role, "normal");
  assert.ok(byTerm(2)[0].visual > byTerm(1)[0].visual);
  assert.equal(byTerm(2)[0].sign, -1);
  assert.equal(byTerm(1)[0].sign, 1);
  assert.ok(byTerm(1)[0].visual > byTerm(3)[0].visual);
  assert.equal(byTerm(2)[0].start[0], -1);
  assert.equal(byTerm(2)[0].end[0], 1);
  assert.equal(byTerm(2)[1].start[0], 0);
});

test("delta mode uses the supplied delta values, not a second scale", () => {
  const delta = [0.2, -0.4];
  const { fibers, scale } = contributionRibbons({
    xInput: 0,
    xWeight: 1,
    xProduct: 2,
    ys: [0, 1],
    z: 0,
    values: delta,
    selected: null,
  });
  assert.equal(scale, 0.4);
  assert.equal(fibers[2].sign, -1);
  assert.equal(fibers[2].visual, 1);
  assert.equal(contributionScale([0, 0]), 1e-8);
});
