import test from "node:test";
import assert from "node:assert/strict";
import { contributionRibbons, contributionScale } from "./contributionRibbons.ts";
import { scaleIntensity } from "../inspection/scaleMap.ts";
import { STORIES260K_SCALES_V1 } from "../inspection/scaleProfile.ts";

test("contribution ribbons keep sign, zero, and monotonic brightness", () => {
  const values = [0, 0.02, -0.04, 0.01];
  const M = STORIES260K_SCALES_V1.contrib;
  const { fibers, scale } = contributionRibbons({
    xInput: -1,
    xWeight: 0,
    xProduct: 1,
    ys: [3, 2, 1, 0],
    z: 0,
    values,
    selected: 2,
    M,
  });
  assert.equal(scale, M);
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
  assert.equal(byTerm(1)[0].visual, scaleIntensity(0.02, M));
});

test("delta mode uses the supplied delta values on the frozen contrib M", () => {
  const delta = [0.02, -0.04];
  const M = STORIES260K_SCALES_V1.contrib;
  const { fibers, scale } = contributionRibbons({
    xInput: 0,
    xWeight: 1,
    xProduct: 2,
    ys: [0, 1],
    z: 0,
    values: delta,
    selected: null,
    M,
  });
  assert.equal(scale, M);
  assert.equal(fibers[2].sign, -1);
  assert.equal(fibers[2].visual, scaleIntensity(-0.04, M));
  assert.equal(contributionScale([0, 0], M), M);
});
