import { test } from "node:test";
import assert from "node:assert/strict";
import { rankingFromLogits } from "./ranking.ts";
import {
  buildDistributionField,
  deltaProbSum,
  DIST_HEIGHT,
  formatDistValue,
  probabilitySum,
  sharedLogitAbsMax,
  topKMass,
  vocabBasePosition,
  visualDisplacement,
} from "./distributionField.ts";
import { vocabGridCell } from "./vocabularyGridLayout.ts";

test("stable 32×16 base coordinates match Vocabulary", () => {
  assert.deepEqual(vocabGridCell(269), { col: 13, row: 8 });
  const [x, y, z] = vocabBasePosition(269);
  assert.equal(z, 0);
  assert.equal(vocabBasePosition(0)[0] < vocabBasePosition(31)[0], true);
});

test("logits share A/B scale and preserve sign", () => {
  const za = Float64Array.from({ length: 512 }, (_, i) => (i === 269 ? 13.100795 : i === 1 ? 4 : -2));
  const zb = Float64Array.from({ length: 512 }, (_, i) => (i === 269 ? 13.454704 : i === 1 ? -5 : -2));
  const a = rankingFromLogits(za);
  const b = rankingFromLogits(zb);
  const fieldA = buildDistributionField("logit", "A", a, b, true, 5);
  const fieldB = buildDistributionField("logit", "B", a, b, true, 5);
  assert.equal(fieldA.scaleM, fieldB.scaleM);
  assert.equal(fieldA.scaleM, sharedLogitAbsMax(a, b));
  assert.ok(fieldA.heights[269] > 0);
  assert.ok(fieldB.heights[1] < 0);
  assert.ok(Math.abs(fieldA.values[269] - 13.100795) < 1e-9);
  assert.ok(Math.abs(fieldA.heights[269] - (13.100795 / fieldA.scaleM) * DIST_HEIGHT) < 1e-6);
});

test("softmax is nonnegative linear in P and sums to 1", () => {
  const z = Float64Array.from({ length: 512 }, (_, i) => (i === 269 ? 8 : i === 400 ? 7 : 0));
  const a = rankingFromLogits(z);
  assert.ok(Math.abs(probabilitySum(a.dist.probs) - 1) < 1e-12);
  const field = buildDistributionField("softmax", "A", a, a, true, 5);
  assert.equal(field.signed, false);
  for (let i = 0; i < 512; i++) assert.ok(field.heights[i] >= 0);
  assert.equal(field.argmax, a.order[0]);
  assert.ok(field.values[269] > field.values[400]);
});

test("delta P is percentage points and sums near 0", () => {
  const za = Float64Array.from({ length: 512 }, (_, i) => (i === 269 ? 4 : 0));
  const zb = Float64Array.from({ length: 512 }, (_, i) => (i === 269 ? 5 : 0));
  const a = rankingFromLogits(za);
  const b = rankingFromLogits(zb);
  assert.ok(Math.abs(deltaProbSum(a, b)) < 2e-12);
  const field = buildDistributionField("softmax", "diff", a, b, true, 5);
  const dPp = (b.dist.probs[269] - a.dist.probs[269]) * 100;
  assert.ok(Math.abs(field.values[269] - dPp) < 1e-9);
  assert.ok(field.heights[269] > 0);
  assert.equal(formatDistValue("pp", 3.352597), "+3.353 pp");
  assert.equal(formatDistValue("percent", 20.82687), "20.83%");
  assert.equal(formatDistValue("logit", 13.100795), "+13.101");
});

test("prediction reuses softmax geometry and scale", () => {
  const z = Float64Array.from({ length: 512 }, (_, i) => (i === 269 ? 8 : i === 1 ? -3 : 0));
  const a = rankingFromLogits(z);
  const soft = buildDistributionField("softmax", "A", a, a, true, 5);
  const pred = buildDistributionField("prediction", "A", a, a, true, 5);
  assert.deepEqual([...soft.heights], [...pred.heights]);
  assert.equal(soft.scaleM, pred.scaleM);
  assert.equal(pred.argmax, a.order[0]);
});

test("512 unique base cells stay on the plane", () => {
  const seen = new Set();
  for (let id = 0; id < 512; id++) {
    const [x, y, z] = vocabBasePosition(id);
    assert.equal(z, 0);
    const key = `${x.toFixed(6)},${y.toFixed(6)}`;
    assert.equal(seen.has(key), false);
    seen.add(key);
  }
  assert.equal(seen.size, 512);
});

test("sqrt is visual only and logits stay linear", () => {
  const za = Float64Array.from({ length: 512 }, (_, i) => (i === 269 ? 8 : i === 1 ? 4 : 0));
  const zb = Float64Array.from({ length: 512 }, (_, i) => (i === 269 ? 9 : i === 1 ? 3 : 0));
  const a = rankingFromLogits(za);
  const b = rankingFromLogits(zb);
  const lin = buildDistributionField("softmax", "A", a, b, true, 5, "linear");
  const sq = buildDistributionField("softmax", "A", a, b, true, 5, "sqrt");
  assert.equal(lin.values[269], sq.values[269]);
  assert.equal(lin.values[1], sq.values[1]);
  assert.deepEqual(lin.topIds, sq.topIds);
  assert.ok(Math.abs(sq.heights[1] - visualDisplacement(sq.values[1], sq.scaleM, false, "sqrt")) < 1e-6);
  assert.ok(Math.abs(sq.heights[1]) > Math.abs(lin.heights[1]));
  const logitLin = buildDistributionField("logit", "A", a, b, true, 5, "linear");
  const logitSq = buildDistributionField("logit", "A", a, b, true, 5, "sqrt");
  assert.deepEqual([...logitLin.heights], [...logitSq.heights]);
  const dLin = buildDistributionField("softmax", "diff", a, b, true, 5, "linear");
  const dSq = buildDistributionField("softmax", "diff", a, b, true, 5, "sqrt");
  assert.equal(dLin.values[269], dSq.values[269]);
  assert.ok(dSq.heights[269] > 0);
});

test("Top-K mass is not renormalized", () => {
  const z = Float64Array.from({ length: 512 }, (_, i) => (i < 5 ? 8 - i : 0));
  const a = rankingFromLogits(z);
  const mass5 = topKMass(a, 5);
  assert.ok(mass5 < 1);
  assert.ok(mass5 + 1e-12 >= a.order.slice(0, 5).reduce((s, id) => s + a.dist.probs[id], 0));
  const field = buildDistributionField("prediction", "A", a, a, true, 5, "linear");
  assert.equal(field.topMass, mass5);
  assert.ok(Math.abs(field.topMass + field.restMass - 1) < 1e-12);
});

test("delta without both sides is disabled", () => {
  const a = rankingFromLogits(Float64Array.from({ length: 512 }, () => 0));
  const field = buildDistributionField("softmax", "diff", a, null, false, 5);
  assert.match(field.unavailable ?? "", /Delta/);
  assert.equal(field.heights[269], 0);
});
