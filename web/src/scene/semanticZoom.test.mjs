import test from "node:test";
import assert from "node:assert/strict";
import {
  enterThreshold,
  reversedDuringTransition,
  shouldEnter,
  shouldEnterOperation,
  shouldExit,
  wheelDyPx,
  zoomK,
} from "./semanticZoom.ts";

test("wheel deltas and zoom direction", () => {
  assert.equal(wheelDyPx(2, 1, 768), 32);
  assert.equal(wheelDyPx(1, 2, 800), 800);
  assert.ok(zoomK(-100) < 1);
  assert.ok(zoomK(100) > 1);
  assert.ok(Math.abs(zoomK(0) - 1) < 1e-9);
});

test("semantic thresholds step in and out without skipping", () => {
  assert.equal(enterThreshold(0), 0.26);
  assert.equal(enterThreshold(1), 0.54);
  assert.equal(enterThreshold(2), 0.32);
  assert.equal(shouldEnter(0, 0.25, 0.2, true), false);
  assert.equal(shouldEnter(0, 0.3, 0.05, true), false);
  assert.equal(shouldEnter(0, 0.3, 0.13, true), true);
  assert.equal(shouldEnter(0, 0.9, 0.5, false), false);
  assert.equal(shouldExit(0.5, 1, 0.2, true), true);
  assert.equal(shouldExit(0.8, 1, 0.2, true), false);
  assert.equal(shouldEnterOperation(18, 0.12, true, true), true);
  assert.equal(shouldEnterOperation(18, 0.12, false, true), false);
  assert.equal(reversedDuringTransition(1, 12), true);
  assert.equal(reversedDuringTransition(1, -20), false);
  assert.equal(reversedDuringTransition(-1, -12), true);
});
