import test from "node:test";
import assert from "node:assert/strict";
import { matrixToHeatIndex, heatToMatrixIndex } from "./selectionMapping.ts";

test("component indices and values survive presentation reshaping", () => {
  const values = Float32Array.from({ length: 64 }, (_, i) => i * 0.125 - 2);
  for (const index of [0, 7, 10, 37, 56, 63]) {
    const heat = matrixToHeatIndex(index, 8);
    assert.equal(heat, index);
    assert.equal(heatToMatrixIndex(heat, 8), index);
    assert.equal(values[heat], values[index]);
  }
});

test("attention selection translates unequal row strides in both directions", () => {
  const source = Float32Array.from({ length: 24 }, (_, i) => i + 0.25);
  const matrix = Float32Array.from({ length: 12 }, (_, i) => source[Math.floor(i / 3) * 6 + i % 3]);
  for (let i = 0; i < matrix.length; i++) {
    const heat = matrixToHeatIndex(i, 3, 6);
    assert.equal(heatToMatrixIndex(heat, 3, 6), i);
    assert.equal(matrix[i], source[heat]);
  }
  assert.equal(heatToMatrixIndex(5, 3, 6), null);
});
