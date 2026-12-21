import test from "node:test";
import assert from "node:assert/strict";
import { matrixLinkCount, hasLinearMatrixOperands } from "./matrixLinks.ts";

test("LOD3 link modes count every requested pair", () => {
  assert.equal(matrixLinkCount("selected", 64, 64, 28, 3), 1);
  assert.equal(matrixLinkCount("row", 64, 64, 28, 3), 64);
  assert.equal(matrixLinkCount("column", 64, 64, 28, 3), 64);
  assert.equal(matrixLinkCount("filtered", 64, 64, 28, null), 64);
  assert.equal(matrixLinkCount("filtered", 64, 64, null, null), 0);
  assert.equal(matrixLinkCount("all", 64, 64, null, null), 4096);
  assert.equal(matrixLinkCount("all", 512, 64, null, null), 512 * 64);
});

test("operand strips and multiplication links belong only to linear weight matrices", () => {
  const detail = (ownerId, layer, stage, matrixSource) => ({ mode: "matrix", ownerId, tensor: { layer, stage }, matrixSource });
  for (const stage of [2, 3, 4, 10, 13, 14, 16]) {
    assert.equal(hasLinearMatrixOperands(detail(`block/2/${stage}`, 2, stage, "weight")), true);
    assert.equal(hasLinearMatrixOperands(detail(`block/2/${stage}`, 2, stage, "activation")), false);
  }
  for (const stage of [0, 1, 5, 6, 7, 8, 9, 11, 12, 15, 17]) {
    assert.equal(hasLinearMatrixOperands(detail(`block/2/${stage}`, 2, stage, "activation")), false);
  }
  assert.equal(hasLinearMatrixOperands(detail("embedding/table", 0, 0, "weight")), false);
  assert.equal(hasLinearMatrixOperands(detail("output/projection", -1, 19, "weight")), true);
  assert.equal(hasLinearMatrixOperands(null), false);
});
