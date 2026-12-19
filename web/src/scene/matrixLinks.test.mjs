import test from "node:test";
import assert from "node:assert/strict";
import { matrixLinkCount } from "./matrixLinks.ts";

test("LOD3 link modes count every requested pair", () => {
  assert.equal(matrixLinkCount("selected", 64, 64, 28, 3), 1);
  assert.equal(matrixLinkCount("row", 64, 64, 28, 3), 64);
  assert.equal(matrixLinkCount("column", 64, 64, 28, 3), 64);
  assert.equal(matrixLinkCount("filtered", 64, 64, 28, null), 64);
  assert.equal(matrixLinkCount("filtered", 64, 64, null, null), 0);
  assert.equal(matrixLinkCount("all", 64, 64, null, null), 4096);
  assert.equal(matrixLinkCount("all", 512, 64, null, null), 512 * 64);
});
