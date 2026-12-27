import { test } from "node:test";
import assert from "node:assert/strict";
import { fakeSnap } from "../inspection/snapshotFixture.mjs";
import {
  capturedL0,
  copyEmbedRow,
  deltaVectors,
  embedCacheKey,
  embedColFromFlat,
  embedFlatIndex,
  embedRowFromFlat,
  EMBED_DIM,
  EMBED_VOCAB,
  EMBED_WEIGHT_LAYER,
  flatAddressFormula,
  lookupFormula,
  maxAbsDiff,
  occurrencesOf,
  promptTokensFromIds,
  promptWindow,
  resolvePromptPosition,
  vectorPanelCell,
  vectorsEqual,
} from "./embedding.ts";
import {
  embeddingFitCorners,
  matrixLocalPosition,
  matrixRowWindow,
  matrixSize,
  matrixUvToCell,
  vectorLocalPosition,
} from "./embeddingLayout.ts";

test("flat addressing round trip for edge IDs and dimensions", () => {
  for (const id of [0, 1, 269, 419, 511]) {
    for (const j of [0, 1, 38, 63]) {
      const flat = embedFlatIndex(id, j);
      assert.equal(flat, id * 64 + j);
      assert.equal(embedRowFromFlat(flat), id);
      assert.equal(embedColFromFlat(flat), j);
    }
  }
  assert.equal(embedFlatIndex(419, 38), 26854);
  assert.equal(flatAddressFormula(419, 38), "index = 419 * 64 + 38 = 26854");
  assert.equal(lookupFormula(419, 38), "embedding[38] = W_embed[419, 38]");
  assert.equal(EMBED_WEIGHT_LAYER, 0);
  assert.equal(EMBED_VOCAB * EMBED_DIM, 32768);
});

test("8×8 reshape preserves flat index 0…63", () => {
  assert.deepEqual(vectorPanelCell(0), { row: 0, col: 0 });
  assert.deepEqual(vectorPanelCell(7), { row: 0, col: 7 });
  assert.deepEqual(vectorPanelCell(8), { row: 1, col: 0 });
  assert.deepEqual(vectorPanelCell(38), { row: 4, col: 6 });
  assert.deepEqual(vectorPanelCell(63), { row: 7, col: 7 });
  const seen = new Set();
  for (let j = 0; j < 64; j++) {
    const { row, col } = vectorPanelCell(j);
    assert.equal(row * 8 + col, j);
    const [x, y] = vectorLocalPosition(j);
    const key = `${x.toFixed(5)},${y.toFixed(5)}`;
    assert.equal(seen.has(key), false);
    seen.add(key);
  }
});

test("repeated token IDs keep distinct prompt positions", () => {
  const ids = [1, 291, 400, 428, 352, 379, 419];
  assert.deepEqual(occurrencesOf(ids, 419), [6]);
  const repeated = [1, 419, 291, 419];
  assert.deepEqual(occurrencesOf(repeated, 419), [1, 3]);
  assert.equal(resolvePromptPosition(repeated, 419, 3, 1), 3);
  assert.equal(resolvePromptPosition(repeated, 419, null, 1), 1);
  assert.equal(resolvePromptPosition(ids, 269, null, 6), null);
  assert.equal(resolvePromptPosition(ids, 419, null, 2), 6);
  assert.equal(resolvePromptPosition(repeated, 419, null, 0), null);
  const tokens = promptTokensFromIds(ids, ["<>", "The", "do", "g", "r", "un", "s"], null);
  assert.equal(tokens[6].position, 6);
  assert.equal(tokens[6].tokenId, 419);
  assert.equal(tokens[0].special, true);
});

test("vocabulary-only selection does not invent L0 or a prompt position", () => {
  const snap = fakeSnap(1, 6, 0.25);
  const missing = capturedL0(snap, null);
  assert.equal(missing.status, "unavailable");
  assert.equal(missing.values, null);
  const mismatch = capturedL0(snap, 2);
  assert.equal(mismatch.status, "mismatch-position");
  assert.equal(mismatch.values, null);
  const hit = capturedL0(snap, 6);
  assert.equal(hit.status, "captured");
  assert.equal(hit.values[0], 0.25);
  assert.equal(capturedL0(null, 6).status, "unavailable");
});

test("delta is B−A and identical rows yield exact zeros", () => {
  const a = Float32Array.from({ length: 64 }, (_, i) => i * 0.01);
  const b = Float32Array.from(a);
  const zero = deltaVectors(b, a);
  assert.ok(zero);
  assert.equal(vectorsEqual(a, b), true);
  assert.equal(maxAbsDiff(a, b), 0);
  for (const v of zero) assert.equal(v, 0);
  const other = Float32Array.from({ length: 64 }, (_, i) => i * 0.02);
  const d = deltaVectors(other, a);
  assert.equal(d[38], Math.fround(38 * 0.02) - Math.fround(38 * 0.01));
});

test("row extract and cache key stay model-scoped", () => {
  const matrix = new Float32Array(EMBED_VOCAB * EMBED_DIM);
  for (let i = 0; i < matrix.length; i++) matrix[i] = i;
  const row = copyEmbedRow(matrix, 419);
  assert.equal(row.length, 64);
  assert.equal(row[0], 419 * 64);
  assert.equal(row[38], 26854);
  assert.equal(embedCacheKey(), "stories260K:stories260K-v1:w0");
});

test("matrix overview and detail keep exact row/col addressing", () => {
  assert.deepEqual(matrixRowWindow("overview", 419), { r0: 0, r1: 512 });
  const detail = matrixRowWindow("detail", 419);
  assert.ok(detail.r0 <= 419 && detail.r1 > 419);
  const both = matrixRowWindow("detail", 400, 512, 280);
  assert.equal(both.r0, 0);
  assert.equal(both.r1, 512);
  const near = matrixRowWindow("detail", 419, 512, 400);
  assert.ok(near.r0 <= 400 && near.r1 > 419);
  const overview = matrixUvToCell(38.5 / 64, 1 - 419.5 / 512, "overview", 419);
  assert.deepEqual(overview, { row: 419, col: 38 });
  const [x, y] = matrixLocalPosition(419, 38, "overview", 419);
  const size = matrixSize("overview");
  const u = x / size.width + 0.5;
  const v = y / size.height + 0.5;
  assert.deepEqual(matrixUvToCell(u, v, "overview", 419), { row: 419, col: 38 });
  const corners = embeddingFitCorners("overview");
  assert.ok(corners.length >= 20);
});

test("long prompts use a focused visible window", () => {
  assert.deepEqual(promptWindow(7, 6), { start: 0, end: 7 });
  const win = promptWindow(40, 30, 12);
  assert.equal(win.end - win.start, 12);
  assert.ok(win.start <= 30 && win.end > 30);
});
