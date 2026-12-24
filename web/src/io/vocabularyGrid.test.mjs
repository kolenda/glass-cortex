import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseVocabulary } from "./vocabulary.ts";
import { vocabGridCell, vocabLocalPosition, VOCAB_GRID_COLS, VOCAB_TOKEN_COUNT } from "./vocabularyGridLayout.ts";

test("vocabulary grid stable 32×16 mapping", () => {
  assert.equal(VOCAB_GRID_COLS, 32);
  assert.equal(VOCAB_TOKEN_COUNT, 512);
  assert.deepEqual(vocabGridCell(0), { col: 0, row: 0 });
  assert.deepEqual(vocabGridCell(31), { col: 31, row: 0 });
  assert.deepEqual(vocabGridCell(32), { col: 0, row: 1 });
  assert.deepEqual(vocabGridCell(511), { col: 31, row: 15 });
  const ids = new Set();
  for (let id = 0; id < 512; id++) {
    const [x, y] = vocabLocalPosition(id);
    const key = `${x.toFixed(4)},${y.toFixed(4)}`;
    assert.equal(ids.has(key), false, `duplicate cell for id ${id}`);
    ids.add(key);
  }
});

test("known tokenizer strings at expected IDs", () => {
  const file = readFileSync(new URL("../../../public/models/stories260K/tok512.bin", import.meta.url));
  const v = parseVocabulary(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
  assert.equal(v[269].text, " and");
  assert.equal(v[419].text, "s");
  assert.equal(v[258].text, "<0xFF>");
  assert.equal(v[258].tokenClass, "byte");
});