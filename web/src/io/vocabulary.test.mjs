import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseVocabulary } from "./vocabulary.ts";
const file = readFileSync(new URL("../../../public/models/stories260K/tok512.bin", import.meta.url));
const buffer = () => file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
test("tokenizer asset preserves records and fallback bytes", () => {
  const bytes = buffer(); const v = parseVocabulary(bytes);
  assert.equal(bytes.byteLength, 6227); assert.equal(new DataView(bytes).getUint32(0, true), 7);
  assert.equal(v.length, 512); assert.equal(v.reduce((sum, e) => sum + e.bytes.length, 0), 2127);
  assert.equal(v[410].score, -151);
  assert.deepEqual([269,279,267,410,350,419].map(i => v[i].text), [" and", " d", " to", " ", " up", "s"]);
  for (let b = 0; b < 256; b++) {
    assert.equal(v[b + 3].text, `<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`);
    assert.equal(v[b + 3].emittedByte, b);
  }
});
test("rejects truncated, invalid length and trailing data", () => {
  assert.throws(() => parseVocabulary(buffer().slice(0, -1)));
  const bad = buffer(); new DataView(bad).setInt32(8, -1, true); assert.throws(() => parseVocabulary(bad));
  const extra = new Uint8Array(file.length + 1); extra.set(file); assert.throws(() => parseVocabulary(extra.buffer));
});
