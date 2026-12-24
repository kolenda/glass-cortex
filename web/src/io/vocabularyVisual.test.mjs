import { test } from "node:test";
import assert from "node:assert/strict";
import { Color } from "three";
import { parseVocabulary } from "./vocabulary.ts";
import {
  CLASS_HEX,
  colorLuminance,
  paintTokenCore,
  paintTokenGlow,
  tokenMembership,
  tokenRadius,
} from "./vocabularyVisual.ts";
import { readFileSync } from "node:fs";

const file = readFileSync(new URL("../../../public/models/stories260K/tok512.bin", import.meta.url));
const vocab = parseVocabulary(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));

function usageMaps(idsA, idsB) {
  return [idsA, idsB].map((ids) => {
    const m = new Map();
    ids.forEach((id, p) => m.set(id, [...(m.get(id) ?? []), p]));
    return m;
  });
}
const idsA = [1, 291, 400, 428, 352, 379, 419];
const idsB = [1, 291, 280, 294, 352, 379, 419];
const usage = usageMaps(idsA, idsB);

test("reference prompt token identities", () => {
  assert.equal(vocab[419].text, "s");
  assert.equal(vocab[400].text, " do");
  assert.equal(vocab[280].text, " c");
  assert.equal(vocab[269].text, " and");
  assert.equal(vocab[258].text, "<0xFF>");
  assert.equal(vocab[258].tokenClass, "byte");
  assert.equal(tokenMembership(419, usage, idsA, idsB), "both");
  assert.equal(tokenMembership(400, usage, idsA, idsB), "A");
  assert.equal(tokenMembership(280, usage, idsA, idsB), "B");
  assert.equal(tokenMembership(269, usage, idsA, idsB), "none");
});

function rgbDist(a, b) {
  return Math.hypot(a.r - b.r, a.g - b.g, a.b - b.b);
}

test("class and membership stay independently identifiable", () => {
  const a = paintTokenCore(vocab[400], "A", true, false, false, false).clone();
  const b = paintTokenCore(vocab[280], "B", true, false, false, false).clone();
  const both = paintTokenCore(vocab[419], "both", true, false, false, false).clone();
  const unused = paintTokenCore(vocab[269], "none", true, false, false, false).clone();
  const byte = paintTokenCore(vocab[258], "none", true, false, false, false).clone();
  assert.equal(vocab[400].tokenClass, "normal");
  assert.equal(vocab[280].tokenClass, "normal");
  assert.ok(rgbDist(a, new Color(CLASS_HEX.normal)) < 0.2);
  assert.ok(rgbDist(b, new Color(CLASS_HEX.normal)) < 0.2);
  assert.ok(rgbDist(both, new Color(CLASS_HEX.normal)) < 0.25);
  assert.ok(rgbDist(byte, new Color(CLASS_HEX.byte)) < 0.2);
  const gA = paintTokenGlow("A", true, false).clone();
  const gB = paintTokenGlow("B", true, false).clone();
  const gBoth = paintTokenGlow("both", true, false).clone();
  assert.ok(rgbDist(gA, gB) > 0.2);
  assert.ok(rgbDist(gBoth, gA) > 0.08);
  assert.ok(colorLuminance(unused) > 0.08);
  assert.ok(colorLuminance(a) > colorLuminance(unused));
});

test("filtered-out cores stay visible and selected does not become a yellow cube", () => {
  const filtered = paintTokenCore(vocab[269], "none", false, false, false, false).clone();
  const selected = paintTokenCore(vocab[269], "none", true, true, false, false).clone();
  assert.ok(colorLuminance(filtered) > 0.05, `filtered too dark ${colorLuminance(filtered)}`);
  assert.ok(filtered.b > 0.04 || filtered.g > 0.04);
  const yellow = new Color("#fef08a");
  assert.ok(rgbDist(selected, yellow) > 0.35);
  assert.ok(tokenRadius("none", true, true, false, false) > tokenRadius("none", true, false, false, false));
});
