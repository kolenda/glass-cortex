import { test } from "node:test";
import assert from "node:assert/strict";
import { PerspectiveCamera, Vector3 } from "three";
import {
  estimateLabelSize,
  labelLodFromCellPx,
  placeVocabularyLabels,
  rectsOverlap,
} from "./vocabularyLabels.ts";
import { frameVocabularyPerspective, projectToCanvas } from "./vocabularyCamera.ts";
import { vocabLocalPosition, vocabGridCell, VOCAB_TOKEN_COUNT } from "./vocabularyGridLayout.ts";

test("label rectangles reject overlaps and reserved UI", () => {
  const a = { id: 1, text: "hello", sub: "ID 1", priority: 0, sx: 200, sy: 200 };
  const near = { id: 2, text: "world", sub: "ID 2", priority: 1, sx: 202, sy: 201 };
  const far = { id: 3, text: "other", sub: "ID 3", priority: 2, sx: 520, sy: 280 };
  const reserved = [{ x: 0, y: 0, w: 400, h: 80 }];
  const placed = placeVocabularyLabels([a, near, far], reserved, { width: 800, height: 500 }, 8);
  assert.ok(placed.some((p) => p.id === 1));
  assert.ok(placed.some((p) => p.id === 3));
  assert.equal(placed.some((p) => p.id === 2), false);
  for (let i = 0; i < placed.length; i++) {
    assert.equal(rectsOverlap(placed[i], reserved[0]), false);
    assert.ok(placed[i].y >= 80);
    for (let j = i + 1; j < placed.length; j++) assert.equal(rectsOverlap(placed[i], placed[j]), false);
  }
});

test("lower-priority labels are dropped when they cannot fit", () => {
  const reserved = [{ x: 0, y: 0, w: 220, h: 500 }];
  const candidates = [];
  for (let i = 0; i < 12; i++) {
    candidates.push({ id: i, text: "token", sub: `ID ${i}`, priority: i, sx: 40, sy: 40 });
  }
  const placed = placeVocabularyLabels(candidates, reserved, { width: 220, height: 80 }, 12);
  assert.ok(placed.length <= 1);
});

test("overview lod hides dense labels", () => {
  assert.equal(labelLodFromCellPx(12), "far");
  assert.equal(labelLodFromCellPx(30), "mid");
  assert.equal(labelLodFromCellPx(60), "close");
  const size = estimateLabelSize(" and", "ID 269", 12);
  assert.ok(size.w < 180);
  assert.ok(size.h > 20);
});

test("fit keeps corner IDs 0, 31, 480, 511 in the usable viewport", () => {
  const cam = new PerspectiveCamera();
  const insets = { width: 900, height: 520, top: 110, bottom: 16, left: 16, right: 16 };
  frameVocabularyPerspective(cam, insets);
  for (const id of [0, 31, 480, 511]) {
    const [x, y, z] = vocabLocalPosition(id);
    const p = projectToCanvas(new Vector3(x, y, z), cam, insets.width, insets.height);
    assert.equal(p.visible, true, `corner ${id} not projected`);
    assert.ok(p.x >= insets.left - 6, `id ${id} x ${p.x}`);
    assert.ok(p.x <= insets.width - insets.right + 6, `id ${id} x ${p.x}`);
    assert.ok(p.y >= insets.top - 6, `id ${id} y ${p.y}`);
    assert.ok(p.y <= insets.height - insets.bottom + 6, `id ${id} y ${p.y}`);
  }
});

test("512 unique grid cells remain stable", () => {
  const seen = new Set();
  for (let id = 0; id < VOCAB_TOKEN_COUNT; id++) {
    const { col, row } = vocabGridCell(id);
    const key = `${col},${row}`;
    assert.equal(seen.has(key), false);
    seen.add(key);
  }
  assert.equal(seen.size, 512);
});
