import test from "node:test";
import assert from "node:assert/strict";
import { buildFiberList, SENS_FLOATS } from "../sensitivity.ts";

import { mapVisualStrength } from "../render/fiberProfile.ts";

test("topK per source dim — adjacent 2048", () => {
  const sens = new Float32Array(SENS_FLOATS);
  for (let i = 0; i < sens.length; i++) sens[i] = Math.sin(i * 0.017) * 0.5;
  const n = buildFiberList(sens, { adjacentOnly: true, topK: 8, minAbs: 0 }).length;
  assert.equal(n, 2048);
});

test("topK per source dim — all layers 5120", () => {
  const sens = new Float32Array(SENS_FLOATS);
  for (let i = 0; i < sens.length; i++) sens[i] = Math.cos(i * 0.011) * 0.3;
  const n = buildFiberList(sens, { adjacentOnly: false, topK: 8, minAbs: 0 }).length;
  assert.equal(n, 5120);
});

test("all tuning modes preserve strength order and clamp", () => {
  for (const mode of ["linear","log","sqrt"]) {
    for (const gamma of [0.2,1,2.2,3]) {
      const curve = x => mapVisualStrength(x,mode,gamma);
      assert.equal(curve(0),0);
      assert.equal(curve(2),1);
      for (let i=1;i<=100;i++) assert.ok(curve(i/100)>curve((i-1)/100));
    }
  }
});
