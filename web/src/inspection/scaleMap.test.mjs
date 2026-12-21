import { activationView, tensorDisplay, matrixCss, matrixIntensity, matrixGradient } from "./matrixDisplay.ts";
import { Color } from "three";

import test from "node:test";
import assert from "node:assert/strict";
import { scaleIntensity, exceedsScale, rmsOf } from "./scaleMap.ts";
import { scaleM, STORIES260K_SCALES_V1, legendScaleFor } from "./scaleProfile.ts";
import { residualValue, blockDeltaRms } from "./liveMeasures.ts";

test("identical values map to identical intensity across tokens", () => {
  const M = STORIES260K_SCALES_V1.residualSigned;
  const a = scaleIntensity(1.25, M);
  const b = scaleIntensity(1.25, M);
  assert.equal(a, b);
  assert.equal(scaleIntensity(0, M), 0);
  assert.ok(scaleIntensity(M, M) > scaleIntensity(M / 2, M));
  assert.equal(scaleIntensity(M * 4, M), scaleIntensity(M, M));
});

test("overflow is marked against frozen M", () => {
  const M = scaleM("residualSigned").M;
  assert.equal(exceedsScale(M * 1.01, M), true);
  assert.equal(exceedsScale(M * 0.5, M), false);
});

test("RMS difference is difference of RMS, not RMS of difference", () => {
  const a = Float32Array.from([3, 0, 0, 0]);
  const b = Float32Array.from([0, 4, 0, 0]);
  const rmsA = rmsOf(a);
  const rmsB = rmsOf(b);
  assert.ok(rmsA != null && rmsB != null);
  assert.notEqual(rmsB - rmsA, rmsOf(Float32Array.from([-3, 4, 0, 0])));
});

test("legend LOD1 uses residual signed M", () => {
  const legend = legendScaleFor({ lod: 1, encoding: "activations", dataSide: "A" });
  assert.equal(legend.M, STORIES260K_SCALES_V1.residualSigned);
  assert.equal(legend.signed, true);
  assert.equal(legend.unit, "activation");
});

test("block delta RMS uses stage17 minus stage0", () => {
  const values = new Float32Array(64 * 2);
  for (let i = 0; i < 64; i++) {
    values[i] = 1;
    values[64 + i] = 1;
  }
  const snap = {
    sessionId: 1,
    position: 0,
    schemaVersion: 2,
    floatCount: values.length,
    values,
    descriptors: [
      { stage: 0, layer: 0, head: -1, offsetFloats: 0, rows: 64, cols: 1, rank: 1 },
      { stage: 17, layer: 0, head: -1, offsetFloats: 64, rows: 64, cols: 1, rank: 1 },
    ],
    timingMs: 0,
  };
  assert.equal(blockDeltaRms(snap, null, 0, "A", false), 0);
  assert.equal(residualValue(snap, null, 0, 3, "A", false), 1);
});

const row = (...xs) => ({ rows: 1, cols: xs.length, values: Float32Array.from(xs) });

test("LOD3 scores use a common linear A/B range and independent delta", () => {
  const a = row(-6.486, 7.8723, 0), b = row(-5, 7, 0);
  const { scale } = tensorDisplay(a, b, "A", 7);
  assert.deepEqual(tensorDisplay(a, b, "B", 7).scale, scale);
  assert.equal(scale.M, a.values[1]);
  assert.equal(matrixIntensity(-0.18, scale), 0.18 / scale.M);
  assert.equal(matrixCss(-scale.M, scale), "#fbbf24");
  assert.equal(matrixCss(scale.M, scale), "#2dd4bf");
  assert.equal(tensorDisplay(a, b, "diff", 7).scale.M, b.values[0] - a.values[0]);
  for (const v of [-scale.M, -0.18, 0, 0.18, scale.M]) {
    const css = matrixCss(v, scale);
    const linear = Float32Array.from(new Color(css).toArray());
    assert.equal("#" + new Color().fromArray(linear).getHexString(), css);
  }
});

test("LOD3 probabilities exclude padding and align delta by head and token", () => {
  const snap = { position: 1, descriptors: [{ layer: 2, stage: 8, rows: 2, cols: 3, offsetFloats: 0 }],
    values: Float32Array.of(0, 1, 999, 0.5, 0.5, -999) };
  const a = activationView(snap, 2, 8, -1, 1);
  const b = { rows: 2, cols: 1, values: Float32Array.of(0, 0.25) };
  const { scale } = tensorDisplay(a, b, "A", 8);
  assert.equal(scale.M, 1);
  assert.equal(scale.signed, false);
  assert.ok(!matrixGradient(scale).includes("#fbbf24"));
  const delta = tensorDisplay(a, b, "diff", 8);
  assert.deepEqual([...delta.view.values], [0, -0.25]);
  assert.equal(delta.scale.M, 0.25);
  assert.equal(delta.scale.signed, true);
});

test("LOD3 distinguishes zero, missing data and invariant weights", () => {
  const { scale } = tensorDisplay(row(0, NaN, Infinity), null, "A", 17);
  assert.equal(scale.M, 0);
  assert.equal(matrixGradient(scale), "#1e293b");
  assert.notEqual(matrixCss(NaN, scale), matrixCss(0, scale));
  assert.equal(tensorDisplay(row(1), null, "diff", 17).view, null);
  assert.equal(tensorDisplay(row(NaN), row(2), "A", 17).scale.available, false);
  assert.equal(tensorDisplay(row(-0.5), null, "diff", 10, "Wo", true).scale.M, 0.5);
});
