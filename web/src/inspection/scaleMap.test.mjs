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
