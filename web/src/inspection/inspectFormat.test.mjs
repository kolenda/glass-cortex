import test from "node:test";
import assert from "node:assert/strict";
import {
  formatDeltaPpFromProb,
  formatDeltaPpPoints,
  formatInspectScalar,
  slotStatusLabel,
} from "./inspectFormat.ts";

test("formatInspectScalar avoids empty for finite values", () => {
  assert.equal(formatInspectScalar(0), "0");
  assert.equal(formatInspectScalar(0.125009), "0.125009");
  assert.equal(formatInspectScalar(1.2e-5), "1.2000e-5");
});

test("prob and delta legends stay distinct", () => {
  assert.equal(formatInspectScalar(0.5123, "prob"), "51.23%");
  assert.equal(formatDeltaPpFromProb(0.017), "+1.70 pp");
  assert.equal(formatDeltaPpPoints(-2.5), "-2.50 pp");
});

test("slot status labels", () => {
  assert.match(slotStatusLabel("held", null), /held/);
  assert.match(slotStatusLabel("missing", "before BOS"), /before BOS/);
  assert.equal(slotStatusLabel("absent", null), "N/A");
});