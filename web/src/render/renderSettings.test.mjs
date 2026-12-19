import test from "node:test";
import assert from "node:assert/strict";
import {
  validateImport,
  RENDER_SETTINGS_VERSION,
  DEFAULT_RENDER_SETTINGS,
  PRESET_GC22_REFERENCE,
  isDegenerateWallLayout,
  normalizePanelLayout,
  cloneSettings,
} from "./renderSettings.ts";

test("validateImport accepts v1 settings", () => {
  const v = validateImport({
    version: RENDER_SETTINGS_VERSION,
    camera: { fov: 20 },
  });
  assert.ok(v);
  assert.equal(v?.camera.fov, 20);
});

test("validateImport rejects bad version", () => {
  assert.equal(validateImport({ version: 99 }), null);
});

test("degenerate XY wall layout migrates to parallel YZ layers", () => {
  const wall = cloneSettings(DEFAULT_RENDER_SETTINGS);
  wall.panels.parallelLayers = false;
  wall.panels.rotationsDeg = [0, 0, 0, 0, 0];
  wall.panels.zDelta = 0;
  assert.equal(isDegenerateWallLayout(wall), true);
  const imported = validateImport(wall);
  assert.equal(imported?.panels.parallelLayers, true);
  assert.deepEqual(imported?.panels.rotationsDeg, [0, 0, 0, 0, 0]);
});

test("wall layout with yaw 0 restores default YZ camera yaw", () => {
  const wall = cloneSettings(DEFAULT_RENDER_SETTINGS);
  wall.panels.parallelLayers = false;
  wall.panels.rotationsDeg = [0, 0, 0, 0, 0];
  wall.panels.zDelta = 0;
  wall.camera.yawDeg = 0;
  const imported = validateImport(wall);
  assert.equal(imported?.panels.parallelLayers, true);
  assert.equal(imported?.camera.yawDeg, DEFAULT_RENDER_SETTINGS.camera.yawDeg);
});

test("GC.2.2 fan preset is not treated as a wall", () => {
  const fan = cloneSettings(PRESET_GC22_REFERENCE);
  assert.equal(fan.panels.parallelLayers, false);
  assert.equal(isDegenerateWallLayout(fan), false);
  normalizePanelLayout(fan);
  assert.equal(fan.panels.parallelLayers, false);
  assert.deepEqual(fan.panels.rotationsDeg, PRESET_GC22_REFERENCE.panels.rotationsDeg);
});