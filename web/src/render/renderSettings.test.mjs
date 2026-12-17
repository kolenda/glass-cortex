import test from "node:test";
import assert from "node:assert/strict";
import { validateImport, RENDER_SETTINGS_VERSION } from "./renderSettings.ts";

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