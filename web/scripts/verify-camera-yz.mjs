/**
 * Regression: persisted XY wall layout must not replace the default YZ slabs.
 * Screenshots only at 1366×768. Numeric camera comparison also at 1920×960.
 */
import { chromium } from "playwright";
import assert from "node:assert/strict";
import { mkdirSync } from "node:fs";
import { join } from "node:path";

const base = process.env.GC_URL ?? "http://127.0.0.1:5173";
const shotDir = join(process.cwd(), "..", ".gc", "screenshots-gc4.2c-camera");
mkdirSync(shotDir, { recursive: true });

const WALL = {
  version: 2,
  camera: { fov: 19, distance: 14, yawDeg: -32, pitchDeg: 12, targetX: 0, targetY: 0, targetZ: 0, autoFitPadding: 0.9, useManual: false },
  panels: {
    width: 2.24,
    height: 3.32,
    spacingX: 2.03,
    zDelta: 0,
    rotationsDeg: [0, 0, 0, 0, 0],
    parallelLayers: false,
    thickness: 0.07,
    cornerRadius: 0.1,
  },
};

async function attachScene(page) {
  await page.evaluate(async () => {
    const source = await (await fetch("/src/scene/GlassScene.tsx")).text();
    const url = source.match(/from "([^"]+@react-three_fiber[^"]+)"/)[1];
    const { _roots } = await import(url);
    window.readScene = () => [..._roots.values()][0].store.getState();
  });
}

async function readPose(page) {
  return page.evaluate(async () => {
    const { scene, camera, gl, size } = window.readScene();
    scene.updateMatrixWorld(true);
    const panels = [];
    scene.traverse((o) => {
      if (o.userData?.gcNav?.kind === "panel" && o.geometry?.type === "BoxGeometry") {
        panels.push({
          layer: o.userData.gcNav.layer,
          normal: o.getWorldDirection(new camera.position.constructor()).toArray(),
          x: o.parent.position.x,
        });
      }
    });
    panels.sort((a, b) => a.layer - b.layer);
    const store = await import("/src/render/renderSettingsStore.ts");
    const settings = store.getRenderSettings();
    const target = window.__gcViewCamera?.target ?? [0, 0, 0];
    const yaw = (Math.atan2(camera.position.x - target[0], camera.position.z - target[2]) * 180) / Math.PI;
    return {
      parallel: settings.panels.parallelLayers,
      yawSetting: settings.camera.yawDeg,
      yaw,
      fov: camera.fov,
      quat: camera.quaternion.toArray(),
      pos: camera.position.toArray(),
      aspect: gl.domElement.clientWidth / Math.max(gl.domElement.clientHeight, 1),
      canvas: { w: gl.domElement.clientWidth, h: gl.domElement.clientHeight, sizeW: size.width, sizeH: size.height },
      normals: panels.map((p) => p.normal),
      xs: panels.map((p) => p.x),
    };
  });
}

async function openApp(browser, viewport, storage) {
  const context = await browser.newContext({ viewport, deviceScaleFactor: 1 });
  await context.addInitScript((wall) => {
    localStorage.clear();
    if (wall) localStorage.setItem("glasscortex.renderSettings.v2", JSON.stringify(wall));
  }, storage);
  const page = await context.newPage();
  page.setDefaultTimeout(120_000);
  await page.goto(`${base}/`, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => !document.body.innerText.includes("Loading WASM"));
  await attachScene(page);
  await page.click("button.primary");
  await page.waitForFunction(() => window.__gcLast?.ok);
  await page.getByRole("button", { name: "Reset camera", exact: true }).click();
  await page.waitForTimeout(450);
  return { context, page };
}

function assertYz(pose, label) {
  assert.equal(pose.parallel, true, `${label}: parallelLayers`);
  assert.ok(Math.abs(pose.yaw + 32) < 0.6, `${label}: yaw ${pose.yaw}`);
  assert.equal(pose.fov, 19, `${label}: fov`);
  assert.equal(pose.normals.length, 5, `${label}: panel count`);
  for (const n of pose.normals) {
    assert.ok(Math.abs(n[0] + 1) < 0.05 && Math.abs(n[1]) < 0.05 && Math.abs(n[2]) < 0.05, `${label}: normal ${n}`);
  }
  for (let i = 1; i < pose.xs.length; i++) assert.ok(pose.xs[i] > pose.xs[i - 1], `${label}: X order`);
}

const browser = await chromium.launch();
try {
  const clean = await openApp(browser, { width: 1366, height: 768 }, null);
  const cleanPose = await readPose(clean.page);
  assertYz(cleanPose, "clean-1366");
  await clean.page.screenshot({ path: join(shotDir, "yz-clean-1366-fix.png") });
  await clean.context.close();

  const migrated = await openApp(browser, { width: 1366, height: 768 }, WALL);
  const migratedPose = await readPose(migrated.page);
  assertYz(migratedPose, "migrated-wall-1366");
  await migrated.page.screenshot({ path: join(shotDir, "yz-migrated-wall-1366-fix.png") });

  const wallYaw0 = { ...WALL, camera: { ...WALL.camera, yawDeg: 0 } };
  const yaw0 = await openApp(browser, { width: 1366, height: 768 }, wallYaw0);
  const yaw0Pose = await readPose(yaw0.page);
  assertYz(yaw0Pose, "migrated-wall-yaw0-1366");
  await yaw0.page.screenshot({ path: join(shotDir, "yz-migrated-wall-yaw0-1366.png") });
  await yaw0.context.close();

  const before = migratedPose;
  await migrated.page.click('[data-testid="mode-generate"]');
  await migrated.page.waitForTimeout(300);
  const afterMode = await readPose(migrated.page);
  assert.deepEqual(afterMode.quat.map((n) => Number(n.toFixed(5))), before.quat.map((n) => Number(n.toFixed(5))));
  await migrated.context.close();

  const wide = await openApp(browser, { width: 1920, height: 960 }, WALL);
  const widePose = await readPose(wide.page);
  assertYz(widePose, "migrated-wall-1920");
  assert.ok(Math.abs(widePose.quat[0] - cleanPose.quat[0]) < 1e-4);
  assert.ok(Math.abs(widePose.quat[1] - cleanPose.quat[1]) < 1e-4);
  assert.ok(Math.abs(widePose.quat[2] - cleanPose.quat[2]) < 1e-4);
  assert.ok(Math.abs(widePose.quat[3] - cleanPose.quat[3]) < 1e-4);
  const dist = (p) => Math.hypot(p.pos[0], p.pos[1], p.pos[2]);
  assert.ok(dist(widePose) < dist(cleanPose), "wider aspect may shorten fit distance");
  await wide.context.close();

  console.log("PASS camera YZ orientation survives wall-layout migration and aspect change");
  console.log(JSON.stringify({ clean1366: cleanPose, migrated1366: migratedPose, migrated1920: widePose }, null, 2));
} finally {
  await browser.close();
}
