import test from "node:test";
import assert from "node:assert/strict";
import { OrthographicCamera, Vector3 } from "three";
import { frameOrtho } from "./cameraFit.ts";
import { dimWorld, panelQuaternion, panelOrigin } from "./layoutRuntime.ts";
import { getRenderSettings } from "../render/renderSettingsStore.ts";

test("YZ layers, all grid positions and projections along X", () => {
  const p = getRenderSettings().panels;
  for (const spacing of [2.03, 1.7]) {
    p.spacingX = spacing;
    p.thickness = 0.21;
    const camera = new OrthographicCamera();
    frameOrtho(camera, 1.7, "x");
    for (let l=0; l<5; l++) {
      const x = (l-2)*spacing;
      assert.deepEqual(panelOrigin(l).toArray(), [x,0,0]);
      const n = new Vector3(0,0,1).applyQuaternion(panelQuaternion(l));
      assert.ok(n.distanceTo(new Vector3(-1,0,0)) < 1e-12);
      for (let i=0; i<64; i++) {
        const a = dimWorld(l,i);
        const b = new Vector3(x, ((i>>3)-3.5)*p.height/8, (i%8-3.5)*p.width/8);
        assert.ok(a.distanceTo(b)<1e-12);
        const front = dimWorld(0,i).project(camera).setZ(0);
        assert.ok(a.project(camera).setZ(0).distanceTo(front)<1e-12);
      }
    }
  }
});
