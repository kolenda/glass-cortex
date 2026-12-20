// Adapted from audit H/render and H/pixels. Metadata locates the mesh only.
// Read the actual VAO after draw. Freeze just its color buffer, never the app's probe.
import { check, sample } from "./gc43-contract.mjs";

export async function installDraw(page) {
  await page.evaluate(async () => {
    if (window.gcDraw) return;
    const url = name => performance.getEntriesByType("resource").find(e => e.name.includes("/deps/" + name + ".js")).name;
    const fiber = await import(url("@react-three_fiber"));
    const T = await import(url("three"));
    const canvas = document.querySelector(".scene-stage canvas");
    const store = fiber._roots.get(canvas).store;
    const renderer = store.getState().gl, gl = renderer.getContext();
    const draw = renderer.renderBufferDirect.bind(renderer), render = renderer.render.bind(renderer);
    let mesh, point, targetBuffer;
    const probe = window.gcDraw = { freeze: false, blocked: 0 };
    const write = gl.bufferSubData.bind(gl);
    gl.bufferSubData = (target, ...args) => {
      if (probe.freeze && targetBuffer && target === gl.ARRAY_BUFFER &&
          gl.getParameter(gl.ARRAY_BUFFER_BINDING) === targetBuffer) {
        probe.blocked++;
        return;
      }
      return write(target, ...args);
    };
    renderer.renderBufferDirect = (...args) => {
      const result = draw(...args);
      const obj = args[4], request = probe.request;
      if (!request || obj.userData.gcNav?.id !== request.id || !obj.isInstancedMesh) return result;
      const i = request.i;
      const program = gl.getParameter(gl.CURRENT_PROGRAM);
      const index = gl.getAttribLocation(program, "instanceColor");
      if (index < 0 || !gl.getVertexAttrib(index, gl.VERTEX_ATTRIB_ARRAY_ENABLED) || i >= obj.count) return result;
      const buffer = gl.getVertexAttrib(index, gl.VERTEX_ATTRIB_ARRAY_BUFFER_BINDING);
      const stride = gl.getVertexAttrib(index, gl.VERTEX_ATTRIB_ARRAY_STRIDE) || 12;
      const offset = gl.getVertexAttribOffset(index, gl.VERTEX_ATTRIB_ARRAY_POINTER);
      const saved = gl.getParameter(gl.ARRAY_BUFFER_BINDING);
      const rgb = new Float32Array(3);
      try {
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.getBufferSubData(gl.ARRAY_BUFFER, offset + stride * i, rgb);
      } finally { gl.bindBuffer(gl.ARRAY_BUFFER, saved); }
      const matrix = new T.Matrix4();
      obj.getMatrixAt(i, matrix);
      const v = new T.Vector3().setFromMatrixPosition(matrix).applyMatrix4(obj.matrixWorld).project(args[0]);
      const xy = [Math.floor((v.x + 1) * canvas.width / 2), Math.floor((v.y + 1) * canvas.height / 2)];
      point = { xy, rgb: [...rgb], count: obj.count, blocked: probe.blocked, same: buffer === targetBuffer };
      mesh = obj;
      if (!probe.freeze) targetBuffer = buffer;
      return result;
    };
    renderer.render = (scene, camera) => {
      const result = render(scene, camera);
      if (!probe.request || scene !== store.getState().scene) return result;
      probe.request = null;
      probe.result = null;
      if (!point) return result;
      const [x, y] = point.xy;
      const target = new T.WebGLRenderTarget(canvas.width, canvas.height);
      const previous = renderer.getRenderTarget();
      try {
        if (x >= 0 && y >= 0 && x < canvas.width && y < canvas.height && !gl.isContextLost()) {
          const pixel = new Uint8Array(4);
          gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
          point.visible = [...pixel];
          renderer.setRenderTarget(target);
          renderer.clear();
          render(mesh, camera);
          renderer.readRenderTargetPixels(target, x, y, 1, 1, pixel);
          point.isolated = [...pixel];
          point.error = gl.getError();
          probe.result = point;
        }
      } finally {
        renderer.setRenderTarget(previous);
        target.dispose();
        point = mesh = null;
      }
      return result;
    };
  });
}

export async function readDraw(page, id = "term/x", i = 3) {
  await page.evaluate(request => { window.gcDraw.request = request; }, { id, i });
  await page.waitForFunction(() => !window.gcDraw.request, null, { timeout: 10000 });
  const point = sample(await page.evaluate(() => window.gcDraw.result), "draw " + id);
  if (point.error) throw new Error("GL read error " + point.error);
  return point;
}

// H/pixels: L2 Wo input scale and palette, 35% highlight at selected i.
export function termColor(x) {
  sample(x, "oracle.x");
  const t = Math.log1p(40 * Math.min(1, Math.abs(x) / 0.6062276209938133)) / Math.log(41);
  return (x < 0 ? [0.984, 0.749, 0.141] : [0.176, 0.831, 0.749])
    .map(c => c * (0.18 + 0.82 * t) * 0.65 + 0.35);
}

export function checkDraw(point, x) {
  check("gpu.instances", point.count, 64);
  const color = termColor(x);
  for (const [i, v] of color.entries()) {
    check("gpu.buffer." + i, point.rgb[i], v, 1e-5);
    check("gpu.isolated." + i, point.isolated[i], 255 * v, 2);
    const srgb = v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055;
    check("gpu.visible." + i, point.visible[i], 255 * srgb, 2);
  }
}

export function checkFreeze(before, frozen, restored, x) {
  checkDraw(restored, x);
  check("blocked GL write", frozen.blocked > before.blocked, true);
  check("same GL buffer", frozen.same, true);
  check("stale RGB", frozen.rgb, before.rgb);
  check("stale pixel", frozen.visible, before.visible);
  check("stale isolated pixel", frozen.isolated, before.isolated);
  check("distinct pixels", restored.visible[0] !== before.visible[0], true);
}
