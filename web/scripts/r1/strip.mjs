// Adapted from audit H/render and H/pixels. Metadata locates the mesh only.
// Read the actual VAO after draw. Freeze just its color buffer, never the app's probe.
import { sample } from "../gc43-contract.mjs";
export async function installDraw(page) {
  await page.evaluate(async () => {
    if (window.gcDraw) return;
    const url = name => performance.getEntriesByType("resource").find(e => e.name.includes("/deps/" + name + ".js")).name;
    const fiber = await import(url("@react-three_fiber"));
    const T = await import(url("three"));
    const canvas = document.querySelector(".scene-stage canvas");
    const store = fiber._roots.get(canvas).store;
    const renderer = store.getState().gl,
      gl = renderer.getContext();
    const draw = renderer.renderBufferDirect.bind(renderer),
      render = renderer.render.bind(renderer);
    let mesh, point, targetBuffer;
    const probe = window.gcDraw = {
      freeze: false,
      blocked: 0
    };
    const write = gl.bufferSubData.bind(gl);
    gl.bufferSubData = (target, ...args) => {
      if (probe.freeze && targetBuffer && target === gl.ARRAY_BUFFER && gl.getParameter(gl.ARRAY_BUFFER_BINDING) === targetBuffer) {
        probe.blocked++;
        return;
      }
      return write(target, ...args);
    };
    renderer.renderBufferDirect = (...args) => {
      const result = draw(...args);
      const obj = args[4],
        request = probe.request;
      const term = probe.monitor && obj.userData.gcNav?.id === 'term/x';
      const outline = request && obj.material?.side === T.BackSide && obj.count === 64;
      if ((term || outline) && obj.isInstancedMesh) {
        const axis = Math.abs(obj.instanceMatrix.array[13] - obj.instanceMatrix.array[29]) < .0001 ? 'x' : 'y';
        const index = term || axis === 'x' ? 3 : 28;
        const loc = gl.getAttribLocation(gl.getParameter(gl.CURRENT_PROGRAM), 'instanceColor');
        if (loc < 0 || !gl.getVertexAttrib(loc, gl.VERTEX_ATTRIB_ARRAY_ENABLED) || obj.count <= 3) probe.error = "missing instanceColor";else {
          const saved = gl.getParameter(gl.ARRAY_BUFFER_BINDING),
            rgb = new Float32Array(3);
          gl.bindBuffer(gl.ARRAY_BUFFER, gl.getVertexAttrib(loc, gl.VERTEX_ATTRIB_ARRAY_BUFFER_BINDING));
          const stride = gl.getVertexAttrib(loc, gl.VERTEX_ATTRIB_ARRAY_STRIDE) || 12;
          const offset = gl.getVertexAttribOffset(loc, gl.VERTEX_ATTRIB_ARRAY_POINTER);
          gl.getBufferSubData(gl.ARRAY_BUFFER, offset + index * stride, rgb);
          gl.bindBuffer(gl.ARRAY_BUFFER, saved);
          if (term) probe.rgb = [...rgb];
          if (outline) (request.outlines ??= {})[axis] = [...rgb];
        }
      }
      if (!request || !obj.userData.gcStrip || Math.abs(obj.instanceMatrix.array[13] - obj.instanceMatrix.array[29]) > .0001 || !obj.isInstancedMesh) return result;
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
      } finally {
        gl.bindBuffer(gl.ARRAY_BUFFER, saved);
      }
      const matrix = new T.Matrix4();
      obj.getMatrixAt(i, matrix);
      const v = new T.Vector3().setFromMatrixPosition(matrix).applyMatrix4(obj.matrixWorld).project(args[0]);
      const xy = [Math.floor((v.x + 1) * canvas.width / 2), Math.floor((v.y + 1) * canvas.height / 2)];
      point = {
        xy,
        rgb: [...rgb],
        count: obj.count,
        blocked: probe.blocked,
        same: buffer === targetBuffer
      };
      mesh = obj;
      if (!probe.freeze) targetBuffer = buffer;
      return result;
    };
    renderer.render = (scene, camera) => {
      const result = render(scene, camera);
      if (probe.monitor && scene === store.getState().scene) {
        probe.monitor(probe.rgb, probe.error || gl.isContextLost() || gl.getError());
        probe.rgb = null;
      }
      if (!probe.request || scene !== store.getState().scene) return result;
      if (point) point.outlines = probe.request.outlines;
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
  await page.evaluate(request => {
    window.gcDraw.request = request;
  }, {
    id,
    i
  });
  await page.waitForFunction(() => !window.gcDraw.request, null, {
    timeout: 10000
  });
  const point = sample(await page.evaluate(() => window.gcDraw.result), "draw " + id);
  if (point.error) throw new Error("GL read error " + point.error);
  return point;
}
