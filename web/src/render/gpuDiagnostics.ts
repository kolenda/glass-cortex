import type { WebGLRenderer } from "three";

export type GpuDiagnosticsState = {
  sampling: boolean;
  ready: boolean;
  vendor: string;
  renderer: string;
  webglVersion: string;
  requestedPowerPreference: string;
  contextAttributes: string;
  fps: number;
  frameMs: number;
  frameMsAvg: number;
  frameMsP95: number;
  drawCalls: number;
  triangles: number;
  geometries: number;
  textures: number;
  canvasWidth: number;
  canvasHeight: number;
  dpr: number;
};

const UNAVAILABLE = "unavailable";

export const REQUESTED_POWER_PREFERENCE = "high-performance";

const FRAME_HISTORY_LEN = 120;
const frameMsHistory: number[] = [];

export const gpuDiagnostics: GpuDiagnosticsState = {
  sampling: false,
  ready: false,
  vendor: UNAVAILABLE,
  renderer: UNAVAILABLE,
  webglVersion: UNAVAILABLE,
  requestedPowerPreference: REQUESTED_POWER_PREFERENCE,
  contextAttributes: "",
  fps: 0,
  frameMs: 0,
  frameMsAvg: 0,
  frameMsP95: 0,
  drawCalls: 0,
  triangles: 0,
  geometries: 0,
  textures: 0,
  canvasWidth: 0,
  canvasHeight: 0,
  dpr: 1,
};

function percentile(samples: number[], p: number): number {
  if (samples.length === 0) return 0;
  const sorted = [...samples].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.ceil(p * sorted.length) - 1);
  return sorted[Math.max(0, idx)];
}

function pushFrameMs(ms: number): void {
  frameMsHistory.push(ms);
  if (frameMsHistory.length > FRAME_HISTORY_LEN) frameMsHistory.shift();
  const sum = frameMsHistory.reduce((a, b) => a + b, 0);
  gpuDiagnostics.frameMsAvg = sum / frameMsHistory.length;
  gpuDiagnostics.frameMsP95 = percentile(frameMsHistory, 0.95);
}

export function setGpuDiagnosticsSampling(active: boolean): void {
  gpuDiagnostics.sampling = active;
  if (!active) {
    frameMsHistory.length = 0;
    gpuDiagnostics.frameMsAvg = 0;
    gpuDiagnostics.frameMsP95 = 0;
  }
}

export function collectStaticGpuDiagnostics(gl: WebGLRenderer): void {
  if (gpuDiagnostics.ready) return;

  const ctx = gl.getContext();
  gpuDiagnostics.requestedPowerPreference = REQUESTED_POWER_PREFERENCE;
  gpuDiagnostics.webglVersion = gl.capabilities.isWebGL2 ? "WebGL 2.0" : "WebGL 1.0";
  gpuDiagnostics.dpr = gl.getPixelRatio();

  const attrs = ctx.getContextAttributes();
  gpuDiagnostics.contextAttributes = attrs ? JSON.stringify(attrs) : UNAVAILABLE;

  const ext = ctx.getExtension("WEBGL_debug_renderer_info");
  if (ext) {
    gpuDiagnostics.vendor = String(ctx.getParameter(ext.UNMASKED_VENDOR_WEBGL) ?? UNAVAILABLE);
    gpuDiagnostics.renderer = String(ctx.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? UNAVAILABLE);
  } else {
    gpuDiagnostics.vendor = UNAVAILABLE;
    gpuDiagnostics.renderer = UNAVAILABLE;
  }

  gpuDiagnostics.ready = true;
}

export function updateGpuDiagnosticsPerf(gl: WebGLRenderer, deltaSec: number): void {
  const frameMs = deltaSec * 1000;
  gpuDiagnostics.fps = 1 / Math.max(deltaSec, 1e-6);
  gpuDiagnostics.frameMs = frameMs;
  pushFrameMs(frameMs);

  gpuDiagnostics.drawCalls = gl.info.render.calls;
  gpuDiagnostics.triangles = gl.info.render.triangles;
  gpuDiagnostics.geometries = gl.info.memory.geometries;
  gpuDiagnostics.textures = gl.info.memory.textures;

  const el = gl.domElement;
  gpuDiagnostics.canvasWidth = el.width;
  gpuDiagnostics.canvasHeight = el.height;
  gpuDiagnostics.dpr = gl.getPixelRatio();
}