import { Color } from "three";
import { scaleIntensity, signedRgb } from "../inspection/scaleMap.ts";

const _c = new Color();

export function paintSignedWeight(value: number, M: number): Color {
  const intensity = Number.isFinite(value) ? scaleIntensity(value, M) : 0;
  const rgb = signedRgb(Number.isFinite(value) ? value : 0, intensity < 0.06 ? 0 : intensity);
  _c.setRGB(rgb[0], rgb[1], rgb[2]);
  return _c.convertSRGBToLinear();
}

export function componentRadius(value: number, M: number, selected: boolean, hovered: boolean): number {
  const mag = M > 0 && Number.isFinite(value) ? Math.min(1, Math.abs(value) / M) : 0;
  let r = 0.055 + mag * 0.038;
  if (selected) r *= 1.28;
  else if (hovered) r *= 1.12;
  return r;
}

export const EMBED_HEATMAP_VERT = `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const EMBED_HEATMAP_FRAG = `
precision highp float;
uniform sampler2D uMap;
uniform float uMax;
uniform float uRow0;
uniform float uRow1;
uniform float uRows;
uniform float uCols;
uniform float uSelRowA;
uniform float uSelRowB;
uniform float uSelCol;
uniform float uHasB;
varying vec2 vUv;

float intensityOf(float v) {
  float cap = max(uMax, 1e-8);
  float r = min(1.0, abs(v) / cap);
  return log(1.0 + 40.0 * r) / log(41.0);
}

void main() {
  float span = max(1.0, uRow1 - uRow0);
  float row = uRow0 + floor((1.0 - vUv.y) * span);
  float col = floor(vUv.x * uCols);
  row = clamp(row, uRow0, uRow1 - 1.0);
  col = clamp(col, 0.0, uCols - 1.0);
  vec2 uv = vec2((col + 0.5) / uCols, (row + 0.5) / uRows);
  float v = texture2D(uMap, uv).r;
  float intensity = intensityOf(v);
  vec3 neu = vec3(0.08, 0.10, 0.14);
  vec3 pos = vec3(0.176, 0.831, 0.749);
  vec3 neg = vec3(0.984, 0.749, 0.141);
  vec3 signedCol = v >= 0.0 ? pos : neg;
  float lift = 0.18 + 0.82 * intensity;
  vec3 colr = intensity < 0.06 ? neu : signedCol * lift;
  bool rowA = abs(row - uSelRowA) < 0.5;
  bool rowB = uHasB > 0.5 && abs(row - uSelRowB) < 0.5;
  if (rowA || rowB) colr = mix(colr, vec3(0.98, 0.86, 0.42), 0.22);
  if ((rowA || rowB) && abs(col - uSelCol) < 0.5 && uSelCol >= 0.0) {
    colr = mix(colr, vec3(1.0), 0.45);
  }
  gl_FragColor = vec4(colr, 0.97);
}
`;
