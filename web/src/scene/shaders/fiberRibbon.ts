export const FIBER_SEGMENTS = 16;

export const fiberVertex = /* glsl */ `
precision highp float;
attribute vec3 iStart;
attribute vec3 iControl;
attribute vec3 iEnd;
attribute vec4 iStyle;
uniform vec2 uResolution;
uniform float uTime;
uniform float uAnimate;
uniform float uAnimIntensity;
uniform float uAnimSpeed;
uniform float uCoreWidthPx;
uniform float uGlowWidthPx;
uniform float uWidthVisGain;
uniform float uGlowVisGain;
uniform float uStrengthGamma;
uniform float uMapping;
varying float vSide;
varying float vRole;
varying float vSign;
varying float vVis;
varying float vCorePx;
varying float vGlowPx;

vec3 bezier(float t) {
  float u = 1.0 - t;
  return u*u*iStart + 2.0*u*t*iControl + t*t*iEnd;
}

vec3 bezierTan(float t) {
  float u = 1.0 - t;
  return 2.0*u*(iControl - iStart) + 2.0*t*(iEnd - iControl);
}

void main() {
  float t = position.x;
  vSide = position.y;
  vec3 p = bezier(t);
  vec3 tanv = bezierTan(t);
  float tl = length(tanv);
  if (tl < 1e-7) tanv = vec3(0.0, 1.0, 0.0);
  else tanv /= tl;

  float vis = clamp(iStyle.x, 0.0, 1.0);
  if (uMapping > 1.5) vis = log(1.0 + 40.0 * vis) / log(41.0);
  else if (uMapping > 0.5) vis = sqrt(vis);
  if (uStrengthGamma != 1.0) vis = pow(vis, uStrengthGamma);
  vVis = vis;
  vCorePx = uCoreWidthPx + vis * uWidthVisGain;
  vGlowPx = uGlowWidthPx + vis * uGlowVisGain;

  vec4 clip = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
  vec4 clip2 = projectionMatrix * modelViewMatrix * vec4(p + tanv * 0.035, 1.0);
  vec2 ndc0 = clip.xy / max(clip.w, 1e-4);
  vec2 ndc1 = clip2.xy / max(clip2.w, 1e-4);
  vec2 dir = (ndc1 - ndc0) * uResolution;
  float dl = length(dir);
  if (dl < 1e-5) dir = vec2(1.0, 0.0);
  else dir /= dl;
  vec2 perp = vec2(-dir.y, dir.x);

  vRole = iStyle.z;
  vSign = iStyle.w;
  if (uAnimate > 0.5 && vRole > 1.5) {
    vCorePx *= 1.0 + uAnimIntensity * sin(uTime * uAnimSpeed + t * 14.0);
  }
  vec2 offset = perp * vSide * (vCorePx + vGlowPx) * 2.0 / uResolution;
  clip.xy += offset * clip.w;
  gl_Position = clip;
}
`;

export const fiberFragment = /* glsl */ `
precision highp float;
varying float vSide;
varying float vRole;
varying float vSign;
varying float vVis;
varying float vCorePx;
varying float vGlowPx;
uniform vec3 uColNormalPos;
uniform vec3 uColNormalNeg;
uniform vec3 uColIncoming;
uniform vec3 uColOutgoing;
uniform vec3 uColBg;
uniform float uCoreBright;
uniform float uCoreOpacity;
uniform float uGlowIntensity;
uniform float uGlowFalloff;
uniform float uMinBright;
uniform float uMaxBright;
uniform float uExposure;

void main() {
  vec3 col = mix(uColNormalNeg, uColNormalPos, step(0.0, vSign));
  if (vRole > 1.5 && vRole < 2.5) col = uColIncoming;
  else if (vRole > 2.5) col = uColOutgoing;
  else if (vRole < 0.5) col = uColBg;

  if (vVis <= 0.0) discard;
  float d = abs(vSide) * (vCorePx + vGlowPx);
  float core = 1.0 - smoothstep(max(0.0, vCorePx - 0.5), vCorePx + 0.5, d);
  float halo = vGlowPx > 0.0 ? exp(-d * uGlowFalloff / vGlowPx) * uGlowIntensity : 0.0;
  float energy = (core * uCoreBright * uCoreOpacity + halo)
               * mix(uMinBright, uMaxBright, vVis) * uExposure;
  float brightness = energy / (1.0 + energy);
  gl_FragColor = vec4(col, 1.0);
  #include <colorspace_fragment>
  gl_FragColor = vec4(gl_FragColor.rgb * brightness, brightness);
}
`;