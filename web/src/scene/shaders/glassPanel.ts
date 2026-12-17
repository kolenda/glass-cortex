export const glassPanelVertex = /* glsl */ `
varying vec3 vNormalW;
varying vec3 vViewDir;
varying vec2 vUv;
void main() {
  vUv = uv;
  vec4 wpos = modelMatrix * vec4(position, 1.0);
  vec4 mv = viewMatrix * wpos;
  vNormalW = normalize(normalMatrix * normal);
  vViewDir = normalize(-mv.xyz);
  gl_Position = projectionMatrix * mv;
}
`;

export const glassPanelFragment = /* glsl */ `
precision highp float;
uniform vec3 uTint;
uniform float uOpacity;
uniform float uFresnelPower;
uniform float uFresnelIntensity;
uniform vec3 uEdgeColor;
uniform float uEdgeBrightness;
uniform float uEdgeWidth;
uniform float uReflection;
uniform float uActive;
uniform float uCornerRadius;
varying vec3 vNormalW;
varying vec3 vViewDir;
varying vec2 vUv;

float roundedBox(vec2 p, vec2 b, float r) {
  vec2 q = abs(p) - b + vec2(r);
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

void main() {
  vec2 p = vUv * 2.0 - 1.0;
  float d = roundedBox(p, vec2(1.0), uCornerRadius);
  float edge = 1.0 - smoothstep(0.0, max(fwidth(d), uEdgeWidth * 0.45), abs(d));
  if (d > 0.0) discard;

  vec3 n = normalize(vNormalW);
  float ndv = abs(dot(n, normalize(vViewDir)));
  float fresnel = pow(1.0 - ndv, uFresnelPower) * uFresnelIntensity;
  vec3 col = uTint * 0.22 + fresnel * vec3(0.45, 0.65, 0.95) * uReflection;
  col += edge * uEdgeColor * uEdgeBrightness * (0.55 + uActive * 0.35);
  float alpha = uOpacity + fresnel * 0.12 + edge * 0.3 + uActive * 0.06;
  gl_FragColor = vec4(col, clamp(alpha, 0.03, 0.4));
  #include <colorspace_fragment>
}
`;