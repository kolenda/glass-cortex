import type { FiberProfile, MappingMode } from "./renderSettings";

export function mapVisualStrength(vis: number, mode: MappingMode, gamma: number): number {
  let v = Math.max(0, Math.min(1, vis));
  if (mode === "sqrt") v = Math.sqrt(v);
  if (mode === "log") v = Math.log1p(40 * v) / Math.log1p(40);
  if (gamma !== 1) v = Math.pow(v, gamma);
  return v;
}

export function profilePx(vis: number, profile: FiberProfile): { corePx: number; glowPx: number } {
  const v = mapVisualStrength(vis, profile.mappingMode, profile.strengthGamma);
  return {
    corePx: profile.coreWidthPx + v * profile.widthVisGain,
    glowPx: profile.glowWidthPx + v * profile.glowVisGain,
  };
}