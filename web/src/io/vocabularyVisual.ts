import { Color } from "three";
import type { VocabularyEntry } from "./vocabulary";
import type { VocabularyUsageMaps } from "./vocabularyFilter";

export const CLASS_HEX: Record<VocabularyEntry["tokenClass"], string> = {
  special: "#c4b5fd",
  byte: "#fb923c",
  normal: "#38bdf8",
};

export const MEMBER_GLOW = {
  both: "#f8fafc",
  A: "#2dd4bf",
  B: "#fbbf24",
  none: "#64748b",
} as const;

export type TokenMembership = keyof typeof MEMBER_GLOW;

const _core = new Color();
const _glow = new Color();

export function tokenMembership(
  id: number,
  usage: VocabularyUsageMaps,
  idsA: readonly number[] | null,
  idsB: readonly number[] | null,
): TokenMembership {
  const inA = idsA ? usage[0].has(id) : false;
  const inB = idsB ? usage[1].has(id) : false;
  if (inA && inB) return "both";
  if (inA) return "A";
  if (inB) return "B";
  return "none";
}

export function tokenRadius(
  membership: TokenMembership,
  match: boolean,
  selected: boolean,
  hovered: boolean,
  searching: boolean,
): number {
  let r = membership === "none" ? 0.046 : membership === "both" ? 0.062 : 0.056;
  if (!match) r *= 0.78;
  else if (searching) r *= 1.12;
  if (selected) r *= 1.22;
  else if (hovered) r *= 1.1;
  return r;
}

/** Class hue on the core; membership is carried by glow, not by replacing the class color. */
export function paintTokenCore(
  entry: VocabularyEntry,
  membership: TokenMembership,
  match: boolean,
  selected: boolean,
  hovered: boolean,
  searching: boolean,
): Color {
  _core.set(CLASS_HEX[entry.tokenClass]);
  if (!match) _core.multiplyScalar(0.38);
  else if (membership === "none") _core.multiplyScalar(0.82);
  else if (searching) _core.offsetHSL(0, 0.04, 0.06);
  if (hovered && !selected) _core.offsetHSL(0, 0, 0.08);
  if (selected) _core.offsetHSL(0, 0, 0.1);
  return _core;
}

export function paintTokenGlow(
  membership: TokenMembership,
  match: boolean,
  selected: boolean,
): Color {
  _glow.set(MEMBER_GLOW[membership]);
  if (!match) _glow.multiplyScalar(0.16);
  else if (membership === "none") _glow.multiplyScalar(0.35);
  else if (selected) _glow.multiplyScalar(membership === "both" ? 0.42 : 0.55);
  else _glow.multiplyScalar(0.62);
  return _glow;
}

export function colorLuminance(c: Color): number {
  return 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
}
