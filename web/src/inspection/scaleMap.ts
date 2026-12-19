/** Fixed visual mapping for GC.4.3E. One CPU transfer; shaders do not rescale. */

export const SCALE_EPS = 1e-8;

export function rmsOf(values: ArrayLike<number> | null | undefined): number | null {
  if (!values || values.length === 0) return null;
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    const v = Number(values[i]);
    if (!Number.isFinite(v)) return null;
    sum += v * v;
  }
  return Math.sqrt(sum / values.length);
}

export function maxAbsOf(values: ArrayLike<number> | null | undefined): number | null {
  if (!values || values.length === 0) return null;
  let m = 0;
  for (let i = 0; i < values.length; i++) {
    const v = Number(values[i]);
    if (!Number.isFinite(v)) return null;
    m = Math.max(m, Math.abs(v));
  }
  return m;
}

/** u = log1p(40 · min(1, |v| / max(M, 1e-8))) / log(41). Zero stays zero. */
export function scaleIntensity(value: number, M: number): number {
  if (!Number.isFinite(value) || value === 0) return 0;
  const cap = Math.max(M, SCALE_EPS);
  const r = Math.min(1, Math.abs(value) / cap);
  return Math.log1p(40 * r) / Math.log(41);
}

export function exceedsScale(value: number, M: number): boolean {
  return Number.isFinite(value) && Math.abs(value) > Math.max(M, SCALE_EPS);
}

export const SIGNED_POS = { r: 0.176, g: 0.831, b: 0.749 }; // turquoise
export const SIGNED_NEG = { r: 0.984, g: 0.749, b: 0.141 }; // amber
export const RMS_COLOR = { r: 0.494, g: 0.827, b: 0.988 };
export const MISSING_COLOR = { r: 0.45, g: 0.48, b: 0.52 };

export function signedRgb(value: number, intensity: number): [number, number, number] {
  if (intensity <= 0) return [0.08, 0.1, 0.14];
  const base = value >= 0 ? SIGNED_POS : SIGNED_NEG;
  const lift = 0.18 + 0.82 * intensity;
  return [base.r * lift, base.g * lift, base.b * lift];
}

export function rmsRgb(intensity: number): [number, number, number] {
  if (intensity <= 0) return [0.08, 0.1, 0.14];
  const lift = 0.2 + 0.8 * intensity;
  return [RMS_COLOR.r * lift, RMS_COLOR.g * lift, RMS_COLOR.b * lift];
}

export function legendStops(M: number, signed: boolean): { t: number; value: number; label: string }[] {
  const marks = signed ? [-1, -0.5, 0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1];
  return marks.map((t) => {
    const value = signed ? t * M : t * M;
    return { t: signed ? (t + 1) / 2 : t, value, label: formatScaleTick(value) };
  });
}

export function formatScaleTick(v: number): string {
  if (!Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 100) return v.toFixed(1);
  if (a >= 1) return v.toFixed(3).replace(/\.?0+$/, "");
  if (a >= 0.001) return v.toFixed(4).replace(/\.?0+$/, "");
  return v.toExponential(2);
}
