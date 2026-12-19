/** GC.4.3F — GPU upload gate, transition clock, and post-draw probe. */

export const ATTENTION_CAPACITY = 512;
export const LINEAR_TERM_CAPACITY = 512;
export const MATRIX_CELL_CAP = 8192;

export type LiveGpuClock = {
  playback: "paused" | "playing" | "scrubbing";
  rate: number;
  k: number | null;
  reducedMotion?: boolean;
};

export type Lod34GpuSample = {
  frameId: number | null;
  frozen: boolean;
  lod: 3 | 4 | null;
  weight: number | null;
  x: number | null;
  y: number | null;
  c: number | null;
  prefix: number | null;
  result: number | null;
  weightIntensity: number | null;
  xIntensity: number | null;
  yIntensity: number | null;
  cIntensity: number | null;
  weightSign: number | null;
  xSign: number | null;
  ySign: number | null;
  cSign: number | null;
  instance: number | null;
  scaleM: number | null;
  mix: number;
};

const probe: Lod34GpuSample = {
  frameId: null,
  frozen: false,
  lod: null,
  weight: null,
  x: null,
  y: null,
  c: null,
  prefix: null,
  result: null,
  weightIntensity: null,
  xIntensity: null,
  yIntensity: null,
  cIntensity: null,
  weightSign: null,
  xSign: null,
  ySign: null,
  cSign: null,
  instance: null,
  scaleM: null,
  mix: 1,
};

let frozen = false;
let lastK: number | null = null;
let lastPlayback: LiveGpuClock["playback"] = "paused";

export function setGpuUploadFrozen(value: boolean): void {
  frozen = value;
  probe.frozen = value;
  if (typeof window !== "undefined") {
    (window as Window & { __gcFreezeGpuUpload?: boolean }).__gcFreezeGpuUpload = value;
  }
}

export function gpuUploadFrozen(): boolean {
  if (typeof window !== "undefined") {
    const flag = (window as Window & { __gcFreezeGpuUpload?: boolean }).__gcFreezeGpuUpload;
    if (typeof flag === "boolean") frozen = flag;
  }
  probe.frozen = frozen;
  return frozen;
}

export function transitionMs(rate: number): number {
  const r = Number.isFinite(rate) && rate > 0 ? rate : 2;
  return Math.min(180, 0.7 * (1000 / r));
}

export function shouldInterpolate(clock: LiveGpuClock, nextK: number | null): boolean {
  if (clock.reducedMotion) return false;
  if (clock.playback !== "playing") return false;
  if (lastPlayback !== "playing") return false;
  if (nextK == null || lastK == null) return false;
  return nextK === lastK + 1;
}

export function noteClock(clock: LiveGpuClock, nextK: number | null): void {
  lastK = nextK;
  lastPlayback = clock.playback;
}

export function lod34Probe(): Lod34GpuSample {
  return { ...probe, frozen: gpuUploadFrozen() };
}

export function publishLod34Probe(patch: Partial<Lod34GpuSample>): void {
  Object.assign(probe, patch);
  probe.frozen = gpuUploadFrozen();
  if (typeof window !== "undefined") {
    (window as Window & { __gcLod34Gpu?: () => Lod34GpuSample }).__gcLod34Gpu = lod34Probe;
  }
}

export function mixIntensity(from: number, to: number, t: number): number {
  const u = Math.max(0, Math.min(1, t));
  return from + (to - from) * u;
}

export function installLiveGpuWindowApi(): void {
  if (typeof window === "undefined") return;
  const w = window as Window & {
    __gcFreezeGpuUpload?: boolean;
    __gcLod34Gpu?: () => Lod34GpuSample;
    __gcSetFreezeGpuUpload?: (v: boolean) => void;
  };
  w.__gcLod34Gpu = lod34Probe;
  w.__gcSetFreezeGpuUpload = setGpuUploadFrozen;
  if (typeof w.__gcFreezeGpuUpload !== "boolean") w.__gcFreezeGpuUpload = false;
}
