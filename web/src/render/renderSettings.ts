export const RENDER_SETTINGS_VERSION = 2;
export const STORAGE_KEY = "glasscortex.renderSettings.v2";
export const PRESETS_KEY = "glasscortex.renderPresets.v1";

export type MappingMode = "linear" | "sqrt" | "log";
export type ToneMappingMode = "none" | "aces";

export type FiberProfile = {
  coreWidthPx: number;
  widthVisGain: number;
  coreBright: number;
  coreOpacity: number;
  glowWidthPx: number;
  glowVisGain: number;
  glowIntensity: number;
  glowFalloff: number;
  minBright: number;
  maxBright: number;
  strengthGamma: number;
  mappingMode: MappingMode;
  additive: boolean;
};

export type RenderSettings = {
  version: number;
  camera: {
    fov: number;
    distance: number;
    yawDeg: number;
    pitchDeg: number;
    targetX: number;
    targetY: number;
    targetZ: number;
    autoFitPadding: number;
    useManual: boolean;
  };
  panels: {
    width: number;
    height: number;
    spacingX: number;
    zDelta: number;
    rotationsDeg: [number, number, number, number, number];
    /** When true, all layers share the same YZ plane orientation; ignores per-layer fan. */
    parallelLayers: boolean;
    thickness: number;
    cornerRadius: number;
  };
  glass: {
    baseColor: string;
    opacity: number;
    fresnelPower: number;
    fresnelIntensity: number;
    edgeColor: string;
    edgeBrightness: number;
    edgeWidth: number;
    reflectionIntensity: number;
    depthWrite: boolean;
    depthTest: boolean;
  };
  fibers: {
    overview: FiberProfile;
    selection: FiberProfile;
    background: FiberProfile;
    curvature: number;
    bundleStrength: number;
    bundleSpread: number;
    incomingColor: string;
    outgoingColor: string;
    depthTest: boolean;
    animSpeed: number;
    animIntensity: number;
  };
  nodes: {
    radius: number;
    baseColor: string;
    emissive: number;
    haloRadius: number;
    haloIntensity: number;
    selectedSize: number;
    selectedBright: number;
    ringInner: number;
    ringOuter: number;
    inactiveOpacity: number;
  };
  environment: {
    background: string;
    fogNear: number;
    fogFar: number;
    ambient: number;
    dirIntensity: number;
    dirColor: string;
    dirX: number;
    dirY: number;
    dirZ: number;
    exposure: number;
    toneMapping: ToneMappingMode;
    gridVisible: boolean;
    gridOpacity: number;
    floorVisible: boolean;
  };
  pixelRatio: number;
  pixelRatioMax: number;
  showStats: boolean;
};

function fiberProfile(partial: Partial<FiberProfile> & Pick<FiberProfile, "coreWidthPx" | "glowWidthPx">): FiberProfile {
  return {
    widthVisGain: 0.8,
    coreBright: 0.5,
    coreOpacity: 0.4,
    glowVisGain: 1.2,
    glowIntensity: 0.45,
    glowFalloff: 2.2,
    minBright: 0.02,
    maxBright: 1.8,
    strengthGamma: 1,
    mappingMode: "log",
    additive: true,
    ...partial,
  };
}

/** Tuned starting point: overview dimmer, selection readable. */
export const DEFAULT_RENDER_SETTINGS: RenderSettings = {
  version: RENDER_SETTINGS_VERSION,
  camera: {
    fov: 19,
    distance: 14,
    yawDeg: -32,
    pitchDeg: 12,
    targetX: 0,
    targetY: 0,
    targetZ: 0,
    autoFitPadding: 0.9,
    useManual: false,
  },
  panels: {
    width: 2.24,
    height: 3.32,
    spacingX: 2.03,
    zDelta: 0,
    rotationsDeg: [0, 0, 0, 0, 0],
    parallelLayers: true,
    thickness: 0.07,
    cornerRadius: 0.1,
  },
  glass: {
    baseColor: "#1a2a3a",
    opacity: 0.12,
    fresnelPower: 2.8,
    fresnelIntensity: 0.35,
    edgeColor: "#88ccff",
    edgeBrightness: 0.55,
    edgeWidth: 0.08,
    reflectionIntensity: 0.25,
    depthWrite: false,
    depthTest: true,
  },
  fibers: {
    overview: fiberProfile({
      coreWidthPx: 0.35,
      widthVisGain: 0.55,
      coreBright: 0.42,
      coreOpacity: 0.32,
      glowWidthPx: 1.0,
      glowVisGain: 1.0,
      glowIntensity: 0.35,
      glowFalloff: 2.4,
      maxBright: 1.1,
      strengthGamma: 2.4,
      additive: true,
    }),
    selection: fiberProfile({
      coreWidthPx: 1.2,
      widthVisGain: 1.0,
      coreBright: 1.1,
      coreOpacity: 0.85,
      glowWidthPx: 3.5,
      glowVisGain: 2.0,
      glowIntensity: 0.9,
      glowFalloff: 2.0,
      maxBright: 1.2,
      strengthGamma: 2.2,
      additive: true,
    }),
    background: fiberProfile({
      coreWidthPx: 0.12,
      widthVisGain: 0.2,
      coreBright: 0.08,
      coreOpacity: 0.15,
      glowWidthPx: 0.35,
      glowVisGain: 0.4,
      glowIntensity: 0.12,
      glowFalloff: 3.0,
      maxBright: 0.35,
      additive: false,
    }),
    curvature: 1,
    bundleStrength: 1,
    bundleSpread: 1,
    incomingColor: "#2dd4bf",
    outgoingColor: "#fbbf24",
    depthTest: true,
    animSpeed: 3,
    animIntensity: 0.12,
  },
  nodes: {
    radius: 0.055,
    baseColor: "#8fa8bc",
    emissive: 1,
    haloRadius: 1.8,
    haloIntensity: 0.35,
    selectedSize: 0.12,
    selectedBright: 1.4,
    ringInner: 0.11,
    ringOuter: 0.15,
    inactiveOpacity: 0.55,
  },
  environment: {
    background: "#040810",
    fogNear: 14,
    fogFar: 42,
    ambient: 0.12,
    dirIntensity: 0,
    dirColor: "#c8dcff",
    dirX: 5,
    dirY: 7,
    dirZ: 10,
    exposure: 1,
    toneMapping: "none",
    gridVisible: true,
    gridOpacity: 0.35,
    floorVisible: true,
  },
  pixelRatio: 1,
  pixelRatioMax: 1.5,
  showStats: false,
};

/** Reference snapshot approximating GC.2.2 shipped look. */
export const PRESET_GC22_REFERENCE: RenderSettings = structuredClone({
  ...DEFAULT_RENDER_SETTINGS,
  panels: {
    ...DEFAULT_RENDER_SETTINGS.panels,
    parallelLayers: false,
    zDelta: 0.61,
    rotationsDeg: [64, 65, 63, 59, -66],
  },
  fibers: {
    ...DEFAULT_RENDER_SETTINGS.fibers,
    overview: fiberProfile({
      coreWidthPx: 1.1,
      widthVisGain: 1.0,
      coreBright: 0.75,
      coreOpacity: 0.55,
      glowWidthPx: 4.2,
      glowVisGain: 2.0,
      glowIntensity: 0.55,
      additive: true,
    }),
    selection: fiberProfile({
      coreWidthPx: 1.9,
      widthVisGain: 1.5,
      coreBright: 1.25,
      coreOpacity: 0.9,
      glowWidthPx: 6,
      glowVisGain: 2.8,
      glowIntensity: 0.95,
      additive: true,
    }),
    background: fiberProfile({
      coreWidthPx: 0.25,
      widthVisGain: 0.3,
      coreBright: 0.15,
      coreOpacity: 0.2,
      glowWidthPx: 0.6,
      glowIntensity: 0.15,
      additive: false,
    }),
  },
});

export function cloneSettings(s: RenderSettings): RenderSettings {
  return structuredClone(s);
}

/** XY panels with zero fan and zero Z stagger read as one wall, not five YZ slabs. */
export function isDegenerateWallLayout(s: RenderSettings): boolean {
  if (s.panels.parallelLayers !== false) return false;
  const flat = s.panels.rotationsDeg.every((deg) => Math.abs(deg) < 0.5);
  return flat && Math.abs(s.panels.zDelta) < 1e-6;
}

export function normalizePanelLayout(s: RenderSettings): void {
  if (s.panels.parallelLayers === false && !isDegenerateWallLayout(s)) return;
  s.panels.parallelLayers = true;
  s.panels.rotationsDeg = [0, 0, 0, 0, 0];
}

export function normalizeCameraForParallel(s: RenderSettings): void {
  if (!s.camera.useManual && s.camera.yawDeg === 0 && s.panels.parallelLayers) {
    s.camera.yawDeg = DEFAULT_RENDER_SETTINGS.camera.yawDeg;
  }
}

export function validateImport(raw: unknown): RenderSettings | null {
  if (!raw || typeof raw !== "object") return null;
  const o = raw as Record<string, unknown>;
  const ver = o.version;
  if (ver !== 1 && ver !== RENDER_SETTINGS_VERSION) return null;
  const merged = mergeSettings(DEFAULT_RENDER_SETTINGS, o as Partial<RenderSettings>);
  normalizePanelLayout(merged);
  normalizeCameraForParallel(merged);
  merged.version = RENDER_SETTINGS_VERSION;
  return merged;
}

export function mergeSettings(base: RenderSettings, partial: Partial<RenderSettings>): RenderSettings {
  const out = cloneSettings(base);
  if (partial.camera) Object.assign(out.camera, partial.camera);
  if (partial.panels) Object.assign(out.panels, partial.panels);
  if (partial.glass) Object.assign(out.glass, partial.glass);
  if (partial.nodes) Object.assign(out.nodes, partial.nodes);
  if (partial.environment) Object.assign(out.environment, partial.environment);
  if (partial.fibers) {
    if (partial.fibers.overview) Object.assign(out.fibers.overview, partial.fibers.overview);
    if (partial.fibers.selection) Object.assign(out.fibers.selection, partial.fibers.selection);
    if (partial.fibers.background) Object.assign(out.fibers.background, partial.fibers.background);
    const { overview, selection, background, ...rest } = partial.fibers;
    Object.assign(out.fibers, rest);
  }
  if (partial.pixelRatio !== undefined) out.pixelRatio = partial.pixelRatio;
  if (partial.pixelRatioMax !== undefined) out.pixelRatioMax = partial.pixelRatioMax;
  if (partial.showStats !== undefined) out.showStats = partial.showStats;
  out.version = RENDER_SETTINGS_VERSION;
  return out;
}