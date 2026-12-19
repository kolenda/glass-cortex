/** Frozen Stories260K P99.5 profile v1. Computed offline; Play never rescales. */

export const SCALE_PROFILE_VERSION = 1;
export const SCALE_PROFILE_MODEL = "stories260K";
export const SCALE_FALLBACK_M = 1;

export type ScaleQuantity =
  | "residualSigned"
  | "residualRms"
  | "blockDeltaRms"
  | "embeddingRms"
  | "finalRms"
  | "predictionMax"
  | "predictionDelta"
  | "scoresRowRms"
  | "probsRowMax"
  | "contrib"
  | "prefix"
  | "stageRms"
  | "weight";

export const STORIES260K_SCALES_V1 = {
  version: SCALE_PROFILE_VERSION,
  model: SCALE_PROFILE_MODEL,
  schemaVersion: 2,
  residualSigned: 4.415473937988281,
  residualRms: 2.0173240021220775,
  blockDeltaRms: 1.2930888826940534,
  embeddingRms: 0.3587292903814661,
  finalRms: 2.5853712024658604,
  predictionMax: 1,
  predictionDelta: 1,
  scoresRowRms: 40.121644070927516,
  probsRowMax: 1,
  contrib: 0.13765670359134674,
  prefix: 0.7074397504329681,
  stageRms: {
    0: 1.587804118631351,
    1: 1.4568231479652167,
    2: 9.262331535343057,
    3: 9.303995729216542,
    4: 0.9171370250378817,
    5: 9.262331647718046,
    6: 9.30399596029629,
    7: 40.121644070927516,
    8: 1,
    9: 0.6062276209938133,
    10: 0.4700026469339771,
    11: 1.714962929496191,
    12: 1.0341987092198346,
    13: 1.148529700456124,
    14: 1.232933201424465,
    15: 0.8307401431458601,
    16: 1.2690598517282323,
    17: 2.0173240021220775,
  } as Record<number, number>,
  weights: {
    embed: 1.327228307723999,
    rmsAtt: 2.7929539680480957,
    wq: 1.8515630960464478,
    wk: 1.2702689170837402,
    wv: 0.4742196202278137,
    wo: 0.6179834604263306,
    rmsFfn: 1.325380802154541,
    w1: 0.7080636024475098,
    w2: 0.8855522274971008,
    w3: 0.6101627349853516,
    rmsFinal: 4.425094127655029,
  },
} as const;

export function profileAvailable(model = SCALE_PROFILE_MODEL, version = SCALE_PROFILE_VERSION): boolean {
  return model === STORIES260K_SCALES_V1.model && version === STORIES260K_SCALES_V1.version;
}

export type WeightScaleName = keyof typeof STORIES260K_SCALES_V1.weights;

export function weightScaleM(name: WeightScaleName = "wo"): { M: number; fallback: boolean } {
  if (!profileAvailable()) return { M: SCALE_FALLBACK_M, fallback: true };
  return { M: STORIES260K_SCALES_V1.weights[name], fallback: false };
}

export function scaleM(quantity: ScaleQuantity, stage?: number): { M: number; fallback: boolean } {
  if (!profileAvailable()) return { M: SCALE_FALLBACK_M, fallback: true };
  if (quantity === "stageRms") {
    const M = stage != null ? STORIES260K_SCALES_V1.stageRms[stage] : undefined;
    if (M == null) return { M: SCALE_FALLBACK_M, fallback: true };
    return { M, fallback: false };
  }
  if (quantity === "weight") return { M: STORIES260K_SCALES_V1.weights.wo, fallback: false };
  const M = STORIES260K_SCALES_V1[quantity];
  if (typeof M !== "number") return { M: SCALE_FALLBACK_M, fallback: true };
  return { M, fallback: false };
}

export function legendScaleFor(args: {
  lod: number;
  encoding: "structure" | "activations" | "weights";
  dataSide: "A" | "B" | "diff";
}): {
  quantity: string;
  unit: string;
  M: number;
  signed: boolean;
  fallback: boolean;
  transform: string;
} {
  const transform = "log1p(40·min(1,|v|/M))/log(41)";
  if (args.encoding === "weights") {
    const { M, fallback } = scaleM("weight");
    return { quantity: "Weight W", unit: "parameter", M, signed: true, fallback, transform };
  }
  if (args.encoding === "structure") {
    return { quantity: "Structure", unit: "function color", M: 1, signed: false, fallback: false, transform: "none" };
  }
  if (args.lod <= 0) {
    const { M, fallback } = scaleM(args.dataSide === "diff" ? "blockDeltaRms" : "blockDeltaRms");
    return {
      quantity: args.dataSide === "diff" ? "Δ RMS(stage17−stage0)" : "RMS(stage17−stage0)",
      unit: "RMS",
      M,
      signed: args.dataSide === "diff",
      fallback,
      transform,
    };
  }
  if (args.lod === 1) {
    const { M, fallback } = scaleM("residualSigned");
    return {
      quantity: args.dataSide === "diff" ? "Δ residual x" : "Residual x",
      unit: "activation",
      M,
      signed: true,
      fallback,
      transform,
    };
  }
  if (args.lod >= 4) {
    const { M, fallback } = scaleM("contrib");
    return {
      quantity: args.dataSide === "diff" ? "Δ contribution c" : "Contribution c",
      unit: "FP32 product",
      M,
      signed: true,
      fallback,
      transform,
    };
  }
  if (args.lod === 3) {
    const { M, fallback } = scaleM("contrib");
    return {
      quantity: args.dataSide === "diff" ? "Δ contribution c" : "Contribution c / x,y",
      unit: "activation",
      M,
      signed: true,
      fallback,
      transform,
    };
  }
  const { M, fallback } = scaleM("stageRms", 17);
  return {
    quantity: args.dataSide === "diff" ? "Δ stage RMS" : "Stage RMS",
    unit: "RMS",
    M,
    signed: args.dataSide === "diff",
    fallback,
    transform,
  };
}
