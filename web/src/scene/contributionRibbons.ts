import { scaleIntensity } from "../inspection/scaleMap.ts";
import { scaleM } from "../inspection/scaleProfile.ts";

export type ContributionRibbon = {
  edge: {
    sourceLayer: number;
    sourceDim: number;
    targetLayer: number;
    targetDim: number;
    strength: number;
    intermediate: boolean;
  };
  start: [number, number, number];
  control: [number, number, number];
  end: [number, number, number];
  role: "normal";
  visual: number;
  sign: number;
};

/** Frozen contribution M from the Stories260K profile. Play never rescales. */
export function contributionScale(_values?: ArrayLike<number>, M = scaleM("contrib").M): number {
  return Math.max(M, 1e-8);
}

export function contributionRibbons(args: {
  xInput: number;
  xWeight: number;
  xProduct: number;
  ys: number[];
  z: number;
  values: ArrayLike<number>;
  selected: number | null;
  M?: number;
}): { fibers: ContributionRibbon[]; scale: number } {
  const scale = contributionScale(args.values, args.M ?? scaleM("contrib").M);
  const fibers: ContributionRibbon[] = [];
  for (let i = 0; i < args.ys.length; i++) {
    const v = Number(args.values[i]);
    if (!Number.isFinite(v)) continue;
    const visual = scaleIntensity(v, scale);
    const sign = v < 0 ? -1 : v > 0 ? 1 : 0;
    const y = args.ys[i];
    const arm = (x0: number, x1: number, slot: number) => {
      fibers.push({
        edge: {
          sourceLayer: 0,
          sourceDim: i,
          targetLayer: 0,
          targetDim: slot,
          strength: v,
          intermediate: false,
        },
        start: [x0, y, args.z],
        control: [(x0 + x1) / 2, y, args.z],
        end: [x1, y, args.z],
        role: "normal",
        visual,
        sign,
      });
    };
    arm(args.xInput, args.xProduct, 0);
    arm(args.xWeight, args.xProduct, 1);
  }
  return { fibers, scale };
}
