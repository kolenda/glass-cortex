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

/** M = max(1e-8, max |v|) over the whole active output, before highlight. */
export function contributionScale(values: ArrayLike<number>): number {
  let m = 1e-8;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (typeof v === "number" && Number.isFinite(v)) m = Math.max(m, Math.abs(v));
  }
  return m;
}

export function contributionRibbons(args: {
  xInput: number;
  xWeight: number;
  xProduct: number;
  ys: number[];
  z: number;
  values: ArrayLike<number>;
  selected: number | null;
}): { fibers: ContributionRibbon[]; scale: number } {
  const scale = contributionScale(args.values);
  const fibers: ContributionRibbon[] = [];
  for (let i = 0; i < args.ys.length; i++) {
    const v = Number(args.values[i]);
    if (!Number.isFinite(v)) continue;
    const ratio = Math.abs(v) / scale;
    const visual = v === 0 ? 0 : Math.min(1, Math.max(0, ratio));
    const hot = args.selected === i && v !== 0;
    const shown = v === 0 ? 0 : hot ? Math.max(visual, 0.7) : Math.max(visual, 0.28);
    const sign = v < 0 ? -1 : v > 0 ? 1 : 0;
    const y = args.ys[i];
    const arm = (x0: number, x1: number, slot: number) => {
      const edge = {
        sourceLayer: 0,
        sourceDim: i,
        targetLayer: 0,
        targetDim: slot,
        strength: v,
        intermediate: false,
      };
      fibers.push({
        edge,
        start: [x0, y, args.z],
        control: [(x0 + x1) / 2, y, args.z],
        end: [x1, y, args.z],
        role: "normal",
        visual: shown,
        sign,
      });
    };
    arm(args.xInput, args.xProduct, 0);
    arm(args.xWeight, args.xProduct, 1);
  }
  return { fibers, scale };
}
