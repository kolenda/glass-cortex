/** Addresses for a selected linear weight. Flat index is never an activation index. */

export const LINEAR_INPUT_STAGE: Record<number, number> = {
  2: 1,
  3: 1,
  4: 1,
  10: 9,
  13: 12,
  14: 12,
  16: 15,
};

export type WeightFacts = {
  inputIndex: number;
  row: number;
  col: number;
  flat: number;
  outputIndex: number;
  contributionIndex: number;
  weight: number;
  xA: number;
  xB: number;
  contribA: number;
  contribB: number;
  contribDelta: number;
  yA: number;
  yB: number;
};

function finite(name: string, value: number | null | undefined): number | { error: string } {
  if (value == null || typeof value !== "number" || !Number.isFinite(value)) {
    return { error: `${name} missing` };
  }
  return value;
}

export function weightFacts(args: {
  rows: number;
  cols: number;
  flat: number;
  weight: number | null | undefined;
  xA: number | null | undefined;
  xB: number | null | undefined;
  yA: number | null | undefined;
  yB: number | null | undefined;
}): WeightFacts | { error: string } {
  const { rows, cols, flat } = args;
  if (!Number.isInteger(rows) || !Number.isInteger(cols) || rows < 1 || cols < 1) {
    return { error: "bad shape" };
  }
  if (!Number.isInteger(flat) || flat < 0 || flat >= rows * cols) {
    return { error: "flat out of range" };
  }
  const row = Math.floor(flat / cols);
  const col = flat % cols;
  const weight = finite("weight", args.weight);
  const xA = finite("xA", args.xA);
  const xB = finite("xB", args.xB);
  const yA = finite("yA", args.yA);
  const yB = finite("yB", args.yB);
  if (typeof weight !== "number") return weight;
  if (typeof xA !== "number") return xA;
  if (typeof xB !== "number") return xB;
  if (typeof yA !== "number") return yA;
  if (typeof yB !== "number") return yB;
  const contribA = xA * weight;
  const contribB = xB * weight;
  if (!Number.isFinite(contribA) || !Number.isFinite(contribB)) return { error: "contribution not finite" };
  return {
    inputIndex: col,
    row,
    col,
    flat,
    outputIndex: row,
    contributionIndex: col,
    weight,
    xA,
    xB,
    contribA,
    contribB,
    contribDelta: contribB - contribA,
    yA,
    yB,
  };
}

export type TermPathFacts = {
  inputIndex: number;
  outputIndex: number;
  xA: number;
  xB: number;
  weight: number;
  productA: number;
  productB: number;
  productDelta: number;
  runningSum: number;
  outputA: number;
  outputB: number;
};

export function termPathFacts(args: {
  inputIndex: number;
  outputIndex: number;
  xA: number | null | undefined;
  xB: number | null | undefined;
  weight: number | null | undefined;
  product: number | null | undefined;
  runningSum: number | null | undefined;
  outputA: number | null | undefined;
  outputB: number | null | undefined;
}): TermPathFacts | { error: string } {
  const xA = finite("xA", args.xA);
  const xB = finite("xB", args.xB);
  const weight = finite("weight", args.weight);
  const product = finite("product", args.product);
  const runningSum = finite("runningSum", args.runningSum);
  const outputA = finite("outputA", args.outputA);
  const outputB = finite("outputB", args.outputB);
  if (typeof xA !== "number") return xA;
  if (typeof xB !== "number") return xB;
  if (typeof weight !== "number") return weight;
  if (typeof product !== "number") return product;
  if (typeof runningSum !== "number") return runningSum;
  if (typeof outputA !== "number") return outputA;
  if (typeof outputB !== "number") return outputB;
  const productB = xB * weight;
  if (!Number.isFinite(productB)) return { error: "productB not finite" };
  return {
    inputIndex: args.inputIndex,
    outputIndex: args.outputIndex,
    xA,
    xB,
    weight,
    productA: product,
    productB,
    productDelta: productB - product,
    runningSum,
    outputA,
    outputB,
  };
}
