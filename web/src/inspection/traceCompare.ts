import type { OperationTrace } from "./operationTrace";

export type TraceDelta = {
  resultDelta: number | null;
  termDeltas: (number | "N/A")[];
  prefixDeltas: (number | "N/A")[];
};

/** Δ = B − A at paired indices; traces computed independently. */
export function compareTraces(a: OperationTrace, b: OperationTrace): TraceDelta {
  const resultDelta =
    a.resultValue != null && b.resultValue != null && !Number.isNaN(a.resultValue) && !Number.isNaN(b.resultValue)
      ? b.resultValue - a.resultValue
      : null;
  const termsA = a.terms ?? [];
  const termsB = b.terms ?? [];
  const n = Math.max(termsA.length, termsB.length);
  const termDeltas: (number | "N/A")[] = [];
  for (let i = 0; i < n; i++) {
    if (i >= termsA.length || i >= termsB.length) termDeltas.push("N/A");
    else termDeltas.push(termsB[i] - termsA[i]);
  }
  const preA = a.prefixes ?? [];
  const preB = b.prefixes ?? [];
  const m = Math.max(preA.length, preB.length);
  const prefixDeltas: (number | "N/A")[] = [];
  for (let i = 0; i < m; i++) {
    if (i >= preA.length || i >= preB.length) prefixDeltas.push("N/A");
    else prefixDeltas.push(preB[i] - preA[i]);
  }
  return { resultDelta, termDeltas, prefixDeltas };
}