import { headFromFlatIndex, kvHeadForQueryHead } from "./tensorResolver";
import type { TensorRef } from "./tensorResolver";

export function producersOf(ref: TensorRef): TensorRef[] {
  const { layer, stage } = ref;
  const idx = ref.index ?? 0;
  if (stage === 10 && ref.index != null) return [{ layer, stage: 9, index: ref.index }];
  if (stage === 9 && ref.index != null) {
    const { h, d } = headFromFlatIndex(ref.index);
    const kvH = kvHeadForQueryHead(h);
    return [
      { layer, stage: 8, head: h },
      { layer, stage: 4, index: kvH * 8 + d },
    ];
  }
  if (stage === 11) return [
    { layer, stage: 0, index: idx },
    { layer, stage: 10, index: idx },
  ];
  if (stage === 17) return [
    { layer, stage: 11, index: idx },
    { layer, stage: 16, index: idx },
  ];
  if (stage === 15) return [
    { layer, stage: 13, index: idx },
    { layer, stage: 14, index: idx },
  ];
  if (stage === 5) return [{ layer, stage: 2, index: idx }];
  if (stage === 6) return [{ layer, stage: 3, index: idx }];
  if (stage === 8) return [{ layer, stage: 7, index: idx }];
  if (stage === 19) return [{ layer: -1, stage: 18, index: idx >= 0 && idx < 64 ? idx : 0 }];
  if (stage === 0 && layer === 0) return [];
  return [];
}

export function consumersOf(ref: TensorRef): { layer: number; stage: number; label: string }[] {
  const { layer, stage } = ref;
  const out: { layer: number; stage: number; label: string }[] = [];
  if (stage === 9) out.push({ layer, stage: 10, label: "Wo" });
  if (stage === 10) out.push({ layer, stage: 11, label: "residual" });
  if (stage === 17 && layer < 4) out.push({ layer: layer + 1, stage: 0, label: "next block" });
  if (stage === 17 && layer === 4) out.push({ layer: -1, stage: 18, label: "final RMS" });
  if (stage === 19) out.push({ layer: -1, stage: 19, label: "softmax" });
  return out;
}

export function inputsForOutput(ref: TensorRef, p: number): TensorRef[] {
  if (ref.stage === 9 && ref.index != null) {
    const { h, d } = headFromFlatIndex(ref.index);
    const kvH = kvHeadForQueryHead(h);
    const refs: TensorRef[] = [{ layer: ref.layer, stage: 8, head: h }];
    for (let t = 0; t <= p; t++) refs.push({ layer: ref.layer, stage: 4, t, index: kvH * 8 + d });
    return refs;
  }
  return producersOf(ref);
}