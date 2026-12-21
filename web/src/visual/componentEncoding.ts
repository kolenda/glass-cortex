import { componentActivationAt } from "../inspection/liveMeasures.ts";
import { exceedsScale, scaleIntensity } from "../inspection/scaleMap.ts";
import { scaleM } from "../inspection/scaleProfile.ts";
import type { PositionSnapshot } from "../inspection/types.ts";
import type { DataSide } from "../scene/sceneTypes.ts";

export function activationFieldsForComponent(
  layer: number,
  dim: number,
  dataSide: DataSide,
  deltaAvailable: boolean,
  snapA: PositionSnapshot | null,
  snapB: PositionSnapshot | null,
  blockOutputsA: ArrayLike<number>,
  blockOutputsB: ArrayLike<number> | null,
  stride: number,
): { activation: number; intensity?: number; missing: boolean; overflow: boolean } {
  const act = componentActivationAt(
    snapA,
    snapB,
    layer,
    dim,
    dataSide,
    deltaAvailable,
    blockOutputsA,
    blockOutputsB,
    stride,
  );
  if (dataSide === "diff" && !deltaAvailable) {
    return { activation: 0, missing: true, overflow: false };
  }
  if (act.display == null && act.a == null && act.b == null) {
    return { activation: 0, missing: true, overflow: false };
  }
  const activation =
    act.display ??
    (dataSide === "B" ? act.b : dataSide === "A" ? act.a : act.display) ??
    act.a ??
    act.b ??
    0;
  const M = scaleM("residualSigned").M;
  return {
    activation,
    intensity: scaleIntensity(activation, M),
    missing: false,
    overflow: exceedsScale(activation, M),
  };
}