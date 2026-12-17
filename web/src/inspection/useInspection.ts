import { useCallback, useState } from "react";
import type { CompareResponse } from "../worker/types";
import type { InspectionSide } from "./types";

export function useInspection(result: CompareResponse | null) {
  const [posA, setPosA] = useState<number | null>(null);
  const [posB, setPosB] = useState<number | null>(null);

  const positionA = posA ?? result?.positionA ?? (result?.a?.ids.length ? result.a.ids.length - 1 : 0);
  const positionB = posB ?? result?.positionB ?? (result?.b?.ids.length ? result.b.ids.length - 1 : 0);

  const pickToken = useCallback((side: InspectionSide, index: number) => {
    if (side === "A") setPosA(index);
    else setPosB(index);
  }, []);

  const resetPositions = useCallback(() => {
    setPosA(null);
    setPosB(null);
  }, []);

  return { positionA, positionB, pickToken, resetPositions, sensitivityReady: result?.sensitivityReady ?? false };
}