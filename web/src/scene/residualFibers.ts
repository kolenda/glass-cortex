import { dimWorld, fiberControl } from "./layoutRuntime.ts";
import { residualValue, type MeasureSide } from "../inspection/liveMeasures.ts";
import { scaleIntensity } from "../inspection/scaleMap.ts";
import type { PositionSnapshot } from "../inspection/types.ts";
import type { FiberVisual } from "../visual/types.ts";
import type { SceneSelection } from "./sceneTypes.ts";
import { shiftedPanelX } from "./explorerLayout3d.ts";
import { getRenderSettings } from "../render/renderSettingsStore.ts";
import type { ExplorerLod } from "./explorerLayout.ts";

export const RESIDUAL_FIBER_CAPACITY = 256;

export function buildResidualFibers(args: {
  snapA: PositionSnapshot | null;
  snapB: PositionSnapshot | null;
  dataSide: MeasureSide;
  deltaAvailable: boolean;
  selection: SceneSelection;
  lod: ExplorerLod;
  expandedLayer: number | null;
  M: number;
}): FiberVisual[] {
  const { snapA, snapB, dataSide, deltaAvailable, selection, lod, expandedLayer, M } = args;
  if (!snapA && !snapB) return [];
  const sx = getRenderSettings().panels.spacingX;
  const nav = { lod, expandedLayer };
  const out: FiberVisual[] = [];
  for (let L = 0; L < 4; L++) {
    for (let i = 0; i < 64; i++) {
      const value = residualValue(snapA, snapB, L, i, dataSide, deltaAvailable);
      if (value == null) continue;
      const a = dimWorld(L, i);
      const b = dimWorld(L + 1, i);
      a.x += shiftedPanelX(L, sx, nav) - (L - 2) * sx;
      b.x += shiftedPanelX(L + 1, sx, nav) - (L + 1 - 2) * sx;
      const c = fiberControl(a, b, L, L + 1, i, i);
      let role: FiberVisual["role"] = "normal";
      if (selection) {
        if (selection.layer === L + 1 && selection.dim === i) role = "incoming";
        else if (selection.layer === L && selection.dim === i) role = "outgoing";
        else role = "background";
      }
      out.push({
        edge: {
          sourceLayer: L,
          sourceDim: i,
          targetLayer: L + 1,
          targetDim: i,
          strength: value,
          intermediate: false,
        },
        start: [a.x, a.y, a.z],
        control: [c.x, c.y, c.z],
        end: [b.x, b.y, b.z],
        role,
        visual: scaleIntensity(value, M),
        sign: value >= 0 ? 1 : -1,
      });
    }
  }
  return out;
}
