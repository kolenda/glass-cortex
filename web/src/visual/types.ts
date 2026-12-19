import type { FiberEdge } from "../sensitivity";
import type { DataSide, SceneSelection } from "../scene/sceneTypes";

export type VisualRole = "background" | "normal" | "incoming" | "outgoing" | "selected";

export type FiberVisual = {
  edge: FiberEdge;
  start: [number, number, number];
  control: [number, number, number];
  end: [number, number, number];
  role: VisualRole;
  visual: number;
  sign: number;
};

export type ComponentVisual = {
  layer: number;
  dim: number;
  position: [number, number, number];
  activation: number;
  role: VisualRole;
  layerTint: "cyan" | "amber" | "neutral";
  intensity?: number;
  signed?: boolean;
  missing?: boolean;
  overflow?: boolean;
};