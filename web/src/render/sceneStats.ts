export type SceneStatsSnapshot = {
  fps: number;
  frameMs: number;
  drawCalls: number;
  triangles: number;
  fibers: number;
  pixelRatio: number;
  width: number;
  height: number;
  gpu: string;
};

export const sceneStats: SceneStatsSnapshot = {
  fps: 0,
  frameMs: 0,
  drawCalls: 0,
  triangles: 0,
  fibers: 0,
  pixelRatio: 1,
  width: 0,
  height: 0,
  gpu: "",
};