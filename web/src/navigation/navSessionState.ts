import type { NavSessionState } from "./navDiagnosticsTypes";
import { getRenderSettings } from "../render/renderSettingsStore";

export function deepCloneSession<T>(v: T): T {
  return structuredClone(v);
}

export function buildSessionState(args: {
  viewMode: string;
  explorerLod: number;
  explorerBlock: number | null;
  explorerNodeId: string | null;
  explorerDetail: unknown;
  focusMode: boolean;
  hideTree: boolean;
  hideInspector: boolean;
  fitToken: number;
  layoutRevision?: number;
  recordingName?: string;
}): NavSessionState {
  const canvas = document.querySelector("canvas[data-engine]") as HTMLCanvasElement | null;
  const rect = canvas?.getBoundingClientRect();
  const rs = getRenderSettings();
  return deepCloneSession({
    appVersion: "0.1.0",
    viewMode: args.viewMode,
    explorerLod: args.explorerLod,
    explorerBlock: args.explorerBlock,
    explorerNodeId: args.explorerNodeId,
    explorerDetail: args.explorerDetail,
    focusMode: args.focusMode,
    hideTree: args.hideTree,
    hideInspector: args.hideInspector,
    fitToken: args.fitToken,
    layoutRevision: args.layoutRevision ?? 0,
    recordingName: args.recordingName ?? null,
    viewport: { width: window.innerWidth, height: window.innerHeight, dpr: window.devicePixelRatio },
    canvasRect: rect ? { left: rect.left, top: rect.top, width: rect.width, height: rect.height } : null,
    renderSettings: {
      cameraFov: rs.camera.fov,
      cameraPadding: rs.camera.autoFitPadding,
      pixelRatio: rs.pixelRatio,
    },
    navigationThresholds: { enter0: 0.26, enter1: 0.54, enter2: 0.32, exitFactor: 0.68, approachMin: 0.12 },
  });
}
