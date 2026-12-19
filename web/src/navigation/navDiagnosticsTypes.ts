import type { NavHitDetail, NavPickResult } from "./navPick";
import type { CameraPose } from "./navCameraPose";

export const NAV_RECORDING_FORMAT = "glasscortex.navigationRecording" as const;
export const NAV_RECORDING_VERSION = 2;
/** @deprecated analyze only */
export const NAV_RECORDING_VERSION_V1 = 1;

export type NavDiagViz = {
  overlayText: boolean;
  boundingBoxes: boolean;
  raycastHit: boolean;
  cameraPivot: boolean;
  semanticZoomCandidate: boolean;
};

export type NavRecordingControls = {
  recording: boolean;
  recordingName: string;
};

export type NavDiagnosticsSettings = NavDiagViz & NavRecordingControls;

export const DEFAULT_NAV_DIAGNOSTICS: NavDiagnosticsSettings = {
  overlayText: false,
  boundingBoxes: false,
  raycastHit: false,
  cameraPivot: false,
  semanticZoomCandidate: false,
  recording: false,
  recordingName: "",
};

export type NavSessionState = {
  appVersion: string;
  viewMode: string;
  explorerLod: number;
  explorerBlock: number | null;
  explorerNodeId: string | null;
  explorerDetail: unknown;
  focusMode: boolean;
  hideTree: boolean;
  hideInspector: boolean;
  fitToken: number;
  layoutRevision: number;
  recordingName: string | null;
  viewport: { width: number; height: number; dpr: number };
  canvasRect: { left: number; top: number; width: number; height: number } | null;
  renderSettings: { cameraFov: number; cameraPadding: number; pixelRatio: number };
  navigationThresholds: { enter0: number; enter1: number; enter2: number; exitFactor: number; approachMin: number };
};

/** @deprecated v1 name */
export type NavExplorerInitialState = Omit<NavSessionState, "appVersion" | "layoutRevision" | "recordingName" | "renderSettings"> & {
  renderSettings?: NavSessionState["renderSettings"];
};

export type NavRuntimeSnapshot = {
  lod: number;
  semanticLevel: number;
  context: string;
  hoveredId: string | null;
  selectedId: string | null;
  focusedId: string | null;
  parentId: string | null;
  canExpand: boolean | null;
  candidateTargetId: string | null;
  projectedQ: number | null;
  contextQ: number | null;
  qFit: number | null;
  enterThreshold: number | null;
  exitThreshold: number | null;
  wheelSign: number;
  wheelApproach: number;
  transition: { from: number; to: number; dir: number; progress: number } | null;
  lastDecision: string | null;
  decisionReason: string | null;
  camera: {
    position: [number, number, number];
    target: [number, number, number];
    direction: [number, number, number];
    distance: number;
  } | null;
  pivot: [number, number, number] | null;
  pointerNdc: [number, number] | null;
  pointerCanvas: [number, number] | null;
  lastRaycast: {
    id: string;
    kind: string;
    point: [number, number, number];
    canvas: [number, number];
  } | null;
  matrixCellPx: number | null;
  debugBounds: Array<{ id: string; cornersCanvas: [number, number][] }>;
  candidateBounds: { id: string; cornersCanvas: [number, number][] } | null;
};

export type NavRecordedEvent =
  | { kind: "meta"; eventId: number; t: number; name: string; payload: unknown }
  | {
      kind: "input";
      eventId: number;
      gestureId: number;
      t: number;
      domType: string;
      pointerId: number;
      button: number;
      buttons: number;
      clientX: number;
      clientY: number;
      canvasXY: [number, number];
      ndc: [number, number];
      canvasRect: { left: number; top: number; width: number; height: number };
      dpr: number;
      modifiers: { alt: boolean; ctrl: boolean; shift: boolean; meta: boolean };
      wheel?: {
        deltaX: number;
        deltaY: number;
        deltaZ: number;
        deltaMode: number;
        dyPx: number;
        direction: "in" | "out" | "none";
      };
      displacementFromDown: number | null;
      gestureClass: "pointer" | "click" | "dblclick" | "drag" | "wheel" | "cancel" | "ignored";
      rejectReason: string | null;
      pick: NavPickResult;
      hoverId: string | null;
      selectionId: string | null;
      pointerCapture: boolean | null;
    }
  | {
      kind: "decision";
      eventId: number;
      gestureId: number | null;
      t: number;
      outcome: string;
      reason: string | null;
      cameraMoved: boolean;
      semanticChanged: boolean;
      lodBefore: number;
      lodAfter: number;
      context: string;
      parentId: string | null;
      candidateId: string | null;
      projectedQ: number | null;
      contextQ: number | null;
      qFit: number | null;
      enterThreshold: number | null;
      exitThreshold: number | null;
      approach: number;
      wheelSign: number;
      wheelDirection: "in" | "out" | "none";
      transition: { from: number; to: number; dir: number; progress: number; blockMsRemaining: number } | null;
      command: unknown;
    }
  | {
      kind: "state";
      eventId: number;
      t: number;
      field: string;
      from: unknown;
      to: unknown;
    }
  | {
      kind: "camera";
      eventId: number;
      t: number;
      phase: "sample" | "fit_before" | "fit_after" | "restore_before" | "restore_after" | "lod_before" | "lod_after" | "settled";
      source: string | null;
      pose: CameraPose;
    }
  | {
      kind: "marker";
      eventId: number;
      t: number;
      label: string;
      snapshot: NavRuntimeSnapshot;
      session: NavSessionState;
      camera: CameraPose | null;
    };

export type NavRecordingExport = {
  format: typeof NAV_RECORDING_FORMAT;
  version: number;
  appVersion: string;
  recordingName: string | null;
  exportedAt: string;
  initialState: NavSessionState;
  finalState: NavSessionState | null;
  replay: { fidelity: "full" | "partial"; droppedEvents: number; reason: string | null };
  events: NavRecordedEvent[];
  byteEstimate: number;
};

/** v1 legacy event shape for analyze fallback */
export type NavRecordedEventV1 = {
  kind: string;
  t: number;
  source?: string;
  [key: string]: unknown;
};

export type { NavHitDetail, NavPickResult };