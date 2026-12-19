import type { CameraPose } from "./navCameraPose";
import { poseSignature } from "./navCameraPose";

import {
  DEFAULT_NAV_DIAGNOSTICS,
  NAV_RECORDING_FORMAT,
  NAV_RECORDING_VERSION,
  type NavDiagnosticsSettings,
  type NavRecordedEvent,
  type NavRecordingExport,
  type NavRuntimeSnapshot,
  type NavSessionState,
} from "./navDiagnosticsTypes";
import { deepCloneSession } from "./navSessionState";

const STORAGE_KEY = "glasscortex.navDiagnostics.v2";
const MAX_MS = 120_000;
const MAX_BYTES = 10 * 1024 * 1024;

const emptySnapshot = (): NavRuntimeSnapshot => ({
  lod: 0,
  semanticLevel: 0,
  context: "N/A",
  hoveredId: null,
  selectedId: null,
  focusedId: null,
  parentId: null,
  canExpand: null,
  candidateTargetId: null,
  projectedQ: null,
  contextQ: null,
  qFit: null,
  enterThreshold: null,
  exitThreshold: null,
  wheelSign: 0,
  wheelApproach: 0,
  transition: null,
  lastDecision: null,
  decisionReason: null,
  camera: null,
  pivot: null,
  pointerNdc: null,
  pointerCanvas: null,
  lastRaycast: null,
  matrixCellPx: null,
  debugBounds: [],
  candidateBounds: null,
});

function loadSettings(): NavDiagnosticsSettings {
  try {
    const v2 = localStorage.getItem(STORAGE_KEY);
    if (v2) {
      const s = { ...DEFAULT_NAV_DIAGNOSTICS, ...JSON.parse(v2) };
      s.recording = false;
      return s;
    }
    const v1 = localStorage.getItem("glasscortex.navDiagnostics.v1");
    if (v1) return { ...DEFAULT_NAV_DIAGNOSTICS, ...JSON.parse(v1), recordingName: "", recording: false };
  } catch {
    /* ignore */
  }
  return { ...DEFAULT_NAV_DIAGNOSTICS };
}

function eventBytes(ev: NavRecordedEvent): number {
  return JSON.stringify(ev).length + 1;
}

export type RecordingStats = {
  elapsedMs: number;
  eventCount: number;
  byteEstimate: number;
  droppedEvents: number;
  bufferWarning: boolean;
};

class NavDiagnosticsStore {
  settings: NavDiagnosticsSettings = loadSettings();
  snapshot: NavRuntimeSnapshot = emptySnapshot();
  /** Live template updated from App when not recording. */
  liveSessionState: NavSessionState | null = null;
  /** Frozen at Record — never mutated during capture. */
  private recordingInitialState: NavSessionState | null = null;
  private recordingFinalState: NavSessionState | null = null;
  private sessionStateProvider: (() => NavSessionState) | null = null;
  private cameraPoseProvider: (() => CameraPose | null) | null = null;

  private events: NavRecordedEvent[] = [];
  private bytes = 0;
  private droppedEvents = 0;
  private t0 = 0;
  private nextEventId = 1;
  private gestureSeq = 0;
  private activeGestureId = 0;
  private lastCameraSig = "";
  private lastCameraSampleAt = 0;
  private listeners = new Set<() => void>();
  private lastLod: number | null = null;
  private lastNodeId: string | null = null;
  private lastDetailKey: string | null = null;
  private lastHoverId: string | null = null;
  private lastFitToken: number | null = null;

  explorerContext = {
    selectedId: null as string | null,
    focusedId: null as string | null,
    expandedLayer: null as number | null,
    fitToken: 0,
    detailKey: null as string | null,
    lod: 0,
  };

  registerSessionProvider(fn: () => NavSessionState): void {
    this.sessionStateProvider = fn;
  }

  registerCameraPoseProvider(fn: () => CameraPose | null): void {
    this.cameraPoseProvider = fn;
  }

  setLiveSessionState(state: NavSessionState): void {
    if (!this.settings.recording) {
      this.liveSessionState = deepCloneSession(state);
    }
    this.explorerContext = {
      selectedId: state.explorerNodeId,
      focusedId: state.focusMode ? state.explorerNodeId : null,
      expandedLayer: state.explorerBlock,
      fitToken: state.fitToken,
      detailKey: state.explorerDetail ? `${(state.explorerDetail as { mode?: string }).mode}:${(state.explorerDetail as { ownerId?: string }).ownerId}` : null,
      lod: state.explorerLod,
    };
    this.noteRevision(state.explorerLod, state.explorerNodeId, this.explorerContext.detailKey, state.fitToken);
  }

  /** @deprecated alias */
  setInitialState(state: NavSessionState): void {
    this.setLiveSessionState(state);
  }

  setExplorerContext(ctx: typeof this.explorerContext): void {
    this.explorerContext = ctx;
    this.noteRevision(ctx.lod, ctx.selectedId, ctx.detailKey, ctx.fitToken);
  }

  subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  getRecordingStats(): RecordingStats {
    return {
      elapsedMs: this.t0 ? performance.now() - this.t0 : 0,
      eventCount: this.events.length,
      byteEstimate: this.bytes,
      droppedEvents: this.droppedEvents,
      bufferWarning: this.droppedEvents > 0 || this.bytes > MAX_BYTES * 0.92,
    };
  }

  nextGestureId(): number {
    this.activeGestureId = ++this.gestureSeq;
    return this.activeGestureId;
  }

  getActiveGestureId(): number {
    return this.activeGestureId;
  }

  private notify(): void {
    for (const fn of this.listeners) fn();
  }

  patch(partial: Partial<NavDiagnosticsSettings>): void {
    const wasRecording = this.settings.recording;
    Object.assign(this.settings, partial);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(this.settings));
    } catch {
      /* ignore */
    }
    this.notify();
    if (!wasRecording && partial.recording === true) this.startRecording();
    if (wasRecording && partial.recording === false) this.stopRecording();
  }

  markProblem(label = "user-mark"): void {
    if (!this.settings.recording) return;
    const session = this.sessionStateProvider?.() ?? this.liveSessionState;
    const cam = this.cameraPoseProvider?.() ?? null;
    this.push({
      kind: "marker",
      eventId: this.allocEventId(),
      t: this.now(),
      label,
      snapshot: deepCloneSession(this.snapshot),
      session: session ? deepCloneSession(session) : ({} as NavSessionState),
      camera: cam ? { ...cam } : null,
    });
    this.notify();
  }

  anyActive(): boolean {
    const s = this.settings;
    return s.overlayText || s.boundingBoxes || s.raycastHit || s.cameraPivot || s.semanticZoomCandidate || s.recording;
  }

  needsProbe(): boolean {
    const s = this.settings;
    return s.overlayText || s.boundingBoxes || s.semanticZoomCandidate || s.recording;
  }

  setSnapshot(snap: Partial<NavRuntimeSnapshot>): void {
    if (!this.anyActive()) return;
    Object.assign(this.snapshot, snap);
  }

  recordInput(ev: Omit<Extract<NavRecordedEvent, { kind: "input" }>, "kind" | "eventId" | "t">): number {
    if (!this.settings.recording) return 0;
    const eventId = this.allocEventId();
    this.push({ kind: "input", eventId, t: this.now(), ...ev });
    return eventId;
  }

  recordDecision(
    ev: Omit<Extract<NavRecordedEvent, { kind: "decision" }>, "kind" | "eventId" | "t">,
  ): void {
    this.snapshot.lastDecision = ev.outcome;
    this.snapshot.decisionReason = ev.reason;
    if (!this.settings.recording) return;
    this.push({ kind: "decision", eventId: this.allocEventId(), t: this.now(), ...ev });
  }

  /** @deprecated */
  noteNavigation(decision: string, reason: string | null): void {
    this.recordDecision({
      gestureId: this.activeGestureId || null,
      outcome: decision,
      reason,
      cameraMoved: false,
      semanticChanged: false,
      lodBefore: this.explorerContext.lod,
      lodAfter: this.explorerContext.lod,
      context: this.snapshot.context,
      parentId: this.snapshot.parentId,
      candidateId: this.snapshot.candidateTargetId,
      projectedQ: this.snapshot.projectedQ,
      contextQ: this.snapshot.contextQ,
      qFit: this.snapshot.qFit,
      enterThreshold: this.snapshot.enterThreshold,
      exitThreshold: this.snapshot.exitThreshold,
      approach: this.snapshot.wheelApproach,
      wheelSign: this.snapshot.wheelSign,
      wheelDirection: "none",
      transition: null,
      command: null,
    });
  }

  recordCamera(
    phase: Extract<NavRecordedEvent, { kind: "camera" }>["phase"],
    pose: CameraPose,
    source: string | null,
    force = false,
  ): void {
    if (!this.settings.recording) return;
    const sig = poseSignature(pose);
    const now = performance.now();
    if (!force && phase === "sample" && sig === this.lastCameraSig && now - this.lastCameraSampleAt < 33) return;
    if (!force && phase === "sample" && sig === this.lastCameraSig) return;
    this.lastCameraSig = sig;
    this.lastCameraSampleAt = now;
    this.push({
      kind: "camera",
      eventId: this.allocEventId(),
      t: this.now(),
      phase,
      source,
      pose,
    });
  }

  sampleCameraIfRecording(source = "orbit"): void {
    if (!this.settings.recording) return;
    const pose = this.cameraPoseProvider?.();
    if (pose) this.recordCamera("sample", pose, source);
  }

  noteRevision(lod: number, nodeId: string | null, detailKey: string | null, fitToken: number): void {
    if (!this.settings.recording) {
      this.lastLod = lod;
      this.lastNodeId = nodeId;
      this.lastDetailKey = detailKey;
      this.lastFitToken = fitToken;
      return;
    }
    const pose = this.cameraPoseProvider?.();
    if (lod !== this.lastLod) {
      if (pose) this.recordCamera("lod_before", pose, "lod-change", true);
      this.pushState("lod", this.lastLod, lod);
      if (pose) this.recordCamera("lod_after", pose, "lod-change", true);
      this.lastLod = lod;
    }
    if (this.lastNodeId !== nodeId) {
      this.pushState("selection", this.lastNodeId, nodeId);
      this.lastNodeId = nodeId;
    }
    if (this.lastDetailKey !== detailKey) {
      this.pushState("detail", this.lastDetailKey, detailKey);
      this.lastDetailKey = detailKey;
    }
    if (this.lastFitToken !== fitToken) {
      this.pushState("fitToken", this.lastFitToken, fitToken);
      this.lastFitToken = fitToken;
    }
  }

  noteHover(id: string | null): void {
    if (!this.settings.recording) return;
    if (this.lastHoverId === id) return;
    this.pushState("hover", this.lastHoverId, id);
    this.lastHoverId = id;
  }

  private pushState(field: string, from: unknown, to: unknown): void {
    this.push({
      kind: "state",
      eventId: this.allocEventId(),
      t: this.now(),
      field,
      from,
      to,
    });
  }

  private startRecording(): void {
    this.events = [];
    this.bytes = 0;
    this.droppedEvents = 0;
    this.t0 = performance.now();
    this.nextEventId = 1;
    this.gestureSeq = 0;
    this.activeGestureId = 0;
    this.lastCameraSig = "";
    this.lastCameraSampleAt = 0;
    this.recordingFinalState = null;
    const snap = this.sessionStateProvider?.() ?? this.liveSessionState;
    this.recordingInitialState = snap
      ? deepCloneSession({ ...snap, recordingName: this.settings.recordingName || null })
      : null;
    this.lastLod = this.recordingInitialState?.explorerLod ?? null;
    this.lastNodeId = this.recordingInitialState?.explorerNodeId ?? null;
    this.lastDetailKey = this.recordingInitialState?.explorerDetail
      ? `${(this.recordingInitialState.explorerDetail as { mode?: string }).mode}:${(this.recordingInitialState.explorerDetail as { ownerId?: string }).ownerId}`
      : null;
    this.lastHoverId = null;
    this.lastFitToken = this.recordingInitialState?.fitToken ?? null;
    this.push({
      kind: "meta",
      eventId: this.allocEventId(),
      t: 0,
      name: "recordingStart",
      payload: { format: NAV_RECORDING_FORMAT, version: NAV_RECORDING_VERSION },
    });
    const pose = this.cameraPoseProvider?.();
    if (pose) this.recordCamera("sample", pose, "record-start", true);
  }

  private stopRecording(): void {
    if (!this.t0) return;
    const pose = this.cameraPoseProvider?.();
    if (pose) this.recordCamera("settled", pose, "record-stop", true);
    const finalSnap = this.sessionStateProvider?.() ?? this.liveSessionState;
    this.recordingFinalState = finalSnap ? deepCloneSession(finalSnap) : null;
    this.push({
      kind: "meta",
      eventId: this.allocEventId(),
      t: this.now(),
      name: "recordingStop",
      payload: null,
    });
  }

  clearRecording(): void {
    this.events = [];
    this.bytes = 0;
    this.droppedEvents = 0;
    if (this.settings.recording) {
      this.t0 = performance.now();
      this.nextEventId = 1;
      this.recordingInitialState = this.sessionStateProvider?.() ? deepCloneSession(this.sessionStateProvider()) : null;
    } else {
      this.t0 = 0;
    }
    this.notify();
  }

  exportJson(): string {
    return JSON.stringify(this.buildExport(), null, 2);
  }

  buildExport(): NavRecordingExport {
    const initial = this.recordingInitialState ??
      this.liveSessionState ?? {
        appVersion: "0.1.0",
        viewMode: "unknown",
        explorerLod: 0,
        explorerBlock: null,
        explorerNodeId: null,
        explorerDetail: null,
        focusMode: false,
        hideTree: false,
        hideInspector: false,
        fitToken: 0,
        layoutRevision: 0,
        recordingName: null,
        viewport: { width: 0, height: 0, dpr: 1 },
        canvasRect: null,
        renderSettings: { cameraFov: 19, cameraPadding: 0.9, pixelRatio: 1 },
        navigationThresholds: { enter0: 0.26, enter1: 0.54, enter2: 0.32, exitFactor: 0.68, approachMin: 0.12 },
      };
    return {
      format: NAV_RECORDING_FORMAT,
      version: NAV_RECORDING_VERSION,
      appVersion: initial.appVersion,
      recordingName: this.settings.recordingName || initial.recordingName || null,
      exportedAt: new Date().toISOString(),
      initialState: deepCloneSession(initial),
      finalState: this.recordingFinalState ? deepCloneSession(this.recordingFinalState) : null,
      replay: {
        fidelity: this.droppedEvents > 0 ? "partial" : "full",
        droppedEvents: this.droppedEvents,
        reason: this.droppedEvents > 0 ? "Buffer time or size limit dropped oldest events" : null,
      },
      events: [...this.events],
      byteEstimate: this.bytes,
    };
  }

  downloadExport(): void {
    const body = this.buildExport();
    const json = JSON.stringify(body, null, 2);
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const slug = body.recordingName?.replace(/[^\w.-]+/g, "_") || "navigation";
    a.href = url;
    a.download = `${slug}-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  private allocEventId(): number {
    return this.nextEventId++;
  }

  private now(): number {
    return this.t0 ? performance.now() - this.t0 : 0;
  }

  private push(ev: NavRecordedEvent): void {
    const b = eventBytes(ev);
    if (this.bytes + b > MAX_BYTES || (this.t0 && ev.t > MAX_MS)) {
      while (this.events.length > 1 && (this.bytes + b > MAX_BYTES || (this.t0 && this.events[1].t < ev.t - MAX_MS))) {
        const drop = this.events.shift();
        if (drop) {
          this.bytes -= eventBytes(drop);
          this.droppedEvents++;
        }
      }
    }
    this.events.push(ev);
    this.bytes += b;
    this.notify();
  }
}

export const navDiagnosticsStore = new NavDiagnosticsStore();

export function installNavDiagnosticsWindowApi(): void {
  const w = window as Window & {
    __gcNavDiagnostics?: {
      exportJson: () => string;
      getSnapshot: () => NavRuntimeSnapshot;
      getStats: () => RecordingStats;
      markProblem: (label?: string) => void;
      startRecording:()=>void;
      stopRecording:()=>void;
      patch:(p:Partial<NavDiagnosticsSettings>)=>void;
      settings: NavDiagnosticsSettings;
    };
  };
  w.__gcNavDiagnostics = {
    exportJson: () => navDiagnosticsStore.exportJson(),
    getSnapshot: () => navDiagnosticsStore.snapshot,
    getStats: () => navDiagnosticsStore.getRecordingStats(),
    markProblem: (label) => navDiagnosticsStore.markProblem(label),
    startRecording: () => navDiagnosticsStore.patch({ recording: true }),
    stopRecording: () => navDiagnosticsStore.patch({ recording: false }),
    patch: (p: Partial<NavDiagnosticsSettings>) => navDiagnosticsStore.patch(p),
    get settings() {
      return navDiagnosticsStore.settings;
    },
  };
}