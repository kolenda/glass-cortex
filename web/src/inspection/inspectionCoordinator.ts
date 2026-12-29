import type { TimelineController } from "../generation/timelineController.ts";
import type { TimelineFrame } from "../generation/timelineTypes.ts";
import { snapshotFromGenCapture } from "./snapshotAdapter.ts";
import { validateSnapshot } from "./validateSnapshot.ts";
import { logitsFromSnapshot } from "./tensorResolver.ts";
import { sourceCacheKey, type SourceRef } from "./sourceRef.ts";
import { createInspectionRouter } from "./inspectionRouter.ts";
import { createInspectionStore, type InspectionStore } from "./inspectionStore.ts";
import {
  detailIndex,
  EMPTY_SIDE_FRAME,
  EMPTY_SIDE_TARGET,
  type CoordinatorStats,
  type DetailAddress,
  type InspectionFrame,
  type InspectionMode,
  type InspectionStoreState,
  type SideFrame,
  type SlotStatus,
  type Target,
  type TargetSide,
} from "./inspectionTypes.ts";
import type { PositionSnapshot, SessionInfo } from "./types.ts";
import type { OperationTrace } from "./operationTrace.ts";
import { GC_STAGE_BLOCK_OUTPUT } from "./stages.ts";

export type CoordinatorTransport = {
  post(message: Record<string, unknown>): void;
  subscribe(listener: (message: Record<string, unknown>) => void): () => void;
  now(): number;
  schedule(callback: () => void, delayMs: number): () => void;
};

export type CompareBundle = {
  runId: number;
  sessionIdA: number;
  sessionIdB: number;
  positionA: number;
  positionB: number;
  snapshotA?: PositionSnapshot;
  snapshotB?: PositionSnapshot;
  idsA: number[];
  idsB: number[];
  labelsA: string[];
  labelsB: string[];
};

export type InspectionCoordinator = {
  store: InspectionStore;
  setMode(mode: InspectionMode): void;
  setCompare(bundle: CompareBundle | null): void;
  setComparePositions(positionA: number, positionB: number): void;
  setDetail(detail: DetailAddress | null): void;
  setTemporalWanted(wanted: boolean): void;
  noteManualTime(): void;
  retry(): void;
  getStats(): CoordinatorStats;
  hasSnapshot(source:SourceRef):boolean;
  publishedFrames(): InspectionFrame[];
  dispose(): void;
};

type SideRead = {
  side: "A" | "B";
  source: SourceRef;
  snapshot?: PositionSnapshot;
  session?: SessionInfo;
  logits?: Float32Array;
  top5?: { id: number; prob: number; label: string }[];
  error?: string;
  cacheHit?: boolean;
};

const MODEL = "stories260K";
const SCHEMA = 2;
/** Runtime cap for `publishedFrames()` diagnostics; full frame history is not retained. */
const MAX_PUBLISHED_FRAMES = 12;

function dropPublishedHistory(frames: InspectionFrame[]): void {
  frames.length = 0;
}

function trimPublishedFrames(frames: InspectionFrame[]): void {
  while (frames.length > MAX_PUBLISHED_FRAMES) frames.shift();
}

function freezeSnapshot(snap: PositionSnapshot): PositionSnapshot {
  return {
    sessionId: snap.sessionId,
    position: snap.position,
    schemaVersion: snap.schemaVersion,
    floatCount: snap.floatCount,
    values: snap.values,
    descriptors: snap.descriptors,
    timingMs: snap.timingMs,
  };
}

function blockOutputsFromSnap(snap: PositionSnapshot): Float32Array {
  const out = new Float32Array(5 * 64);
  for (let l = 0; l < 5; l++) {
    const d = snap.descriptors.find((x) => x.stage === GC_STAGE_BLOCK_OUTPUT && x.layer === l);
    if (d) out.set(snap.values.subarray(d.offsetFloats, d.offsetFloats + 64), l * 64);
  }
  return out;
}

function compareSource(runId: number, side: "A" | "B", sessionId: number, p: number): SourceRef {
  return { kind: "compare", model: MODEL, schemaVersion: SCHEMA, runId, side, sessionId, p };
}

function generateSource(
  runId: number,
  side: "A" | "B",
  branchId: string,
  nodeId: string,
  p: number,
): SourceRef {
  return { kind: "generate", model: MODEL, schemaVersion: SCHEMA, runId, side, branchId, nodeId, p };
}

function lagLabel(displayedK: number | null, requestedK: number | null, delayed: boolean): string | null {
  if (!delayed || displayedK == null || requestedK == null || displayedK === requestedK) return null;
  return `Widok k=${displayedK} · oczekiwanie na k=${requestedK}`;
}

export function frameIsConsistent(frame: InspectionFrame): boolean {
  if (frame.target.sides === "A") {
    if (frame.B.status !== "absent") return false;
    if (frame.deltaAvailable) return false;
  }
  if (frame.A.status === "ready" && frame.B.status === "held") return false;
  if (frame.B.status === "ready" && frame.A.status === "held") return false;
  if (frame.A.status === "ready" && !frame.A.snapshot) return false;
  if (frame.B.status === "ready" && !frame.B.snapshot) return false;
  if (frame.A.snapshot && frame.A.source && frame.A.snapshot.position !== frame.A.source.p) return false;
  if (frame.B.snapshot && frame.B.source && frame.B.snapshot.position !== frame.B.source.p) return false;
  if (frame.deltaAvailable) {
    if (frame.A.status !== "ready" && frame.A.status !== "held") return false;
    if (frame.B.status !== "ready" && frame.B.status !== "held") return false;
  }
  if (frame.detail.status === "ready") {
    if (frame.detail.detailVersion !== frame.target.detailVersion) return false;
    if (!frame.detail.traceA && frame.A.status === "ready") return false;
  }
  for (const side of ["A", "B"] as const) {
    const expected = frame.target[side].source;
    const slot = frame[side];
    if (!expected) {
      if (slot.snapshot) return false;
      continue;
    }
    if (slot.source && sourceCacheKey(slot.source) !== sourceCacheKey(expected)) return false;
  }
  if (
    frame.lag.delayed &&
    frame.lag.displayedK != null &&
    frame.lag.requestedK != null &&
    frame.lag.displayedK === frame.lag.requestedK
  ) {
    return false;
  }
  return true;
}

export function createInspectionCoordinator(options: {
  transport: CoordinatorTransport;
  timeline?: TimelineController | null;
}): InspectionCoordinator {
  const { transport, timeline } = options;
  const store = createInspectionStore();
  const router = createInspectionRouter();
  const frames: InspectionFrame[] = [];

  let disposed = false;
  let epoch = 1;
  let mode: InspectionMode = "compare";
  let inspectVersion = 0;
  let detailVersion = 0;
  let nextRequest = 10_000;
  let nextFrameId = 1;
  let compare: CompareBundle | null = null;
  let comparePos = { A: 0, B: 0 };
  let detail: DetailAddress | null = null;
  let sampling = false;
  let consecutiveSkips = 0;
  let lastSampleK: number | null = null;
  let manualStrict = true;
  let lastManualK: number | null = null;

  let inflightSnapshots = 0;
  let inflightDetail = 0;
  let wanted: Target | null = null;
  let successor: Target | null = null;
  let detailWanted: Target | null = null;
  let detailSuccessor: Target | null = null;
  let flushTimer: (() => void) | null = null;
  let lastScrubSend = 0;

  const reads = new Map<string, SideRead>();
  const detailReads = new Map<string, { A?: OperationTrace; B?: OperationTrace; error?: string; target?: Target }>();

  const stats: CoordinatorStats = {
    published: 0,
    rejected: 0,
    skipped: 0,
    maxQueue: 0,
    maxInflight: 0,
    inconsistent: 0,
    forwards: 0,
    cacheHits: 0,
    lastManualOk: true,
  };

  let displayed: InspectionFrame | null = null;
  let requested: Target | null = null;
  let pending = false;
  let error: string | null = null;

  const unsubTransport = transport.subscribe((message) => {
    if (!disposed) onMessage(message);
  });
  let lastTimelineFrame: TimelineFrame | null = null;
  const unsubFrame = timeline?.subscribeFrame((frame) => {
    lastTimelineFrame = frame;
    if (!disposed) onTimelineFrame(frame);
  }) ?? null;

  function publishStore(): void {
    const state: InspectionStoreState = {
      requested,
      displayed,
      pending,
      error,
      computeBlocked: pending || !displayed || displayed.lag.delayed || !!error,
    };
    store.publish(state, { ...stats });
  }

  function bumpInspect(): void {
    inspectVersion += 1;
  }

  function currentRunId(): number | null {
    if (mode === "compare") return compare?.runId ?? null;
    return timeline?.getSnapshot().runId ?? null;
  }

  function sideTargetFromCompare(side: "A" | "B"): TargetSide {
    if (!compare) return { ...EMPTY_SIDE_TARGET, status: "absent", reason: "no compare" };
    if (mode === "generate" && timeline?.getSnapshot().activeConfig?.sides === "A" && side === "B") {
      return { ...EMPTY_SIDE_TARGET };
    }
    const sessionId = side === "A" ? compare.sessionIdA : compare.sessionIdB;
    const p = side === "A" ? comparePos.A : comparePos.B;
    const ids = side === "A" ? compare.idsA : compare.idsB;
    if (p < 0 || p >= ids.length) {
      return { source: null, status: "missing", reason: "position before BOS or beyond prefix", pinned: false, actualP: null, endStep: null };
    }
    return {
      source: compareSource(compare.runId, side, sessionId, p),
      status: "ready",
      reason: null,
      pinned: false,
      actualP: p,
      endStep: null,
    };
  }

  function sideTargetFromSnapshotFallback(side: "A" | "B", k: number | null, sides: "A" | "AB"): TargetSide | null {
    if (sides === "A" && side === "B") return null;
    const snap = timeline?.getSnapshot();
    const run = currentRunId();
    if (!snap || run == null || snap.runId !== run) return null;
    const view = snap.sides[side];
    if (!view || view.status === "unavailable" || view.status === "missing") return null;
    const cursorK = k ?? snap.k;
    const position = view.promptLength - 1 + cursorK;
    if (position < 0) return null;
    const chip = view.chips.find((c) => c.position === position);
    if (!chip?.address || chip.address.runId !== run) return null;
    return {
      source: generateSource(chip.address.runId, side, chip.address.branchId, chip.address.nodeId, position),
      status: "ready",
      reason: null,
      pinned: false,
      actualP: position,
      endStep: null,
    };
  }

  function reconcileTarget(target: Target): Target {
    if (mode !== "generate" || target.sides !== "AB") return target;
    const frame = lastTimelineFrame;
    if (!frame) return target;
    let { A, B } = target;
    if (!A.source && A.status === "unavailable" && A.reason === "side missing after sync") {
      const fix = sideTargetFromSnapshotFallback("A", frame.k, target.sides);
      if (fix?.source) A = fix;
    }
    if (!B.source && B.status === "unavailable" && B.reason === "side missing after sync") {
      const fix = sideTargetFromSnapshotFallback("B", frame.k, target.sides);
      if (fix?.source) B = fix;
    }
    if (A === target.A && B === target.B) return target;
    return { ...target, A, B };
  }

  function sideTargetFromTimeline(frame: TimelineFrame, side: "A" | "B", sides: "A" | "AB"): TargetSide {
    if (sides === "A" && side === "B") return { ...EMPTY_SIDE_TARGET };
    const slot = frame[side];
    if (!slot) {
      const fallback = sideTargetFromSnapshotFallback(side, frame.k, sides);
      if (fallback) return fallback;
      return { ...EMPTY_SIDE_TARGET, status: "unavailable", reason: "side missing after sync" };
    }
    if (slot.status === "missing" || slot.position == null || !slot.address) {
      return {
        source: null,
        status: slot.status === "missing" ? "missing" : "unavailable",
        reason: slot.status === "missing" ? "before BOS" : "no node",
        pinned: false,
        actualP: slot.position,
        endStep: null,
      };
    }
    const pinned = slot.status === "ended" || slot.status === "stopped";
    return {
      source: generateSource(slot.address.runId, side, slot.address.branchId, slot.address.nodeId, slot.position),
      status: "ready",
      reason: pinned ? slot.status : null,
      pinned,
      actualP: slot.position,
      endStep: slot.endStep ?? (pinned ? slot.position - ((timeline?.getSnapshot().sides[side]?.promptLength ?? 1) - 1) : null),
    };
  }

  function buildTarget(frame?: TimelineFrame | null): Target {
    const snap = timeline?.getSnapshot();
    const sides = mode === "generate" ? snap?.activeConfig?.sides ?? "AB" : "AB";
    const cursorVersion = frame?.cursorVersion ?? lastTimelineFrame?.cursorVersion ?? 0;
    const k = mode === "generate" ? (frame?.k ?? snap?.k ?? 0) : null;
    return {
      sourceEpoch: epoch,
      cursorVersion,
      inspectVersion,
      mode,
      sides,
      k,
      comparePositions: mode === "compare" ? { ...comparePos } : null,
      A: mode === "compare" ? sideTargetFromCompare("A") : frame ? sideTargetFromTimeline(frame, "A", sides) : { ...EMPTY_SIDE_TARGET, status: "unavailable", reason: "waiting for generate" },
      B: sides === "A" ? { ...EMPTY_SIDE_TARGET } : mode === "compare" ? sideTargetFromCompare("B") : frame ? sideTargetFromTimeline(frame, "B", sides) : { ...EMPTY_SIDE_TARGET, status: "unavailable", reason: "waiting for generate" },
      detailVersion,
      detail,
    };
  }

  function queueDepth(): number {
    return (wanted ? 1 : 0) + (successor ? 1 : 0) + (detailWanted ? 1 : 0) + (detailSuccessor ? 1 : 0);
  }

  function noteQueue(): void {
    stats.maxQueue = Math.max(stats.maxQueue, queueDepth());
    stats.maxInflight = Math.max(stats.maxInflight, inflightSnapshots + inflightDetail);
  }

  function syncInflightCounts(): void {
    let snap = 0;
    let det = 0;
    for (const slot of router.pending.values()) {
      if (slot.slot === "snapshot") snap += 1;
      else if (slot.slot === "detail") det += 1;
    }
    inflightSnapshots = snap;
    inflightDetail = det;
  }

  function cancelInflightDetail(): void {
    const wantedIndex = detail?.outputIndex ?? null;
    for (const [id, slot] of router.pending) {
      if (slot.slot !== "detail") continue;
      if (wantedIndex == null || slot.operation?.index !== wantedIndex) router.drop(id);
    }
  }

  function commitHeldFrame(target: Target): void {
    const playing = timeline?.getSnapshot().playback === "playing";
    if (!playing && snapshotsReady(target) && neededSides(target).length > 0) return;
    const held = holdFrame(target);
    if (!held) return;
    const last = frames.at(-1);
    if (
      last &&
      last.target.k === target.k &&
      last.lag.requestedK === target.k &&
      last.lag.displayedK === held.lag.displayedK
    ) {
      displayed = { ...held, frameId: last.frameId };
      pending = inflightSnapshots + inflightDetail > 0 || !!wanted || !!successor || !!detailWanted;
      publishStore();
      return;
    }
    const frame: InspectionFrame = { ...held, frameId: nextFrameId++ };
    if (!frameIsConsistent(frame)) {
      stats.inconsistent += 1;
      displayed = frame;
      pending = true;
      publishStore();
      return;
    }
    displayed = frame;
    frames.push(frame);
    trimPublishedFrames(frames);
    stats.published += 1;
    maybeFetchParents(frame);
    pending = inflightSnapshots + inflightDetail > 0 || !!wanted || !!successor || !!detailWanted;
    publishStore();
  }

  function scheduleFlush(immediate: boolean): void {
    const scrubbing = timeline?.getSnapshot().playback === "scrubbing";
    const delay = immediate || !scrubbing ? 0 : Math.max(0, 33 - (transport.now() - lastScrubSend));
    flushTimer?.();
    flushTimer = transport.schedule(() => {
      flushTimer = null;
      flush();
    }, delay);
  }

  function neededSides(target: Target): TargetSide[] {
    const out: TargetSide[] = [];
    if (target.A.source && target.A.status === "ready") out.push(target.A);
    if (target.sides === "AB" && target.B.source && target.B.status === "ready") out.push(target.B);
    return out;
  }

  function snapshotInflightFor(key: string): boolean {
    for (const pendingSlot of router.pending.values()) {
      if (pendingSlot.slot === "snapshot" && pendingSlot.sourceKey === key) return true;
    }
    return false;
  }

  function ensureSnapshotFetches(base: Target | null): void {
    if (!base || mode !== "generate" || disposed) return;
    const target = reconcileTarget(base);
    const gained =
      (!base.A.source && target.A.source && target.A.status === "ready") ||
      (base.sides === "AB" && !base.B.source && target.B.source && target.B.status === "ready");
    if (!gained) return;
    if (requested) {
      requested = {
        ...target,
        inspectVersion: requested.inspectVersion,
        detailVersion: requested.detailVersion,
      };
    }
    let launched = 0;
    for (const side of neededSides(target)) {
      const key = readKey(side.source!);
      if (reads.get(key)?.snapshot) continue;
      if (snapshotInflightFor(key)) continue;
      const before = inflightSnapshots;
      postResolve(target, side);
      if (inflightSnapshots > before) launched += 1;
    }
    if (launched > 0) {
      pending = true;
      noteQueue();
      publishStore();
    }
  }

  function readKey(source: SourceRef): string {
    return sourceCacheKey(source);
  }

  function detailPackKey(target: Target): string {
    const a = target.A.source ? readKey(target.A.source) : "-";
    const b = target.sides === "AB" && target.B.source ? readKey(target.B.source) : "-";
    return `${target.detailVersion}|${a}|${b}`;
  }

  function packComplete(target: Target, pack: { A?: OperationTrace; B?: OperationTrace; error?: string } | undefined): boolean {
    if (!pack) return false;
    if (pack.error) return true;
    if (!target.detail) return false;
    for (const side of ["A", "B"] as const) {
      const source = target[side].source;
      if (source && detailIndex(target.detail, source) != null && !pack[side]) return false;
    }
    return true;
  }

  function latestCompleteDetail(requestedTarget: Target): Target | null {
    let best: Target | null = null;
    for (const pack of detailReads.values()) {
      const candidate = pack.target;
      if (!candidate?.detail) continue;
      if (candidate.detailVersion !== requestedTarget.detailVersion) continue;
      if (!packComplete(candidate, pack)) continue;
      if (!snapshotsReady(candidate) && neededSides(candidate).length > 0) continue;
      if (!best || (candidate.k ?? -1) >= (best.k ?? -1)) best = candidate;
    }
    return best;
  }

  function snapshotsReady(target: Target): boolean {
    for (const side of neededSides(target)) {
      const hit = reads.get(readKey(side.source!));
      if (!hit?.snapshot) return false;
    }
    return neededSides(target).length > 0 || target.A.status !== "ready";
  }

  function postResolve(target: Target, side: TargetSide): void {
    if (!side.source) return;
    const key = readKey(side.source);
    const cached = reads.get(key);
    if (cached?.snapshot) {
      stats.cacheHits += 1;
      return;
    }
    const requestId = nextRequest++;
    inflightSnapshots += 1;
    router.track({
      requestId,
      kind: "resolveInspection",
      epoch,
      runId: currentRunId(),
      cursorVersion: target.cursorVersion,
      inspectVersion: target.inspectVersion,
      detailVersion: target.detailVersion,
      side: side.source.side,
      sourceKey: key,
      slot: "snapshot",
    });
    transport.post({
      type: "resolveInspection",
      requestId,
      runId: currentRunId() ?? 0,
      source: side.source,
    });
    noteQueue();
  }

  function postDetail(target: Target, side: "A" | "B"): void {
    const slot = side === "A" ? target.A : target.B;
    if (!slot.source || !target.detail) return;
    const packKey = detailPackKey(target);
    const pendingPack = detailReads.get(packKey) ?? {};
    pendingPack.target = target;
    detailReads.set(packKey, pendingPack);
    const index = detailIndex(target.detail, slot.source);
    if (index == null) return;
    const { layer, stage, operator = "stage", t, head } = target.detail;
    const requestId = nextRequest++;
    inflightDetail += 1;
    router.track({
      requestId,
      kind: "inspectOperation",
      epoch,
      runId: currentRunId(),
      cursorVersion: target.cursorVersion,
      inspectVersion: target.inspectVersion,
      detailVersion: target.detailVersion,
      side,
      sourceKey: readKey(slot.source),
      operation: { layer, stage, index, operator, t },
      detailPackKey: detailPackKey(target),
      slot: "detail",
    });
    transport.post({
      type: "inspectOperation",
      requestId,
      runId: currentRunId() ?? 0,
      revision: requestId,
      sessionId: slot.source.kind === "compare" ? slot.source.sessionId : 0,
      position: slot.source.p,
      source: slot.source,
      layer: target.detail.layer,
      stage: target.detail.stage,
      operator, head, t,
      outputIndex: index,
      side,
    });
    noteQueue();
  }

  function flush(): void {
    if (disposed) return;
    lastScrubSend = transport.now();
    if (inflightSnapshots === 0 && wanted) {
      const target = reconcileTarget(wanted);
      wanted = successor;
      successor = null;
      requested = target;
      pending = true;
      let launched = 0;
      for (const side of neededSides(target)) {
        const before = inflightSnapshots;
        postResolve(target, side);
        if (inflightSnapshots > before) launched += 1;
      }
      if (launched === 0) maybePublish(target);
    } else if (wanted) {
      successor = wanted;
      wanted = null;
    }
    if (inflightDetail === 0 && detailWanted) {
      const target = detailWanted;
      detailWanted = detailSuccessor;
      detailSuccessor = null;
      if (target.detail && snapshotsReady(target)) {
        if (target.A.source) postDetail(target, "A");
        if (target.sides === "AB" && target.B.source) postDetail(target, "B");
        if (inflightDetail === 0) maybePublish(target);
      }
    }
    const playing = timeline?.getSnapshot().playback === "playing";
    if (
      playing &&
      requested &&
      displayed &&
      inflightSnapshots + inflightDetail > 0 &&
      (requested.k ?? -1) > (displayed.lag.displayedK ?? displayed.target.k ?? -1)
    ) {
      commitHeldFrame(requested);
    }
    noteQueue();
    publishStore();
  }

  let temporalWanted = false;

  function parentSourceOf(source: SourceRef | null): SourceRef | null {
    if (!source || source.p <= 0) return null;
    if (source.kind === "compare") return { ...source, p: source.p - 1 };
    const chips = timeline?.getSnapshot().sides?.[source.side]?.chips ?? [];
    const parentChip = chips.find((chip) => chip.position === source.p - 1);
    if (!parentChip || parentChip.address.runId !== source.runId || parentChip.address.branchId !== source.branchId) return null;
    return generateSource(source.runId, source.side, parentChip.address.branchId, parentChip.address.nodeId, source.p - 1);
  }

  function parentFrameOf(side: SideFrame, playing: boolean, target: Target): SideFrame {
    const end = side.source && target[side.source.side].endStep;
    if (end != null && target.k != null && target.k > end)
      return { ...EMPTY_SIDE_FRAME, status: "missing", reason: "after end" };
    if (side.status === "absent") return { ...EMPTY_SIDE_FRAME };
    const parent = parentSourceOf(side.source);
    if (!parent) {
      return { ...EMPTY_SIDE_FRAME, status: "missing", reason: side.source && side.source.p <= 0 ? "before BOS" : "no parent", source: null };
    }
    const hit = reads.get(readKey(parent));
    if (hit?.snapshot) {
      return {
        source: parent,
        status: "ready",
        reason: null,
        snapshot: freezeSnapshot(hit.snapshot),
        session: hit.session ?? null,
        prefixIds: hit.session?.ids ?? null,
        prefixLabels: hit.session?.tokenLabels ?? null,
        logits: hit.logits ?? logitsFromSnapshot(hit.snapshot, 512),
        top5: hit.top5 ?? null,
        blockOutputs: blockOutputsFromSnap(hit.snapshot),
      };
    }
    return {
      ...EMPTY_SIDE_FRAME,
      status: "missing",
      reason: playing ? "parent sample unavailable during Play" : "parent not cached",
      source: parent,
    };
  }

  function maybeFetchParents(frame: InspectionFrame): void {
    if (!temporalWanted) return;
    const playing = timeline?.getSnapshot().playback === "playing";
    if (playing) return;
    const target = frame.target;
    for (const side of [frame.parentA, frame.parentB]) {
      if (!side?.source || side.status === "ready") continue;
      postResolve(target, {
        source: side.source,
        status: "ready",
        reason: null,
        pinned: false,
        actualP: side.source.p,
        endStep: null,
      });
    }
  }

  function sideFrameFromRead(targetSide: TargetSide): SideFrame {
    if (targetSide.status !== "ready" || !targetSide.source) {
      return {
        ...EMPTY_SIDE_FRAME,
        status: targetSide.status,
        reason: targetSide.reason,
        source: targetSide.source,
      };
    }
    const hit = reads.get(readKey(targetSide.source));
    if (!hit?.snapshot) {
      return { ...EMPTY_SIDE_FRAME, status: "missing", reason: hit?.error ?? "snapshot pending", source: targetSide.source };
    }
    return {
      source: targetSide.source,
      status: "ready",
      reason: targetSide.reason,
      snapshot: freezeSnapshot(hit.snapshot),
      session: hit.session ?? null,
      prefixIds: hit.session?.ids ?? null,
      prefixLabels: hit.session?.tokenLabels ?? null,
      logits: hit.logits ?? logitsFromSnapshot(hit.snapshot, 512),
      top5: hit.top5 ?? null,
      blockOutputs: blockOutputsFromSnap(hit.snapshot),
    };
  }

  function holdFrame(target: Target): InspectionFrame | null {
    if (!displayed) return null;
    if (displayed.target.sourceEpoch !== target.sourceEpoch) return null;
    if (displayed.target.mode !== target.mode) return null;
    const heldA: SideFrame = { ...displayed.A, status: displayed.A.status === "ready" ? "held" : displayed.A.status };
    const heldB: SideFrame =
      target.sides === "A"
        ? { ...EMPTY_SIDE_FRAME }
        : { ...displayed.B, status: displayed.B.status === "ready" ? "held" : displayed.B.status };
    const displayedK = displayed.lag.displayedK ?? displayed.target.k;
    const heldTarget: Target = {
      ...displayed.target,
      k: target.k,
      cursorVersion: target.cursorVersion,
      inspectVersion: target.inspectVersion,
      detailVersion: target.detailVersion,
      detail: target.detail,
      mode: target.mode,
      sides: target.sides,
      A: heldA.status === "held" ? displayed.target.A : target.A,
      B: heldB.status === "held" ? displayed.target.B : target.B,
    };
    return {
      frameId: displayed.frameId,
      target: heldTarget,
      A: heldA,
      B: heldB,
      deltaAvailable: displayed.deltaAvailable,
      detail: { ...displayed.detail, status: displayed.detail.status === "ready" ? "held" : displayed.detail.status },
      lag: {
        delayed: true,
        displayedK,
        requestedK: target.k,
        label: lagLabel(displayedK, target.k, true),
      },
      parentA: displayed.parentA,
      parentB: displayed.parentB,
    };
  }

  function maybePublish(target: Target): void {
    target = reconcileTarget(target);
    if (target.sourceEpoch !== epoch) return;
    if (!snapshotsReady(target) && neededSides(target).length > 0) {
      commitHeldFrame(target);
      return;
    }
    const A = sideFrameFromRead(target.A);
    const B = target.sides === "A" ? { ...EMPTY_SIDE_FRAME } : sideFrameFromRead(target.B);
    if (target.sides === "AB" && A.status === "ready" && B.status !== "ready" && B.status !== "missing" && B.status !== "absent" && B.status !== "unavailable") {
      return;
    }
    if (target.sides === "AB" && B.status === "ready" && A.status !== "ready" && A.status !== "missing") {
      return;
    }
    let detailFrame = {
      status: "absent" as SlotStatus,
      reason: null as string | null,
      address: target.detail,
      detailVersion: target.detailVersion,
      traceA: null as OperationTrace | null,
      traceB: null as OperationTrace | null,
    };
    if (target.detail) {
      const pack = detailReads.get(detailPackKey(target));
      if (!packComplete(target, pack)) {
        if (inflightDetail === 0) {
          detailWanted = target;
          scheduleFlush(true);
        }
        const fallback = latestCompleteDetail(target);
        if (fallback && fallback !== target && detailPackKey(fallback) !== detailPackKey(target)) {
          maybePublish(fallback);
          if (displayed && requested) {
            displayed = {
              ...displayed,
              lag: {
                delayed: true,
                displayedK: displayed.target.k,
                requestedK: requested.k,
                label: lagLabel(displayed.target.k, requested.k, true),
              },
            };
            pending = true;
            publishStore();
          }
          return;
        }
        if (displayed) {
          commitHeldFrame(target);
          if (displayed && displayed.detail.status !== "missing") {
            displayed = {
              ...displayed,
              detail: { status: "missing", reason: "detail pending", address: target.detail, detailVersion: target.detailVersion, traceA: null, traceB: null },
            };
          }
        }
        pending = true;
        publishStore();
        return;
      }
      if (!pack?.error && (!pack?.A || (target.B.source && !pack.B))) {
        detailFrame = { ...detailFrame, status: "unavailable", reason: "N/A · outside prefix",
          traceA: pack?.A ?? null, traceB: pack?.B ?? null };
      } else if (pack?.error) {
        detailFrame = { ...detailFrame, status: "unavailable", reason: pack.error };
      } else {
        detailFrame = {
          status: "ready",
          reason: null,
          address: target.detail,
          detailVersion: target.detailVersion,
          traceA: pack?.A ?? null,
          traceB: pack?.B ?? null,
        };
      }
    }
    const delayed = sampling && lastSampleK != null && target.k != null && target.k !== (timeline?.getSnapshot().k ?? target.k);
    const displayedK = target.k;
    const requestedK = timeline?.getSnapshot().k ?? target.k;
    const playing = timeline?.getSnapshot().playback === "playing";
    const frame: InspectionFrame = {
      frameId: nextFrameId++,
      target,
      A,
      B,
      deltaAvailable:
        target.sides === "AB" &&
        (A.status === "ready" || A.status === "held") &&
        (B.status === "ready" || B.status === "held") &&
        !!A.snapshot &&
        !!B.snapshot,
      detail: detailFrame,
      lag: {
        delayed: delayed || (requestedK != null && displayedK != null && requestedK !== displayedK && sampling),
        displayedK,
        requestedK,
        label: lagLabel(displayedK, requestedK, sampling && requestedK !== displayedK),
      },
      parentA: parentFrameOf(A, !!playing, target),
      parentB: target.sides === "A" ? { ...EMPTY_SIDE_FRAME } : parentFrameOf(B, !!playing, target),
    };
    if (!frameIsConsistent(frame)) {
      stats.inconsistent += 1;
      return;
    }
    displayed = frame;
    frames.push(frame);
    trimPublishedFrames(frames);
    stats.published += 1;
    maybeFetchParents(frame);
    pending = inflightSnapshots + inflightDetail > 0 || !!wanted || !!successor;
    error = A.status === "unavailable" ? A.reason : B.status === "unavailable" ? B.reason : null;
    if (manualStrict && lastManualK != null && frame.target.k === lastManualK) stats.lastManualOk = true;
    if (sampling && requestedK != null && displayedK === requestedK) {
      sampling = false;
      consecutiveSkips = 0;
    }
    publishStore();
  }

  function enqueue(target: Target, immediate: boolean): void {
    target = reconcileTarget(target);
    if (inflightSnapshots > 0) {
      if (wanted) stats.skipped += 1;
      wanted = target;
      successor = null;
      const playing = timeline?.getSnapshot().playback === "playing";
      if (playing && !manualStrict) {
        consecutiveSkips += 1;
        if (consecutiveSkips >= 2) sampling = true;
      }
      commitHeldFrame(target);
      pending = true;
      noteQueue();
      publishStore();
      return;
    }
    requested = target;
    wanted = target;
    scheduleFlush(immediate);
  }

  let activeRun: number | null = null;
  function onTimelineFrame(frame: TimelineFrame): void {
    if (mode !== "generate") return;
    const run = currentRunId();
    const runChanged = run !== activeRun;
    if (runChanged) {
      activeRun = run;
      epoch++;
      cancelInflightDetail();
      resetReads();
      dropPublishedHistory(frames);
      displayed = requested = null;
      error = null;
      pending = run != null;
      sampling = false;
      consecutiveSkips = 0;
      publishStore();
    }
    if (run == null || (!frame.A?.address && !frame.B?.address)) return;
    const target = buildTarget(frame);
    const immediate = timeline?.getSnapshot().playback !== "scrubbing";
    enqueue(target, immediate || manualStrict);
    if (runChanged) ensureSnapshotFetches(requested);
    manualStrict = false;
  }

  function onMessage(message: Record<string, unknown>): void {
    const type = String(message.type ?? "");
    if (type === "resolveInspection" || type === "inspectOperation" ||
        (typeof message.requestId === "number" && router.pending.has(message.requestId))) {
      const decision = router.correlate(message, {
        epoch,
        inspectVersion,
        detailVersion,
        runId: currentRunId(),
      });
      const slot = typeof message.requestId === "number" ? router.drop(message.requestId) : undefined;
      if (!slot) {
        stats.rejected++;
        if (type === "inspectOperation") inflightDetail = Math.max(0, inflightDetail - 1);
        else if (type === "resolveInspection") inflightSnapshots = Math.max(0, inflightSnapshots - 1);
        pending = inflightSnapshots + inflightDetail > 0 || !!wanted || !!successor || !!detailWanted;
        if (wanted || detailWanted || successor) {
          flushTimer?.();
          flushTimer = null;
          flush();
        }
        publishStore();
        return;
      }
      let invalid = decision.accept ? null : decision.reason;
      if (!invalid && slot.slot === "snapshot" && message.ok === true) {
        const snap = message.snapshot as PositionSnapshot;
        const source = message.source as SourceRef;
        const session = message.session as SessionInfo | undefined;
        const validation = validateSnapshot(snap);
        if (!validation.ok) invalid = validation.error;
        else if (snap.position !== source.p || (source.kind === "compare" && snap.sessionId !== source.sessionId) ||
          (session?.sessionId != null && session.sessionId !== snap.sessionId)) invalid = "snapshot identity mismatch";
      }
      if (invalid) {
        stats.rejected++;
        syncInflightCounts();
        if (slot.epoch === epoch && slot.detailVersion === detailVersion) error = invalid;
        pending = inflightSnapshots + inflightDetail > 0;
        if (wanted || detailWanted) scheduleFlush(true);
        publishStore();
        return;
      }
      if (slot.slot === "snapshot") {
        inflightSnapshots = Math.max(0, inflightSnapshots - 1);
        if (message.ok === true && message.snapshot && slot.sourceKey) {
          if (message.cacheHit === true) stats.cacheHits += 1;
          else stats.forwards += 1;
          reads.set(slot.sourceKey, {
            side: slot.side ?? "A",
            source: message.source as SourceRef,
            snapshot: message.snapshot as PositionSnapshot,
            session: message.session as SessionInfo,
            logits: message.logits as Float32Array,
            top5: message.top5 as SideRead["top5"],
            cacheHit: message.cacheHit === true,
          });
        } else if (slot.sourceKey) {
          reads.set(slot.sourceKey, {
            side: slot.side ?? "A",
            source: (message.source as SourceRef) ?? reads.get(slot.sourceKey)?.source!,
            error: String(message.error ?? "resolve failed"),
          });
          error = String(message.error ?? "resolve failed");
        }
        ensureSnapshotFetches(requested);
        if (inflightSnapshots === 0 && requested) maybePublish(requested);
        if (inflightSnapshots === 0 && (wanted || successor)) scheduleFlush(true);
      } else if (slot.slot === "detail") {
        inflightDetail = Math.max(0, inflightDetail - 1);
        const key = slot.detailPackKey ?? `${slot.detailVersion}`;
        const pack = detailReads.get(key) ?? {};
        if (message.ok === true && message.trace) {
          if (slot.side === "B") pack.B = message.trace as OperationTrace;
          else pack.A = message.trace as OperationTrace;
        } else {
          pack.error = String(message.error ?? "trace failed");
        }
        detailReads.set(key, pack);
        if (inflightDetail === 0 && requested && pack.target && packComplete(pack.target, pack)) maybePublish(requested);
        if (inflightDetail === 0 && detailWanted) scheduleFlush(true);
      }
      pending = inflightSnapshots + inflightDetail > 0;
      noteQueue();
      publishStore();
      return;
    }
    if (type === "compare" && message.ok === true) {
      // Compare results are injected through setCompare from the host in C.
    }
  }

  function resetReads(): void {
    reads.clear();
    detailReads.clear();
    router.clear();
    inflightSnapshots = 0;
    inflightDetail = 0;
    wanted = null;
    successor = null;
    detailWanted = null;
    detailSuccessor = null;
    flushTimer?.();
    flushTimer = null;
  }

  publishStore();

  return {
    store,
    setMode(next) {
      if (mode === next) return;
      mode = next;
      epoch += 1;
      bumpInspect();
      resetReads();
      dropPublishedHistory(frames);
      displayed = null;
      error = null;
      sampling = false;
      consecutiveSkips = 0;
      manualStrict = true;
      const target = buildTarget(timeline?.getSnapshot() ? undefined : null);
      requested = target;
      pending = next === "generate" || !!compare;
      publishStore();
      if (next === "compare" && compare) enqueue(buildTarget(), true);
      if (next === "generate" && lastTimelineFrame) onTimelineFrame(lastTimelineFrame);
    },
    setCompare(bundle) {
      compare = bundle;
      if (bundle) {
        comparePos = { A: bundle.positionA, B: bundle.positionB };
        if (bundle.snapshotA) {
          reads.set(readKey(compareSource(bundle.runId, "A", bundle.sessionIdA, bundle.positionA)), {
            side: "A",
            source: compareSource(bundle.runId, "A", bundle.sessionIdA, bundle.positionA),
            snapshot: bundle.snapshotA,
            session: {
              sessionId: bundle.sessionIdA,
              schemaVersion: 2,
              ids: bundle.idsA,
              tokenLabels: bundle.labelsA,
              nLayers: 5,
              dim: 64,
              nHeads: 8,
              seqLen: 512,
            },
          });
        }
        if (bundle.snapshotB) {
          reads.set(readKey(compareSource(bundle.runId, "B", bundle.sessionIdB, bundle.positionB)), {
            side: "B",
            source: compareSource(bundle.runId, "B", bundle.sessionIdB, bundle.positionB),
            snapshot: bundle.snapshotB,
            session: {
              sessionId: bundle.sessionIdB,
              schemaVersion: 2,
              ids: bundle.idsB,
              tokenLabels: bundle.labelsB,
              nLayers: 5,
              dim: 64,
              nHeads: 8,
              seqLen: 512,
            },
          });
        }
      }
      if (mode === "compare") {
        epoch += 1;
        bumpInspect();
        enqueue(buildTarget(), true);
      }
    },
    setComparePositions(positionA, positionB) {
      comparePos = { A: positionA, B: positionB };
      if (mode !== "compare") return;
      bumpInspect();
      enqueue(buildTarget(), true);
    },
    setTemporalWanted(wanted) {
      temporalWanted = wanted;
      if (displayed) maybeFetchParents(displayed);
    },
    setDetail(next) {
      const same =
        (!detail && !next) ||
        (!!detail &&
          !!next &&
          detail.layer === next.layer &&
          detail.stage === next.stage &&
          detail.operator === next.operator && detail.head === next.head && detail.t === next.t &&
          detail.termIndex === next.termIndex && detail.outputIndex === next.outputIndex &&
          detail.lod === next.lod);
      if (same) return;
      detail = next;
      detailVersion += 1;
      cancelInflightDetail();
      detailReads.clear();
      if (displayed) {
        displayed = {
          ...displayed,
          detail: {
            status: "missing",
            reason: "detail changed",
            address: next,
            detailVersion,
            traceA: null,
            traceB: null,
          },
        };
      }
      const base = requested ?? displayed?.target ?? null;
      if (base) {
        const target = { ...base, detail, detailVersion };
        requested = target;
        detailWanted = target;
        scheduleFlush(true);
      }
      publishStore();
    },
    noteManualTime() {
      manualStrict = true;
      sampling = false;
      consecutiveSkips = 0;
      lastManualK = timeline?.getSnapshot().k ?? requested?.k ?? null;
    },
    retry() {
      if (!requested) return;
      error = null;
      enqueue({ ...requested, inspectVersion: ++inspectVersion }, true);
    },
    getStats: () => ({ ...stats }),
    hasSnapshot: source=>!!reads.get(readKey(source))?.snapshot,
    publishedFrames: () => frames.slice(),
    dispose() {
      if (disposed) return;
      disposed = true;
      resetReads();
      unsubTransport();
      unsubFrame?.();
    },
  };
}

export { snapshotFromGenCapture };
