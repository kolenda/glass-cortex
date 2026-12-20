import {
  DEFAULT_DRAFT,
  TIMELINE_RATES,
  normalizeSeed,
  validateDraft,
  type FrameSide,
  type NodeAddress,
  type Playback,
  type PreviewSlot,
  type RunPhase,
  type SideTermination,
  type SideView,
  type TimelineAction,
  type TimelineDraft,
  type TimelineFrame,
  type TimelineSide,
  type TimelineSnapshot,
  type TokenChip,
} from "./timelineTypes.ts";

export type TimelineTransport = {
  post(message: Record<string, unknown>): void;
  subscribe(listener: (message: Record<string, unknown>) => void): () => void;
  now(): number;
  schedule(callback: () => void, delayMs: number): () => void;
};

type PathNode = { nodeId: string; tokenId: number; label: string; position: number };

type SidePath = {
  branchId: string;
  promptLength: number;
  nodes: PathNode[];
  tipId: string;
  rngAfterHex: string;
  termination: SideTermination | null;
  stopped: boolean;
  unavailable: boolean;
};

type Summary = {
  side: TimelineSide;
  branchId: string;
  tipId: string;
  rngAfterHex: string;
  promptLength: number;
  tokenIds: number[];
  nodeIds: string[];
  labels?: string[];
  termination: { reason: string; separatorTokenId?: number; atNodeId: string; rngAfterHex?: string } | null;
};

const CONTEXT_CAP = 512;

export type TimelineController = {
  getSnapshot(): TimelineSnapshot;
  subscribe(listener: () => void): () => void;
  dispatch(action: TimelineAction): void;
  subscribeFrame(listener: (frame: TimelineFrame) => void): () => void;
  requestPreview(frame: TimelineFrame): void;
  dispose(): void;
};

export function createTimelineController(
  transport: TimelineTransport,
  options?: { vocabSize?: number | null; contextLimit?: number },
): TimelineController {
  let phase: RunPhase = "idle";
  let playback: Playback = "paused";
  let intention: "play" | "pause" | null = null;
  let runId: number | null = null;
  let revision = 0;
  let k = 0;
  let rate: (typeof TIMELINE_RATES)[number] = 5;
  let followLive = false;
  let scrub: { frozenKMin: number; frozenKMax: number } | null = null;
  let draft: TimelineDraft = { ...DEFAULT_DRAFT };
  let active: TimelineDraft | null = null;
  let vocabSize = options?.vocabSize ?? null;
  const contextLimit = Math.min(CONTEXT_CAP, options?.contextLimit ?? CONTEXT_CAP);
  let error: string | null = null;
  let fieldError: { side?: TimelineSide; message: string } | null = null;
  let confirmedMode: "idle" | "playing" | "paused" = "idle";
  const sides: Partial<Record<TimelineSide, SidePath>> = {};
  let stepRequest: number | null = null;
  let cursorVersion = 0;
  let nextRun = 1;
  let nextRequest = 1;
  let clockToken = 0;
  let cancelTimer: (() => void) | null = null;
  let disposed = false;
  const pendingStart: TimelineSide[] = [];
  let restarting = false;
  let pendingReplace: TimelineDraft | null = null;
  const previewWanted: Partial<Record<TimelineSide, { version: number; address: NodeAddress }>> = {};
  const previewState: Record<TimelineSide, PreviewSlot> = {
    A: { status: "empty", requestId: null },
    B: { status: "empty", requestId: null },
  };
  let previewFlush: (() => void) | null = null;
  let previewInflight = false;
  let previewLatest: TimelineFrame | null = null;
  let lastPreviewSend = 0;
  let roundOpen = false;
  const roundSides: Partial<Record<TimelineSide, SidePath>> = {};

  const listeners = new Set<() => void>();
  const frameListeners = new Set<(frame: TimelineFrame) => void>();
  let snapshot = buildSnapshot();
  let frame = buildFrame();

  const unsubscribeTransport = transport.subscribe((message) => {
    if (disposed) return;
    onMessage(message);
  });

  function publish(cursorChanged = false): void {
    if (cursorChanged) cursorVersion += 1;
    snapshot = buildSnapshot();
    const nextFrame = buildFrame();
    const frameChanged = cursorChanged || !sameFrame(frame, nextFrame);
    frame = nextFrame;
    for (const listener of listeners) listener();
    if (frameChanged) for (const listener of frameListeners) listener(frame);
  }

  function selectedSides(config: TimelineDraft): TimelineSide[] {
    return config.sides === "A" ? ["A"] : ["A", "B"];
  }

  function generatedCount(side: SidePath): number {
    return Math.max(0, side.nodes.length - side.promptLength);
  }

  function userCap(side: SidePath): number {
    const config = active;
    if (!config) return contextLimit;
    return Math.min(contextLimit, side.promptLength + config.maxNewTokens);
  }

  function atCap(side: SidePath): boolean {
    return side.nodes.length >= userCap(side);
  }

  function range(): { kMin: number; K: number } {
    const present = (["A", "B"] as const).map((name) => sides[name]).filter((side): side is SidePath => !!side);
    if (present.length === 0) return { kMin: 0, K: 0 };
    const kMin = Math.min(...present.map((side) => 1 - side.promptLength));
    const K = Math.max(0, ...present.map((side) => generatedCount(side)));
    return { kMin, K };
  }

  function canGenerate(): boolean {
    if (phase !== "ready") return false;
    return (["A", "B"] as const).some((name) => {
      const side = sides[name];
      return !!side && !side.termination && !side.stopped && !side.unavailable && !atCap(side);
    });
  }

  function playable(): boolean {
    if (phase !== "ready" && phase !== "finished" && phase !== "stopped") return false;
    const { K } = range();
    if (k < K) return phase === "ready" || phase === "finished" || phase === "stopped";
    if (phase === "finished" || phase === "stopped") return false;
    return canGenerate();
  }

  function buildSnapshot(): TimelineSnapshot {
    const errors = validateDraft(draft, vocabSize);
    const { kMin, K } = range();
    const view: Partial<Record<TimelineSide, SideView>> = {};
    for (const name of ["A", "B"] as const) {
      const side = sides[name];
      if (side && runId != null) view[name] = viewSide(name, side, runId, k);
    }
    const dirty = active != null && JSON.stringify(active) !== JSON.stringify(draft);
    return {
      phase,
      playback,
      confirmedMode,
      intention,
      runId,
      revision,
      k,
      K,
      kMin,
      rate,
      followLive,
      scrub: scrub ? { ...scrub } : null,
      draft: { ...draft },
      draftErrors: errors,
      activeConfig: active ? { ...active } : null,
      draftDirty: dirty,
      filtersEnabled: draft.temperature !== 0,
      vocabSize,
      contextLimit,
      sides: view,
      error,
      fieldError,
      stepInFlight: stepRequest != null,
      actions: {
        generate: Object.keys(errors).length === 0 && phase !== "starting" && phase !== "cancelling" && phase !== "syncing",
        play: playable() && playback !== "playing" && playback !== "scrubbing",
        pause: playback === "playing",
        stop: phase === "ready" || phase === "starting" || phase === "syncing",
        restart: active != null && phase !== "starting" && phase !== "cancelling",
        cancel: phase !== "idle" && phase !== "cancelling",
        previous: k > kMin && playback !== "scrubbing" && phase !== "idle",
        next: k < K && playback !== "scrubbing" && phase !== "idle",
      },
      preview: {
        A: { ...previewState.A },
        B: { ...previewState.B },
      },
    };
  }

  function viewSide(name: TimelineSide, side: SidePath, currentRun: number, cursor: number): SideView {
    const generated = generatedCount(side);
    const position = side.promptLength - 1 + cursor;
    const missing = position < 0;
    const ended = side.termination != null || atCap(side);
    const status: SideView["status"] = side.unavailable
      ? "unavailable"
      : side.stopped && cursor >= generated
        ? "stopped"
        : missing
          ? "missing"
          : ended && cursor >= generated
            ? "ended"
            : "live";
    const endNote = cursor > generated ? `koniec przy k=${generated}` : null;
    const chips: TokenChip[] = side.nodes.map((node) => {
      const nodeK = node.position - (side.promptLength - 1);
      const zone: TokenChip["zone"] =
        nodeK === cursor ? "current" : node.position < side.promptLength ? "prompt" : nodeK < cursor ? "past" : "future";
      return {
        address: { runId: currentRun, side: name, branchId: side.branchId, nodeId: node.nodeId },
        tokenId: node.tokenId,
        label: node.label,
        position: node.position,
        zone,
      };
    });
    return {
      side: name,
      branchId: side.branchId,
      promptLength: side.promptLength,
      generated,
      tipId: side.tipId,
      rngAfterHex: side.rngAfterHex,
      termination: side.termination,
      status,
      endNote: side.termination || side.stopped || atCap(side) ? endNote : null,
      cursor: { k: cursor, position: missing ? null : position, missing },
      chips,
    };
  }

  function frameSide(name: TimelineSide): FrameSide | null {
    const side = sides[name];
    if (!side || runId == null) return null;
    const position = side.promptLength - 1 + k;
    if (position < 0) return { address: null, position: null, status: "missing" };
    const generated = generatedCount(side);
    const ended = !!(side.termination || side.stopped || atCap(side));
    const node = side.nodes.find((item) => item.position === position);
    if (node) {
      const status: FrameSide["status"] = k < generated || !ended ? "ready" : side.stopped ? "stopped" : "ended";
      return {
        address: { runId, side: name, branchId: side.branchId, nodeId: node.nodeId },
        position: node.position,
        endStep: ended ? generated : undefined,
        status,
      };
    }
    if (k > generated && ended) {
      const last = side.nodes[side.nodes.length - 1];
      if (!last) return { address: null, position: null, status: "missing" };
      return {
        address: { runId, side: name, branchId: side.branchId, nodeId: last.nodeId },
        position: last.position,
        endStep: generated,
        status: side.stopped ? "stopped" : "ended",
      };
    }
    return { address: null, position: null, status: "missing" };
  }

  function buildFrame(): TimelineFrame {
    return { runId, cursorVersion, k, A: frameSide("A"), B: frameSide("B") };
  }

  function post(message: Record<string, unknown>): void {
    transport.post(message);
  }

  function allocRequest(): number {
    return nextRequest++;
  }

  function tips(): { A?: string; B?: string } {
    return { A: sides.A?.tipId, B: sides.B?.tipId };
  }

  function clearTimer(): void {
    clockToken += 1;
    cancelTimer?.();
    cancelTimer = null;
  }

  function arm(): void {
    clearTimer();
    if (disposed || playback !== "playing" || (phase !== "ready" && phase !== "finished" && phase !== "stopped")) return;
    const token = clockToken;
    cancelTimer = transport.schedule(() => {
      if (token !== clockToken) return;
      onTick();
    }, 1000 / rate);
  }

  function onTick(): void {
    cancelTimer = null;
    if (playback !== "playing") return;
    const { K } = range();
    if (k < K) {
      k += 1;
      if (k === K) followLive = true;
      publish(true);
      if (k === K && followLive && canGenerate()) arm();
      else if (k < K) arm();
      else finishIfIdle();
      return;
    }
    if (!followLive || !canGenerate()) {
      finishIfIdle();
      return;
    }
    if (stepRequest != null) return;
    issueStep();
  }

  function cloneSide(side: SidePath): SidePath {
    return {
      branchId: side.branchId,
      promptLength: side.promptLength,
      nodes: side.nodes.map((node) => ({ ...node })),
      tipId: side.tipId,
      rngAfterHex: side.rngAfterHex,
      termination: side.termination ? { ...side.termination } : null,
      stopped: side.stopped,
      unavailable: side.unavailable,
    };
  }

  function beginRound(): void {
    roundOpen = true;
    delete roundSides.A;
    delete roundSides.B;
    for (const name of ["A", "B"] as const) {
      const side = sides[name];
      if (side) roundSides[name] = cloneSide(side);
    }
  }

  function commitRound(): void {
    if (!roundOpen) return;
    for (const name of ["A", "B"] as const) {
      if (roundSides[name]) sides[name] = roundSides[name];
      delete roundSides[name];
    }
    roundOpen = false;
  }

  function discardRound(): void {
    roundOpen = false;
    delete roundSides.A;
    delete roundSides.B;
  }

  function finishIfIdle(): void {
    if (canGenerate()) return;
    if (phase === "ready") phase = "finished";
    playback = "paused";
    followLive = false;
    intention = null;
    clearTimer();
    publish(false);
  }

  function issueStep(): void {
    if (runId == null || stepRequest != null || !canGenerate()) return;
    const requestId = allocRequest();
    stepRequest = requestId;
    beginRound();
    confirmedMode = "playing";
    post({
      type: "genStep",
      runId,
      requestId,
      lastRevision: revision,
      expectedTips: tips(),
    });
    publish(false);
  }

  function applySummary(summary: Summary): void {
    const nodes: PathNode[] = summary.tokenIds.map((tokenId, index) => ({
      nodeId: summary.nodeIds[index] ?? `n${index + 1}`,
      tokenId,
      label: summary.labels?.[index] ?? String(tokenId),
      position: index,
    }));
    const termination = summary.termination
      ? {
          reason: summary.termination.reason === "eos" ? "eos" as const : "limit" as const,
          atNodeId: summary.termination.atNodeId,
        }
      : null;
    sides[summary.side] = {
      branchId: summary.branchId,
      promptLength: summary.promptLength,
      nodes,
      tipId: summary.tipId,
      rngAfterHex: summary.rngAfterHex,
      termination,
      stopped: false,
      unavailable: false,
    };
  }

  function markLocalLimits(): void {
    let changed = false;
    for (const name of ["A", "B"] as const) {
      const side = sides[name];
      if (!side || side.termination || side.stopped) continue;
      if (!atCap(side)) continue;
      const tip = side.nodes[side.nodes.length - 1];
      side.termination = {
        reason: "limit",
        limitCause: side.nodes.length >= contextLimit ? "context" : "user",
        atNodeId: tip?.nodeId ?? side.tipId,
      };
      changed = true;
    }
    if (changed && !canGenerate() && phase === "ready") phase = "finished";
  }

  function onMessage(message: Record<string, unknown>): void {
    if (message.type === "ready" && typeof message.vocabSize === "number") {
      vocabSize = message.vocabSize;
      publish(false);
      return;
    }
    if (typeof message.runId === "number" && runId != null && message.runId !== runId && message.type !== "genAck") return;
    if (message.type === "genAck" && message.command === "genStart" && message.branch) {
      const summary = message.branch as Summary;
      if (message.runId !== runId) return;
      applySummary(summary);
      const index = pendingStart.indexOf(summary.side);
      if (index >= 0) pendingStart.splice(index, 1);
      if (pendingStart.length === 0) {
        phase = "ready";
        k = 0;
        followLive = true;
        playback = "playing";
        intention = null;
        confirmedMode = "paused";
        publish(true);
        arm();
      } else {
        const next = pendingStart[0];
        const config = active;
        if (config && runId != null) {
          post({
            type: "genStart",
            runId,
            requestId: allocRequest(),
            side: next,
            prompt: next === "A" ? config.promptA : config.promptB,
            seedHex: config.seedHex,
            sampler: samplerOf(config),
            expectedTipId: null,
            maxNewTokens: config.maxNewTokens,
            orderedRequests: true,
          });
        }
        publish(false);
      }
      return;
    }
    if (message.type === "genDelta" && message.runId === runId) {
      applyDelta(message);
      return;
    }
    if (message.type === "genAck" && message.command === "genStep" && message.requestId === stepRequest) {
      stepRequest = null;
      commitRound();
      confirmedMode = "paused";
      markLocalLimits();
      if (phase === "stopping") phase = "stopped";
      if (followLive && playback === "playing") k = range().K;
      if (playback === "paused" || intention === "pause" || phase === "stopped") {
        playback = "paused";
        followLive = false;
        intention = null;
        clearTimer();
      } else if (intention === "play" || playback === "playing") {
        playback = "playing";
        intention = null;
        if (!canGenerate() && k >= range().K) finishIfIdle();
        else arm();
      }
      publish(true);
      return;
    }
    if (message.type === "genAck" && message.command === "genSync" && message.runId === runId) {
      const branches = (message.branches as Summary[] | undefined) ?? [];
      const keep = currentAddress();
      for (const name of ["A", "B"] as const) delete sides[name];
      for (const summary of branches) applySummary(summary);
      revision = typeof message.revision === "number" ? message.revision : revision;
      restoreCursor(keep);
      phase = canGenerate() ? "ready" : "finished";
      const wantPlay = intention === "play";
      intention = null;
      if (wantPlay && canGenerate()) {
        playback = "playing";
        followLive = true;
        arm();
      } else {
        playback = "paused";
        clearTimer();
      }
      publish(true);
      return;
    }
    if (message.type === "genAck" && message.command === "genCancel") {
      stepRequest = null;
      clearTimer();
      if (restarting && active) {
        restarting = false;
        beginGenerate(active);
        return;
      }
      if (pendingReplace) {
        const config = pendingReplace;
        pendingReplace = null;
        beginGenerate(config);
        return;
      }
      wipeRun();
      phase = "idle";
      playback = "paused";
      publish(true);
      return;
    }
    if (message.type === "genError") {
      onError(message);
      return;
    }
    if (message.type === "genPreview") onPreview(message);
  }

  function applyDelta(message: Record<string, unknown>): void {
    const sideName = message.side as TimelineSide;
    const side = (roundOpen ? roundSides[sideName] : sides[sideName]) ?? sides[sideName];
    const nextRevision = message.revision;
    if (!side || typeof nextRevision !== "number") return;
    if (nextRevision <= revision) return;
    if (nextRevision !== revision + 1) {
      discardRound();
      beginSync();
      return;
    }
    revision = nextRevision;
    if (message.kind === "token" && typeof message.tokenId === "number" && typeof message.nodeId === "string") {
      side.nodes.push({
        nodeId: message.nodeId,
        tokenId: message.tokenId,
        label: typeof message.label === "string" ? message.label : String(message.tokenId),
        position: typeof message.position === "number" ? message.position : side.nodes.length,
      });
      side.tipId = message.nodeId;
      if (typeof message.rngAfterHex === "string") side.rngAfterHex = message.rngAfterHex;
      side.unavailable = false;
    } else if (message.kind === "eos" || message.kind === "limit") {
      side.termination = {
        reason: message.kind === "eos" ? "eos" : "limit",
        limitCause: message.limitCause === "context" ? "context" : message.kind === "limit" ? "user" : undefined,
        atNodeId: typeof message.nodeId === "string" ? message.nodeId : side.tipId,
      };
      if (typeof message.rngAfterHex === "string") side.rngAfterHex = message.rngAfterHex;
    }
    if (!roundOpen) {
      if (followLive && playback === "playing") k = range().K;
      publish(true);
    }
  }

  function onError(message: Record<string, unknown>): void {
    const code = String(message.code ?? "");
    const text = String(message.message ?? code);
    if (code === "revision-gap" || code === "tip-mismatch" || text.includes("revision gap")) {
      discardRound();
      beginSync();
      return;
    }
    if (text.includes("sensitivity-active")) {
      stepRequest = null;
      confirmedMode = "paused";
      if (playback === "playing") arm();
      publish(false);
      return;
    }
    if (phase === "starting") {
      fieldError = { side: pendingStart[0], message: text };
      error = text;
      if (runId != null && (sides.A || sides.B)) {
        post({ type: "genCancel", runId, requestId: allocRequest() });
      }
      pendingStart.length = 0;
      wipeRun();
      phase = "error";
      playback = "paused";
      clearTimer();
      publish(true);
      return;
    }
    stepRequest = null;
    discardRound();
    error = text;
    playback = "paused";
    followLive = false;
    intention = null;
    clearTimer();
    if (code === "round-failed") {
      const failed = text.includes("side B") ? "B" : "A";
      if (sides[failed]) sides[failed]!.unavailable = true;
    }
    if (!canGenerate()) phase = "finished";
    publish(false);
  }

  function beginSync(): void {
    if (runId == null || phase === "syncing") return;
    phase = "syncing";
    playback = "paused";
    clearTimer();
    stepRequest = null;
    discardRound();
    post({ type: "genSync", runId, requestId: allocRequest() });
    publish(false);
  }

  function currentAddress(): NodeAddress | null {
    for (const name of ["A", "B"] as const) {
      const side = sides[name];
      if (!side || runId == null) continue;
      const position = side.promptLength - 1 + k;
      const node = side.nodes.find((item) => item.position === position);
      if (node) return { runId, side: name, branchId: side.branchId, nodeId: node.nodeId };
    }
    return null;
  }

  function restoreCursor(address: NodeAddress | null): void {
    const { kMin, K } = range();
    if (!address) {
      k = followLive ? K : Math.min(Math.max(k, kMin), K);
      return;
    }
    const side = sides[address.side];
    const node = side?.nodes.find((item) => item.nodeId === address.nodeId);
    if (!side || !node) {
      k = kMin;
      followLive = false;
      playback = "paused";
      error = "adres kursora zniknął";
      return;
    }
    k = node.position - (side.promptLength - 1);
  }

  function wipeRun(): void {
    runId = null;
    revision = 0;
    k = 0;
    followLive = false;
    stepRequest = null;
    pendingStart.length = 0;
    delete sides.A;
    delete sides.B;
    confirmedMode = "idle";
    previewState.A = { status: "empty", requestId: null };
    previewState.B = { status: "empty", requestId: null };
    previewInflight = false;
    previewLatest = null;
    discardRound();
  }

  function beginGenerate(config: TimelineDraft): void {
    const seed = normalizeSeed(config.seedHex);
    if (!seed.ok) return;
    const frozen: TimelineDraft = { ...config, seedHex: seed.hex };
    active = frozen;
    draft = { ...draft, seedHex: seed.hex };
    error = null;
    fieldError = null;
    wipeRun();
    runId = nextRun++;
    phase = "starting";
    playback = "paused";
    confirmedMode = "paused";
    const order = selectedSides(frozen);
    pendingStart.push(...order);
    post({
      type: "genStart",
      runId,
      requestId: allocRequest(),
      side: order[0],
      prompt: order[0] === "A" ? frozen.promptA : frozen.promptB,
      seedHex: frozen.seedHex,
      sampler: samplerOf(frozen),
      expectedTipId: null,
      maxNewTokens: frozen.maxNewTokens,
      orderedRequests: true,
    });
    publish(true);
  }

  function samplerOf(config: TimelineDraft) {
    return {
      temperature: config.temperature,
      topK: config.topK,
      topP: config.topP,
      vocabSize: vocabSize ?? 512,
    };
  }

  function onPreview(message: Record<string, unknown>): void {
    const sideName = message.side as TimelineSide;
    const wanted = previewWanted[sideName];
    if (!wanted || message.requestId !== previewState[sideName].requestId) return;
    if (message.superseded === true) return;
    const address = message.nodeId;
    if (!wanted.address || address !== wanted.address.nodeId || wanted.version !== cursorVersion) {
      previewState[sideName] = { status: "missing", requestId: Number(message.requestId) };
    } else if (message.ok === true) {
      previewState[sideName] = { status: "ready", requestId: Number(message.requestId), capture: message.capture };
    } else {
      previewState[sideName] = { status: "missing", requestId: Number(message.requestId) };
    }
    previewInflight = previewState.A.status === "pending" || previewState.B.status === "pending";
    if (!previewInflight && previewLatest && previewLatest.cursorVersion !== wanted.version) {
      requestPreview(previewLatest);
    }
    publish(false);
  }

  function dispatch(action: TimelineAction): void {
    if (disposed) return;
    if (action.type === "editDraft") {
      draft = { ...draft, ...action.patch };
      publish(false);
      return;
    }
    if (action.type === "setRate") {
      if (!(TIMELINE_RATES as readonly number[]).includes(action.tokensPerSecond)) return;
      rate = action.tokensPerSecond as (typeof TIMELINE_RATES)[number];
      if (playback === "playing") arm();
      publish(false);
      return;
    }
    if (action.type === "generate") {
      const errors = validateDraft(draft, vocabSize);
      if (Object.keys(errors).length > 0) {
        publish(false);
        return;
      }
      if (runId != null && phase !== "idle") {
        const seed = normalizeSeed(draft.seedHex);
        if (!seed.ok) return;
        restarting = false;
        pendingReplace = { ...draft, seedHex: seed.hex };
        phase = "cancelling";
        clearTimer();
        post({ type: "genCancel", runId, requestId: allocRequest() });
        publish(false);
        return;
      }
      beginGenerate(draft);
      return;
    }
    if (action.type === "play") {
      if (playback === "scrubbing") return;
      if (stepRequest != null && playback === "paused") {
        intention = "play";
        publish(false);
        return;
      }
      if (!playable()) return;
      playback = "playing";
      intention = null;
      error = null;
      if (phase === "finished" && k < range().K) phase = "ready";
      publish(false);
      arm();
      return;
    }
    if (action.type === "pause") {
      if (intention === "play") {
        intention = null;
        publish(false);
        return;
      }
      playback = "paused";
      followLive = false;
      intention = stepRequest != null ? "pause" : null;
      clearTimer();
      publish(true);
      return;
    }
    if (action.type === "stop") {
      playback = "paused";
      followLive = false;
      intention = null;
      clearTimer();
      for (const name of ["A", "B"] as const) {
        const side = sides[name];
        if (side && !side.termination) side.stopped = true;
      }
      phase = stepRequest != null ? "stopping" : "stopped";
      if (phase === "stopped") confirmedMode = "paused";
      publish(true);
      return;
    }
    if (action.type === "cancel") {
      intention = null;
      restarting = false;
      pendingReplace = null;
      clearTimer();
      if (runId == null) {
        wipeRun();
        phase = "idle";
        publish(true);
        return;
      }
      phase = "cancelling";
      post({ type: "genCancel", runId, requestId: allocRequest() });
      publish(false);
      return;
    }
    if (action.type === "restart") {
      if (!active) return;
      intention = null;
      clearTimer();
      if (runId == null) {
        beginGenerate(active);
        return;
      }
      restarting = true;
      phase = "cancelling";
      post({ type: "genCancel", runId, requestId: allocRequest() });
      publish(false);
      return;
    }
    if (action.type === "previous" || action.type === "next") {
      const { kMin, K } = range();
      const target = action.type === "previous" ? k - 1 : k + 1;
      if (target < kMin || target > K) return;
      playback = "paused";
      followLive = false;
      clearTimer();
      k = target;
      publish(true);
      return;
    }
    if (action.type === "selectNode") {
      const side = sides[action.address.side];
      const node = side?.nodes.find((item) => item.nodeId === action.address.nodeId);
      if (!side || !node || action.address.runId !== runId) return;
      playback = "paused";
      followLive = false;
      clearTimer();
      k = node.position - (side.promptLength - 1);
      publish(true);
      return;
    }
    if (action.type === "beginScrub") {
      const { kMin, K } = range();
      playback = "scrubbing";
      followLive = false;
      clearTimer();
      scrub = { frozenKMin: kMin, frozenKMax: K };
      publish(true);
      return;
    }
    if (action.type === "updateScrub") {
      if (!scrub) return;
      k = Math.min(scrub.frozenKMax, Math.max(scrub.frozenKMin, Math.round(action.k)));
      publish(true);
      return;
    }
    if (action.type === "endScrub") {
      if (!scrub) return;
      scrub = null;
      playback = "paused";
      followLive = false;
      publish(true);
      return;
    }
    if (action.type === "followLive") {
      const { K } = range();
      if (action.value) {
        followLive = true;
        k = K;
        publish(true);
        return;
      }
      followLive = false;
      playback = "paused";
      clearTimer();
      publish(true);
    }
  }

  function requestPreview(next: TimelineFrame): void {
    previewLatest = next;
    const targets: TimelineSide[] = [];
    for (const name of ["A", "B"] as const) {
      const side = next[name];
      if (side?.address) {
        previewWanted[name] = { version: next.cursorVersion, address: side.address };
        targets.push(name);
      }
    }
    if (targets.length === 0) return;
    if (previewInflight) return;
    previewFlush?.();
    const scrubbing = playback === "scrubbing";
    const delay = scrubbing ? Math.max(0, 33 - (transport.now() - lastPreviewSend)) : 0;
    previewFlush = transport.schedule(() => {
      previewFlush = null;
      if (runId == null || previewInflight) return;
      const latest = previewLatest;
      if (!latest) return;
      previewInflight = true;
      lastPreviewSend = transport.now();
      for (const name of ["A", "B"] as const) {
        const wanted = previewWanted[name];
        const side = latest[name];
        if (!wanted || !side?.address) continue;
        const requestId = allocRequest();
        previewState[name] = { status: "pending", requestId };
        post({
          type: "genSeek",
          runId,
          requestId,
          lastRevision: revision,
          side: name,
          branchId: wanted.address.branchId,
          nodeId: wanted.address.nodeId,
        });
      }
      publish(false);
    }, delay);
  }

  function dispose(): void {
    if (disposed) return;
    disposed = true;
    clearTimer();
    previewFlush?.();
    if (runId != null && phase !== "idle" && phase !== "cancelling") {
      post({ type: "genCancel", runId, requestId: allocRequest() });
    }
    unsubscribeTransport();
    listeners.clear();
    frameListeners.clear();
  }

  return {
    getSnapshot: () => snapshot,
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    dispatch,
    subscribeFrame(listener) {
      frameListeners.add(listener);
      listener(frame);
      return () => frameListeners.delete(listener);
    },
    requestPreview,
    dispose,
  };
}

function sameFrame(a: TimelineFrame, b: TimelineFrame): boolean {
  return a.runId === b.runId && a.cursorVersion === b.cursorVersion && a.k === b.k && sameSlot(a.A, b.A) && sameSlot(a.B, b.B);
}

function sameSlot(a: FrameSide | null, b: FrameSide | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return a.position === b.position && a.status === b.status && a.address?.nodeId === b.address?.nodeId;
}
