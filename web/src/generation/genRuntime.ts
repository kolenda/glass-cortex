import type { GenCapture, GenEngine } from "./engineTypes.ts";
import { endBranch, nodeOnBranch, prefixTokenIds, tip } from "./history.ts";
import type { SamplerConfig, Side, TokenHistory } from "./types.ts";
import type { RngState } from "./rng.ts";
import { rngFromHex } from "./rng.ts";
import { stepSide } from "./step.ts";
import {
  acceptPreview,
  buildBranchSummaries,
  noteRevision,
  requestCacheKey,
  type BranchResyncSummary,
  type GenRunMode,
} from "./protocol.ts";

export type GenDeltaKind = "token" | "eos" | "limit";

export type GenDeltaMessage = {
  type: "genDelta";
  runId: number;
  requestId: number;
  side: Side;
  revision: number;
  kind: GenDeltaKind;
  nodeId?: string;
  tokenId?: number;
  position?: number;
  rngAfterHex?: string;
  separatorTokenId?: number;
  branchId?: string;
  label?: string;
  limitCause?: "user" | "context";
};

export type GenAckMessage = {
  type: "genAck";
  runId: number;
  requestId: number;
  command: string;
  mode: GenRunMode;
  revision: number;
  paused?: boolean;
  branch?: BranchResyncSummary;
  branches?: BranchResyncSummary[];
};

export type GenPreviewMessage = {
  type: "genPreview";
  runId: number;
  requestId: number;
  side: Side;
  branchId: string;
  nodeId: string;
  ok: boolean;
  superseded?: boolean;
  error?: string;
  capture?: GenCapture;
};

export type GenErrorMessage = {
  type: "genError";
  runId: number;
  requestId: number;
  code: string;
  message: string;
  revision?: number;
  revisionGap?: BranchResyncSummary[];
};

export type GenOutMessage = GenDeltaMessage | GenAckMessage | GenPreviewMessage | GenErrorMessage;

export type ExpectedTips = { A?: string; B?: string };

export type GenStartCommand = {
  type: "genStart";
  runId: number;
  requestId: number;
  lastRevision?: number;
  side: Side;
  prompt: string;
  seedHex: string;
  sampler: SamplerConfig;
  expectedTipId: null;
  maxNewTokens?: number;
  orderedRequests?: boolean;
};

export type GenTransportCommand =
  | GenStartCommand
  | {
      type: "genPlay" | "genPause" | "genStep";
      runId: number;
      requestId: number;
      lastRevision?: number;
      expectedTips: ExpectedTips;
    }
  | {
      type: "genSeek";
      runId: number;
      requestId: number;
      lastRevision?: number;
      side: Side;
      branchId: string;
      nodeId: string;
    }
  | { type: "genCancel"; runId: number; requestId: number; lastRevision?: number }
  | { type: "genSync"; runId: number; requestId: number };

export interface GenSideRuntime {
  branchId: string;
  engine: GenEngine;
  rng: RngState;
  sampler: SamplerConfig;
}

export interface GenRuntimeDeps {
  yieldToEventLoop(): Promise<void>;
  isSensitivityActive(): boolean;
  tokenizePrompt(text: string): { ok: true; tokenIds: number[] } | { ok: false; error: string };
  startSide(
    side: Side,
    promptTokenIds: number[],
    seedHex: string,
    sampler: SamplerConfig,
    baseHistory: TokenHistory | null,
  ): { ok: true; runtime: GenSideRuntime; history: TokenHistory } | { ok: false; error: string };
  post(msg: GenOutMessage): void;
  decodeToken?(prev: number, id: number): string;
  identity: TokenHistory["identity"];
  eosTokenId: number;
  maxPositions: number;
}

type PendingSeek = { requestId: number; side: Side; branchId: string; nodeId: string };

interface ActiveRun {
  runId: number;
  mode: GenRunMode;
  history: TokenHistory;
  sides: Partial<Record<Side, GenSideRuntime>>;
  revision: number;
  pauseRequested: boolean;
  pendingPauseRequestId: number | null;
  cancelGeneration: boolean;
  invalidated: boolean;
  pendingSeeks: Partial<Record<Side, PendingSeek>>;
  latestSeekRequestId: Partial<Record<Side, number>>;
  playLoopRunning: boolean;
  maxNewTokens: number | null;
  ordered: boolean;
}

function isSensitivityError(error: string): boolean {
  return error.includes("sensitivity-active");
}

const ORDERED_CACHE_ENTRIES = 128;
const ORDERED_CACHE_BYTES = 2 * 1024 * 1024;

export class GenRuntime {
  private run: ActiveRun | null = null;
  private runEpoch = 0;
  private readonly responses = new Map<string, GenOutMessage[]>();
  private readonly cacheOrder: string[] = [];
  private readonly closedOrdered = new Set<number>();
  private readonly highRequestId = new Map<number, number>();
  private inflightOrdered: { runId: number; requestId: number } | null = null;
  private inflightKey: string | null = null;
  private inflightBatch: GenOutMessage[] | null = null;
  private readonly deps: GenRuntimeDeps;

  constructor(deps: GenRuntimeDeps) {
    this.deps = deps;
  }

  get activeRunId(): number | null {
    return this.run?.runId ?? null;
  }

  get mode(): GenRunMode {
    return this.run?.mode ?? "idle";
  }

  get revision(): number {
    return this.run?.revision ?? 0;
  }

  /** Number of stored command responses. Used by GC.4.1D regression checks. */
  cachedResponseCount(): number {
    return this.responses.size;
  }

  /** Ordered-cache footprint. Previews are not stored. */
  cacheBudget(): { entries: number; bytes: number } {
    return { entries: this.cacheOrder.length, bytes: this.measureCache() };
  }

  private sameLoop(epoch: number, runId: number): boolean {
    return this.runEpoch === epoch && this.run?.runId === runId;
  }

  private dropOtherRuns(keepRunId: number): void {
    for (const key of [...this.responses.keys()]) {
      const sep = key.indexOf(":");
      const runId = Number(key.slice(0, sep));
      if (runId !== keepRunId) this.forgetCached(key);
    }
  }

  private forgetCached(key: string): void {
    this.responses.delete(key);
    const index = this.cacheOrder.indexOf(key);
    if (index >= 0) this.cacheOrder.splice(index, 1);
  }

  private measureBatch(batch: readonly GenOutMessage[]): number {
    let bytes = 0;
    for (const msg of batch) {
      const stored = msg.type === "genPreview" ? { ...msg, capture: undefined } : msg;
      bytes += new TextEncoder().encode(JSON.stringify(stored)).length;
    }
    return bytes;
  }

  private measureCache(): number {
    let bytes = 0;
    for (const key of this.cacheOrder) {
      const batch = this.responses.get(key);
      if (batch) bytes += this.measureBatch(batch);
    }
    return bytes;
  }

  private rememberCache(key: string, batch: GenOutMessage[]): void {
    const index = this.cacheOrder.indexOf(key);
    if (index >= 0) this.cacheOrder.splice(index, 1);
    this.responses.set(key, batch);
    this.cacheOrder.push(key);
    const ordered = this.run?.ordered === true || this.closedOrdered.has(Number(key.slice(0, key.indexOf(":"))));
    if (!ordered) return;
    while (this.cacheOrder.length > ORDERED_CACHE_ENTRIES || this.measureCache() > ORDERED_CACHE_BYTES) {
      const oldest = this.cacheOrder[0];
      if (!oldest || oldest === key) break;
      this.forgetCached(oldest);
    }
  }

  private commandOrdered(cmd: GenTransportCommand): boolean {
    if (cmd.type === "genStart" && cmd.orderedRequests === true) return true;
    return this.run?.ordered === true && this.run.runId === cmd.runId;
  }

  private summaries(branchIds: { A?: string; B?: string }): BranchResyncSummary[] {
    if (!this.run) return [];
    return buildBranchSummaries(this.run.history, branchIds, this.deps.decodeToken);
  }

  private sideCap(side: Side): { limit: number; cause: "user" | "context" } {
    const pack = this.run?.sides[side];
    const branch = pack ? this.run?.history.branches.get(pack.branchId) : undefined;
    const context = Math.min(this.deps.maxPositions, pack && pack.engine.limit > 0 ? pack.engine.limit : this.deps.maxPositions);
    const user = this.run?.maxNewTokens != null && branch ? branch.promptLength + this.run.maxNewTokens : context;
    return { limit: Math.min(context, user), cause: user < context ? "user" : "context" };
  }

  private tokenLabel(history: TokenHistory, nodeId: string, tokenId: number): string {
    const node = history.nodes.get(nodeId);
    const parent = node?.parentId ? history.nodes.get(node.parentId) : undefined;
    const prev = parent?.tokenId ?? 0;
    return this.deps.decodeToken ? this.deps.decodeToken(prev, tokenId) : String(tokenId);
  }

  getHistory(): TokenHistory | null {
    return this.run?.history ?? null;
  }

  /**
   * Resolve a generate inspection address to the live session and prefix.
   * Callers must not pick a generation session by number alone.
   */
  validateInspectionTarget(
    runId: number,
    side: Side,
    branchId: string,
    nodeId: string,
    expectedP?: number,
  ):
    | {
        ok: true;
        position: number;
        tokenIds: number[];
        tipId: string;
        rngAfterHex: string;
        nTokens: number;
      }
    | { ok: false; error: string } {
    if (!this.run || this.run.runId !== runId) {
      return { ok: false, error: "no active generation run for runId" };
    }
    if (this.run.invalidated) return { ok: false, error: "run cancelled" };
    const pack = this.run.sides[side];
    const branch = this.run.history.branches.get(branchId);
    if (!pack || !branch || branch.id !== pack.branchId || branch.side !== side) {
      return { ok: false, error: "branch does not belong to this side" };
    }
    if (!nodeOnBranch(this.run.history, branchId, nodeId)) {
      return { ok: false, error: "node is not on the branch" };
    }
    const node = this.run.history.nodes.get(nodeId);
    if (!node) return { ok: false, error: "unknown node" };
    if (expectedP != null && node.position !== expectedP) {
      return { ok: false, error: `node position ${node.position} != requested p ${expectedP}` };
    }
    const prefix = prefixTokenIds(this.run.history, nodeId);
    if (prefix.length !== node.position + 1) {
      return { ok: false, error: "prefix length does not match node position" };
    }
    const live = pack.engine.tokenIds();
    if (live.length < prefix.length) {
      return { ok: false, error: "session tokens shorter than prefix" };
    }
    for (let i = 0; i < prefix.length; i++) {
      if (live[i] !== prefix[i]) {
        return { ok: false, error: "session tokens do not match history prefix" };
      }
    }
    const tipNode = tip(this.run.history, pack.branchId);
    return {
      ok: true,
      position: node.position,
      tokenIds: prefix,
      tipId: branch.tipId,
      rngAfterHex: tipNode?.rngAfterHex ?? node.rngAfterHex,
      nTokens: pack.engine.nTokens(),
    };
  }

  resolveInspectionTarget(
    runId: number,
    side: Side,
    branchId: string,
    nodeId: string,
    expectedP?: number,
  ):
    | {
        ok: true;
        sessionId: number;
        position: number;
        tokenIds: number[];
        tipId: string;
        rngAfterHex: string;
        nTokens: number;
      }
    | { ok: false; error: string } {
    const validated = this.validateInspectionTarget(runId, side, branchId, nodeId, expectedP);
    if (!validated.ok) return validated;
    const pack = this.run?.sides[side];
    const sessionId = pack?.engine.sessionId?.() ?? null;
    if (sessionId == null) return { ok: false, error: "generation session missing" };
    return { ...validated, sessionId };
  }

  captureInspectionTarget(
    runId: number,
    side: Side,
    branchId: string,
    nodeId: string,
    expectedP?: number,
  ):
    | {
        ok: true;
        sessionId: number;
        position: number;
        tokenIds: number[];
        tipId: string;
        rngAfterHex: string;
        nTokens: number;
        capture: GenCapture;
      }
    | { ok: false; error: string } {
    const resolved = this.resolveInspectionTarget(runId, side, branchId, nodeId, expectedP);
    if (!resolved.ok) return resolved;
    const pack = this.run?.sides[side];
    if (!pack) return { ok: false, error: "side not active" };
    try {
      const capture = pack.engine.capture(resolved.position);
      return { ...resolved, capture };
    } catch (e) {
      return { ok: false, error: e instanceof Error ? e.message : String(e) };
    }
  }

  peekAcceptPreview(runId: number, side: Side, requestId: number) {
    return acceptPreview({
      activeRunId: this.activeRunId,
      runId,
      side,
      requestId,
      latestSeekRequestId: this.run?.latestSeekRequestId ?? {},
    });
  }

  private emit(msg: GenOutMessage): void {
    this.deps.post(msg);
    if (this.inflightBatch) this.inflightBatch.push(msg);
  }

  private beginCommand(runId: number, requestId: number): void {
    this.inflightKey = requestCacheKey(runId, requestId);
    this.inflightBatch = [];
  }

  private endCommand(): void {
    if (this.inflightKey && this.inflightBatch && this.inflightBatch.length > 0) {
      const runId = Number(this.inflightKey.slice(0, this.inflightKey.indexOf(":")));
      const ordered = this.run?.ordered === true || this.closedOrdered.has(runId);
      const stored = ordered ? this.inflightBatch.filter((msg) => msg.type !== "genPreview") : [...this.inflightBatch];
      if (stored.length > 0) this.rememberCache(this.inflightKey, stored);
    }
    this.inflightKey = null;
    this.inflightBatch = null;
  }

  private storeResponse(runId: number, requestId: number, msg: GenOutMessage): void {
    const key = requestCacheKey(runId, requestId);
    const batch = this.responses.get(key) ?? [];
    batch.push(msg);
    this.responses.set(key, batch);
    this.emit(msg);
  }

  private cache(runId: number, requestId: number, msg: GenOutMessage): void {
    this.emit(msg);
    void runId;
    void requestId;
  }

  private replay(runId: number, requestId: number): boolean {
    const hit = this.responses.get(requestCacheKey(runId, requestId));
    if (!hit) return false;
    for (const msg of hit) this.deps.post(msg);
    return true;
  }

  private closeRun(): void {
    if (!this.run) return;
    for (const side of ["A", "B"] as const) {
      this.run.sides[side]?.engine.close();
    }
    this.runEpoch += 1;
    this.run = null;
  }

  private branchIds(): { A?: string; B?: string } {
    return {
      A: this.run?.sides.A?.branchId,
      B: this.run?.sides.B?.branchId,
    };
  }

  private fail(runId: number, requestId: number, code: string, message: string): void {
    this.cache(runId, requestId, { type: "genError", runId, requestId, code, message });
  }

  private checkRevision(runId: number, requestId: number, lastRevision?: number): boolean {
    if (!this.run || this.run.runId !== runId) {
      this.fail(runId, requestId, "stale-run", "no active generation run for runId");
      return false;
    }
    const noted = noteRevision(
      this.run.revision,
      lastRevision,
      this.run.history,
      this.branchIds(),
      this.deps.decodeToken,
    );
    if (!noted.ok) {
      this.cache(runId, requestId, {
        type: "genError",
        runId,
        requestId,
        code: noted.gap.code,
        message: "revision gap — resync from branch tokenIds",
        revision: this.run.revision,
        revisionGap: noted.gap.branches,
      });
      return false;
    }
    return true;
  }

  private sideActive(side: Side): boolean {
    if (!this.run) return false;
    const pack = this.run.sides[side];
    if (!pack) return false;
    const branch = this.run.history.branches.get(pack.branchId);
    if (!branch || branch.termination) return false;
    if (this.run.cancelGeneration) return false;
    return true;
  }

  private validateTips(expectedTips: ExpectedTips): string | null {
    if (!this.run) return "no run";
    for (const side of ["A", "B"] as const) {
      const expected = expectedTips[side];
      if (expected === undefined) continue;
      const pack = this.run.sides[side];
      if (!pack) return `side ${side} not started`;
      const branch = this.run.history.branches.get(pack.branchId);
      if (!branch || branch.tipId !== expected) return `expectedTipId mismatch for ${side}`;
    }
    return null;
  }

  private bumpRevision(): number {
    if (!this.run) return 0;
    this.run.revision += 1;
    return this.run.revision;
  }

  private postDelta(
    requestId: number,
    side: Side,
    kind: GenDeltaKind,
    payload: Partial<GenDeltaMessage>,
  ): void {
    if (!this.run) return;
    const revision = this.bumpRevision();
    this.emit({
      type: "genDelta",
      runId: this.run.runId,
      requestId,
      side,
      revision,
      kind,
      ...payload,
    });
  }

  private applyStepResult(
    requestId: number,
    side: Side,
    pack: GenSideRuntime,
    result: Awaited<ReturnType<typeof stepSide>>,
  ): { ok: true } | { ok: false; error: string } {
    if (!this.run) return { ok: false, error: "no run" };
    if (!result.ok) return { ok: false, error: result.error };
    this.run.history = result.history;
    pack.rng = result.rng;
    if (result.kind === "token") {
      const node = tip(result.history, pack.branchId);
      if (!node) return { ok: false, error: "missing tip after token" };
      this.postDelta(requestId, side, "token", {
        branchId: pack.branchId,
        nodeId: node.id,
        tokenId: result.tokenId,
        position: node.position,
        rngAfterHex: node.rngAfterHex,
        label: this.tokenLabel(result.history, node.id, result.tokenId),
      });
      return { ok: true };
    }
    if (result.kind === "eos") {
      const branch = result.history.branches.get(pack.branchId);
      const term = branch?.termination;
      const at = term ? result.history.nodes.get(term.atNodeId) : undefined;
      this.postDelta(requestId, side, "eos", {
        branchId: pack.branchId,
        nodeId: term?.atNodeId,
        position: at?.position,
        separatorTokenId: term?.separatorTokenId ?? result.tokenId,
        rngAfterHex: term?.rngAfterHex,
      });
      return { ok: true };
    }
    if (result.kind === "limit") {
      const node = tip(this.run.history, pack.branchId);
      if (!node) return { ok: false, error: "missing tip at limit" };
      const ended = endBranch(this.run.history, pack.branchId, {
        reason: "limit",
        separatorTokenId: -1,
        rngAfterHex: node.rngAfterHex,
        atNodeId: node.id,
      });
      if (!ended.ok) return { ok: false, error: ended.error };
      this.run.history = ended.history;
      this.postDelta(requestId, side, "limit", {
        branchId: pack.branchId,
        nodeId: node.id,
        position: node.position,
        rngAfterHex: node.rngAfterHex,
        limitCause: this.sideCap(side).cause,
      });
      return { ok: true };
    }
    return { ok: true };
  }

  executeRound(
    requestId: number,
    expectedTips: ExpectedTips,
    opts?: { skipTipCheck?: boolean },
  ): { ok: true } | { ok: false; error: string } {
    if (!this.run) return { ok: false, error: "no run" };
    if (this.run.invalidated) return { ok: false, error: "run cancelled" };
    if (!opts?.skipTipCheck) {
      const tipErr = this.validateTips(expectedTips);
      if (tipErr) return { ok: false, error: tipErr };
    }
    if (this.deps.isSensitivityActive()) {
      return { ok: false, error: "sensitivity-active" };
    }

    const cancelProbe = () => this.run?.cancelGeneration ?? false;

    for (const side of ["A", "B"] as const) {
      if (!this.sideActive(side)) continue;
      const pack = this.run.sides[side]!;
      const branch = this.run.history.branches.get(pack.branchId)!;
      const result = stepSide({
        engine: pack.engine,
        history: this.run.history,
        branchId: pack.branchId,
        rng: pack.rng,
        sampler: pack.sampler,
        expectedTipId: branch.tipId,
        eosTokenId: this.deps.eosTokenId,
        maxPositions: this.sideCap(side).limit,
        aborted: cancelProbe,
      });
      if (!result.ok) return { ok: false, error: result.error };
      if (result.kind === "aborted") {
        return { ok: false, error: "cancelled mid-step" };
      }
      const applied = this.applyStepResult(requestId, side, pack, result);
      if (!applied.ok) return applied;
    }
    return { ok: true };
  }

  private flushSeeks(): void {
    if (!this.run) return;
    if (this.deps.isSensitivityActive()) return;
    for (const side of ["A", "B"] as const) {
      const seek = this.run.pendingSeeks[side];
      if (!seek) continue;
      this.run.pendingSeeks[side] = undefined;
      this.run.latestSeekRequestId[side] = seek.requestId;
      const resolved = this.validateInspectionTarget(this.run.runId, side, seek.branchId, seek.nodeId);
      if (!resolved.ok) {
        this.emit({
          type: "genPreview",
          runId: this.run.runId,
          requestId: seek.requestId,
          side,
          branchId: seek.branchId,
          nodeId: seek.nodeId,
          ok: false,
          error: resolved.error,
        });
        continue;
      }
      const pack = this.run.sides[side];
      if (!pack) {
        this.emit({
          type: "genPreview",
          runId: this.run.runId,
          requestId: seek.requestId,
          side,
          branchId: seek.branchId,
          nodeId: seek.nodeId,
          ok: false,
          error: "side not active",
        });
        continue;
      }
      let captured: GenCapture;
      try {
        captured = pack.engine.capture(resolved.position);
      } catch (e) {
        const message = e instanceof Error ? e.message : String(e);
        this.emit({
          type: "genPreview",
          runId: this.run.runId,
          requestId: seek.requestId,
          side,
          branchId: seek.branchId,
          nodeId: seek.nodeId,
          ok: false,
          error: message,
        });
        continue;
      }
      this.emit({
        type: "genPreview",
        runId: this.run.runId,
        requestId: seek.requestId,
        side,
        branchId: seek.branchId,
        nodeId: seek.nodeId,
        ok: true,
        capture: captured,
      });
    }
  }

  private supersedeStaleSeeks(side: Side, keepRequestId: number): void {
    if (!this.run) return;
    const pending = this.run.pendingSeeks[side];
    if (pending && pending.requestId !== keepRequestId) {
      this.emit({
        type: "genPreview",
        runId: this.run.runId,
        requestId: pending.requestId,
        side,
        branchId: pending.branchId,
        nodeId: pending.nodeId,
        ok: false,
        superseded: true,
        error: "superseded by newer seek",
      });
    }
  }

  private confirmPause(): void {
    if (!this.run) return;
    const pauseId = this.run.pendingPauseRequestId;
    this.run.mode = "paused";
    this.run.pauseRequested = false;
    this.run.pendingPauseRequestId = null;
    this.flushSeeks();
    if (pauseId !== null) {
      this.storeResponse(this.run.runId, pauseId, {
        type: "genAck",
        runId: this.run.runId,
        requestId: pauseId,
        command: "genPause",
        mode: "paused",
        revision: this.run.revision,
        paused: true,
      });
    }
  }

  private anySideActive(): boolean {
    return (["A", "B"] as const).some((side) => this.sideActive(side));
  }

  async runPlayLoop(playRequestId: number): Promise<void> {
    if (!this.run || this.run.playLoopRunning) return;
    const epoch = this.runEpoch;
    const runId = this.run.runId;
    this.run.playLoopRunning = true;
    try {
      while (
        this.sameLoop(epoch, runId) &&
        this.run!.mode === "playing" &&
        !this.run!.cancelGeneration &&
        !this.run!.invalidated
      ) {
        await this.deps.yieldToEventLoop();
        if (!this.sameLoop(epoch, runId) || this.run!.mode !== "playing") break;
        if (this.run!.pauseRequested) {
          if (this.deps.isSensitivityActive()) continue;
          this.confirmPause();
          break;
        }
        if (this.deps.isSensitivityActive()) continue;
        const revisionBefore = this.run!.revision;
        const round = this.executeRound(playRequestId, {}, { skipTipCheck: true });
        if (!this.sameLoop(epoch, runId)) break;
        if (!round.ok && isSensitivityError(round.error)) continue;
        this.flushSeeks();
        if (!this.sameLoop(epoch, runId)) break;
        if (!round.ok) {
          if (round.error !== "cancelled mid-step") {
            this.fail(runId, playRequestId, "round-failed", round.error);
          }
          this.run!.mode = "paused";
          break;
        }
        if (this.run!.pauseRequested) {
          this.confirmPause();
          break;
        }
        if (this.run!.revision === revisionBefore && !this.anySideActive()) {
          this.run!.mode = "paused";
          this.flushSeeks();
          break;
        }
      }
    } finally {
      if (this.sameLoop(epoch, runId)) this.run!.playLoopRunning = false;
    }
  }

  async handle(cmd: GenTransportCommand): Promise<void> {
    if (cmd.type === "genStart" && this.closedOrdered.has(cmd.runId)) {
      this.deps.post({
        type: "genError",
        runId: cmd.runId,
        requestId: cmd.requestId,
        code: "expired",
        message: "closed run does not accept start",
      });
      return;
    }
    const ordered = this.commandOrdered(cmd);
    if (ordered && this.inflightOrdered?.runId === cmd.runId && this.inflightOrdered.requestId === cmd.requestId) {
      return;
    }
    if (this.replay(cmd.runId, cmd.requestId)) return;
    if (ordered) {
      const high = this.highRequestId.get(cmd.runId) ?? 0;
      if (cmd.requestId <= high) {
        this.deps.post({
          type: "genError",
          runId: cmd.runId,
          requestId: cmd.requestId,
          code: "expired",
          message: "request id was evicted",
        });
        return;
      }
      this.highRequestId.set(cmd.runId, cmd.requestId);
      this.inflightOrdered = { runId: cmd.runId, requestId: cmd.requestId };
    }
    this.beginCommand(cmd.runId, cmd.requestId);
    try {
      await this.handleCommand(cmd);
    } finally {
      this.endCommand();
      if (this.inflightOrdered?.runId === cmd.runId && this.inflightOrdered.requestId === cmd.requestId) {
        this.inflightOrdered = null;
      }
    }
  }

  private async handleCommand(cmd: GenTransportCommand): Promise<void> {
    if (cmd.type === "genCancel") {
      if (!this.run || this.run.runId !== cmd.runId) {
        this.cache(cmd.runId, cmd.requestId, {
          type: "genAck",
          runId: cmd.runId,
          requestId: cmd.requestId,
          command: "genCancel",
          mode: "idle",
          revision: 0,
        });
        return;
      }
      this.run.cancelGeneration = true;
      this.run.invalidated = true;
      this.run.mode = "idle";
      this.run.pauseRequested = false;
      for (const side of ["A", "B"] as const) {
        const pending = this.run.pendingSeeks[side];
        if (pending) {
          this.emit({
            type: "genPreview",
            runId: cmd.runId,
            requestId: pending.requestId,
            side,
            branchId: pending.branchId,
            nodeId: pending.nodeId,
            ok: false,
            error: "cancelled",
          });
        }
      }
      if (this.run.ordered) {
        this.closedOrdered.add(this.run.runId);
        for (const key of [...this.responses.keys()]) {
          if (key.startsWith(`${this.run.runId}:`)) this.forgetCached(key);
        }
      }
      const revision = this.run.revision;
      const ack: GenAckMessage = {
        type: "genAck",
        runId: cmd.runId,
        requestId: cmd.requestId,
        command: "genCancel",
        mode: "idle",
        revision,
      };
      this.cache(cmd.runId, cmd.requestId, ack);
      this.closeRun();
      return;
    }

    if (this.run && cmd.runId !== this.run.runId) {
      if (cmd.type !== "genStart") {
        this.fail(cmd.runId, cmd.requestId, "stale-run", "runId does not match active generation");
        return;
      }
      this.closeRun();
    }

    if (cmd.type === "genStart") {
      if (this.run && this.run.runId !== cmd.runId) {
        this.closeRun();
      }
      if (this.run?.sides[cmd.side]) {
        this.fail(cmd.runId, cmd.requestId, "side-exists", `side ${cmd.side} already started in this run`);
        return;
      }
      const active = this.run;
      const noted = active
        ? noteRevision(active.revision, cmd.lastRevision, active.history, this.branchIds(), this.deps.decodeToken)
        : { ok: true as const };
      if (!noted.ok) {
        if (!active) return;
        this.cache(cmd.runId, cmd.requestId, {
          type: "genError",
          runId: cmd.runId,
          requestId: cmd.requestId,
          code: noted.gap.code,
          message: "revision gap",
          revision: active.revision,
          revisionGap: noted.gap.branches,
        });
        return;
      }
      if (cmd.maxNewTokens !== undefined) {
        const cap = cmd.maxNewTokens;
        if (!Number.isInteger(cap) || cap < 1 || cap > 511) {
          this.fail(cmd.runId, cmd.requestId, "invalid-max-new-tokens", "maxNewTokens must be an integer from 1 to 511");
          return;
        }
      }
      const tok = this.deps.tokenizePrompt(cmd.prompt);
      if (!tok.ok) {
        this.fail(cmd.runId, cmd.requestId, "prompt-rejected", tok.error);
        return;
      }
      const baseHistory = this.run && this.run.runId === cmd.runId ? this.run.history : null;
      const started = this.deps.startSide(cmd.side, tok.tokenIds, cmd.seedHex, cmd.sampler, baseHistory);
      if (!started.ok) {
        this.fail(cmd.runId, cmd.requestId, "start-failed", started.error);
        return;
      }
      if (!this.run || this.run.runId !== cmd.runId) {
        this.dropOtherRuns(cmd.runId);
        this.run = {
          runId: cmd.runId,
          mode: "paused",
          history: started.history,
          sides: {},
          revision: 0,
          pauseRequested: false,
          pendingPauseRequestId: null,
          cancelGeneration: false,
          invalidated: false,
          pendingSeeks: {},
          latestSeekRequestId: {},
          playLoopRunning: false,
          maxNewTokens: cmd.maxNewTokens ?? null,
          ordered: cmd.orderedRequests === true,
        };
      }
      this.run.history = started.history;
      this.run.sides[cmd.side] = started.runtime;
      const branch = this.summaries({ [cmd.side]: started.runtime.branchId })[0];
      this.cache(cmd.runId, cmd.requestId, {
        type: "genAck",
        runId: cmd.runId,
        requestId: cmd.requestId,
        command: "genStart",
        mode: this.run.mode,
        revision: this.run.revision,
        branch,
      });
      return;
    }

    if (!this.run || this.run.runId !== cmd.runId) {
      this.fail(cmd.runId, cmd.requestId, "stale-run", "generation not started");
      return;
    }
    if (this.run.invalidated) {
      this.fail(cmd.runId, cmd.requestId, "run-cancelled", "run cancelled");
      return;
    }

    if (cmd.type === "genPause") {
      if (this.run.pauseRequested && this.run.pendingPauseRequestId === cmd.requestId) {
        return;
      }
      this.run.pauseRequested = true;
      this.run.pendingPauseRequestId = cmd.requestId;
      if (this.run.mode !== "playing" && !this.run.playLoopRunning) {
        this.confirmPause();
      }
      return;
    }

    if (cmd.type === "genSeek") {
      this.supersedeStaleSeeks(cmd.side, cmd.requestId);
      this.run.pendingSeeks[cmd.side] = {
        requestId: cmd.requestId,
        side: cmd.side,
        branchId: cmd.branchId,
        nodeId: cmd.nodeId,
      };
      if (this.run.mode !== "playing") {
        this.flushSeeks();
      }
      this.cache(cmd.runId, cmd.requestId, {
        type: "genAck",
        runId: cmd.runId,
        requestId: cmd.requestId,
        command: "genSeek",
        mode: this.run.mode,
        revision: this.run.revision,
      });
      return;
    }

    if (cmd.type === "genSync") {
      this.cache(cmd.runId, cmd.requestId, {
        type: "genAck",
        runId: cmd.runId,
        requestId: cmd.requestId,
        command: "genSync",
        mode: this.run.mode,
        revision: this.run.revision,
        branches: this.summaries(this.branchIds()),
      });
      return;
    }

    if (!this.checkRevision(cmd.runId, cmd.requestId, cmd.lastRevision)) return;

    if (cmd.type === "genStep") {
      if (this.run.mode === "playing") {
        this.fail(cmd.runId, cmd.requestId, "busy", "cannot step while playing");
        return;
      }
      this.run.mode = "paused";
      const round = this.executeRound(cmd.requestId, cmd.expectedTips);
      this.flushSeeks();
      if (!round.ok) {
        this.fail(cmd.runId, cmd.requestId, "round-failed", round.error);
        return;
      }
      this.cache(cmd.runId, cmd.requestId, {
        type: "genAck",
        runId: cmd.runId,
        requestId: cmd.requestId,
        command: "genStep",
        mode: "paused",
        revision: this.run.revision,
      });
      return;
    }

    if (cmd.type === "genPlay") {
      if (this.run.pauseRequested) {
        this.fail(cmd.runId, cmd.requestId, "pause-pending", "pause is confirming; play was not started");
        return;
      }
      const tipErr = this.validateTips(cmd.expectedTips);
      if (tipErr) {
        this.fail(cmd.runId, cmd.requestId, "tip-mismatch", tipErr);
        return;
      }
      this.run.mode = "playing";
      this.run.pauseRequested = false;
      this.cache(cmd.runId, cmd.requestId, {
        type: "genAck",
        runId: cmd.runId,
        requestId: cmd.requestId,
        command: "genPlay",
        mode: "playing",
        revision: this.run.revision,
      });
      void this.runPlayLoop(cmd.requestId);
      return;
    }
  }
}

export { buildBranchSummaries, noteRevision, acceptPreview, rngFromHex };