import { assetUrl } from "../assetUrl.ts";
/**
 * GC.4.1D — live worker audit. Runs in the browser harness.
 * Commands go through `new Worker` + postMessage. Oracle captures use a second WASM instance.
 */
import { createWasmGenEngine } from "./engine.ts";
import { GC41B_FIXTURE } from "./fixture.ts";
import { addPromptBranch, createHistory, tip } from "./history.ts";
import { rngFromHex, rngStep, rngToHex } from "./rng.ts";
import { stepSide } from "./step.ts";
import type { SamplerConfig, TokenHistory } from "./types.ts";

type SideName = "A" | "B";

type Msg = {
  type: string;
  runId?: number;
  requestId?: number;
  side?: SideName;
  branchId?: string;
  revision?: number;
  kind?: string;
  nodeId?: string;
  tokenId?: number;
  position?: number;
  rngAfterHex?: string;
  separatorTokenId?: number;
  command?: string;
  mode?: string;
  paused?: boolean;
  ok?: boolean;
  superseded?: boolean;
  error?: string;
  code?: string;
  message?: string;
  branch?: BranchSnap;
  revisionGap?: BranchSnap[];
  capture?: { position: number; schemaVersion: number; values: Float32Array };
  sessionIdA?: number;
  sessionIdB?: number;
  positionA?: number;
  positionB?: number;
};

type BranchSnap = {
  side: SideName;
  branchId: string;
  tipId: string;
  rngAfterHex: string;
  tokenCount: number;
  tokenIds: number[];
  nodeIds: string[];
  termination: { reason: string; separatorTokenId: number; rngAfterHex: string; atNodeId: string } | null;
};

type Check = { id: string; name: string; pass: boolean; detail: string };

type SideState = {
  branchId: string;
  tipId: string;
  rngAfterHex: string;
  tokenIds: number[];
  nodeIds: string[];
  termination: BranchSnap["termination"];
};

const PROMPT_B = "Once upon a time there was a little cat.";
const identity: TokenHistory["identity"] = {
  modelDigest: "stories260K",
  tokenizerDigest: "tok512",
  engineVersion: "gc4.1",
  numericMode: "fp32-wasm",
  eosTokenId: 1,
  maxPositions: 512,
};

function assert(cond: unknown, message: string): asserts cond {
  if (!cond) throw new Error(message);
}

function sameNumbers(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function rngAfterDraws(seedHex: string, draws: number): string {
  let state = rngFromHex(seedHex);
  for (let i = 0; i < draws; i++) state = rngStep(state).state;
  return rngToHex(state);
}

class GenClient {
  readonly worker: Worker;
  readonly log: Msg[] = [];
  private readonly inbox: Msg[] = [];
  private readonly waiters: ((msg: Msg | null) => void)[] = [];
  private readonly seen = new Set<string>();
  private req = 1;
  sides: Partial<Record<SideName, SideState>> = {};
  lastRevision = 0;
  activeRun = 0;
  expectedRun = 0;
  holdDeltas = false;
  readonly held: Msg[] = [];
  failed = "";

  constructor() {
    this.worker = new Worker(new URL("../worker/inference.worker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (ev: MessageEvent<Msg>) => {
      const msg = ev.data;
      const waiter = this.waiters.shift();
      if (waiter) waiter(msg);
      else this.inbox.push(msg);
    };
    this.worker.onerror = (ev) => {
      this.failed = ev.message || "worker error";
    };
  }

  post(msg: unknown): void {
    this.worker.postMessage(msg);
  }

  read(timeoutMs: number): Promise<Msg | null> {
    const queued = this.inbox.shift();
    if (queued) return Promise.resolve(queued);
    return new Promise((resolve) => {
      let settled = false;
      const waiter = (msg: Msg | null) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolve(msg);
      };
      const timer = setTimeout(() => {
        const idx = this.waiters.indexOf(waiter);
        if (idx >= 0) this.waiters.splice(idx, 1);
        waiter(null);
      }, timeoutMs);
      this.waiters.push(waiter);
    });
  }

  ingest(msg: Msg): void {
    this.log.push(msg);
    if (msg.type === "genAck" && msg.command === "genStart" && msg.runId !== undefined) {
      if (this.expectedRun !== 0 && msg.runId !== this.expectedRun) return;
      if (msg.runId !== this.activeRun) {
        this.activeRun = msg.runId;
        this.sides = {};
        this.lastRevision = 0;
      }
      if (msg.branch) this.applyBranch(msg.branch);
      return;
    }
    if (msg.type === "genAck" && msg.command === "genCancel") {
      if (msg.runId === this.activeRun) {
        this.sides = {};
        this.lastRevision = 0;
        this.activeRun = 0;
      }
      return;
    }
    if (msg.runId !== undefined && this.activeRun !== 0 && msg.runId !== this.activeRun) return;
    if (msg.type === "genError" && msg.code === "revision-gap") {
      if (typeof msg.revision === "number") this.lastRevision = msg.revision;
      for (const branch of msg.revisionGap ?? []) this.applyBranch(branch);
      return;
    }
    if (msg.type === "genDelta") {
      if (this.holdDeltas) {
        this.held.push(msg);
        return;
      }
      this.applyDelta(msg);
    }
  }

  private applyBranch(branch: BranchSnap): void {
    this.sides[branch.side] = {
      branchId: branch.branchId,
      tipId: branch.tipId,
      rngAfterHex: branch.rngAfterHex,
      tokenIds: branch.tokenIds.slice(),
      nodeIds: branch.nodeIds.slice(),
      termination: branch.termination,
    };
  }

  applyDelta(msg: Msg): boolean {
    if (msg.runId === undefined || msg.side === undefined || msg.revision === undefined) return false;
    const key = `${msg.runId}:${msg.side}:${msg.revision}`;
    if (this.seen.has(key)) return false;
    this.seen.add(key);
    this.lastRevision = Math.max(this.lastRevision, msg.revision);
    const side = this.sides[msg.side];
    if (!side) return true;
    if (msg.kind === "token" && msg.tokenId !== undefined && msg.nodeId) {
      side.tokenIds.push(msg.tokenId);
      side.nodeIds.push(msg.nodeId);
      side.tipId = msg.nodeId;
      if (msg.rngAfterHex) side.rngAfterHex = msg.rngAfterHex;
    } else if (msg.kind === "eos") {
      side.termination = {
        reason: "eos",
        separatorTokenId: msg.separatorTokenId ?? 1,
        rngAfterHex: msg.rngAfterHex ?? side.rngAfterHex,
        atNodeId: msg.nodeId ?? side.tipId,
      };
      if (msg.rngAfterHex) side.rngAfterHex = msg.rngAfterHex;
    } else if (msg.kind === "limit") {
      side.termination = {
        reason: "limit",
        separatorTokenId: -1,
        rngAfterHex: msg.rngAfterHex ?? side.rngAfterHex,
        atNodeId: msg.nodeId ?? side.tipId,
      };
    }
    return true;
  }

  tips(): { A?: string; B?: string } {
    return {
      A: this.sides.A?.tipId,
      B: this.sides.B?.tipId,
    };
  }

  generated(side: SideName, promptLength: number): number[] {
    return (this.sides[side]?.tokenIds ?? []).slice(promptLength);
  }

  async request(cmd: Record<string, unknown>, timeoutMs = 30000): Promise<Msg[]> {
    if (this.failed) throw new Error(this.failed);
    this.post(cmd);
    const batch: Msg[] = [];
    const requestId = cmd.requestId as number;
    const runId = cmd.runId as number;
    const start = performance.now();
    while (performance.now() - start < timeoutMs) {
      const msg = await this.read(Math.min(2000, timeoutMs));
      if (!msg) continue;
      batch.push(msg);
      this.ingest(msg);
      if (
        (msg.type === "genAck" || msg.type === "genError") &&
        msg.requestId === requestId &&
        msg.runId === runId
      ) {
        return batch;
      }
    }
    throw new Error(`timeout ${String(cmd.type)} run ${runId} req ${requestId}`);
  }

  allocRequest(): number {
    return this.req++;
  }

  async start(runId: number, side: SideName, prompt: string, sampler: SamplerConfig, seedHex = GC41B_FIXTURE.seedHex): Promise<void> {
    this.expectedRun = runId;
    const batch = await this.request({
      type: "genStart",
      runId,
      requestId: this.allocRequest(),
      side,
      prompt,
      seedHex,
      sampler,
      expectedTipId: null,
      lastRevision: this.activeRun === runId ? this.lastRevision : undefined,
    });
    const err = batch.find((m) => m.type === "genError");
    if (err) throw new Error(err.message || err.code || "genStart failed");
    const ack = batch.find((m) => m.type === "genAck" && m.command === "genStart");
    assert(ack?.branch?.branchId, "genStart ack is missing branchId");
    assert(ack.branch.nodeIds.length === ack.branch.tokenIds.length, "genStart nodeIds");
    assert(ack.branch.tipId === ack.branch.nodeIds.at(-1), "genStart tip");
  }

  async step(runId: number, lastRevision = this.lastRevision): Promise<Msg[]> {
    return this.request({
      type: "genStep",
      runId,
      requestId: this.allocRequest(),
      lastRevision,
      expectedTips: this.tips(),
    });
  }

  async cancel(runId: number): Promise<void> {
    const batch = await this.request({
      type: "genCancel",
      runId,
      requestId: this.allocRequest(),
    });
    assert(batch.some((m) => m.type === "genAck" && m.command === "genCancel"), "missing cancel ack");
  }

  async seek(runId: number, side: SideName, branchId: string, nodeId: string, lastRevision?: number): Promise<Msg | undefined> {
    const requestId = this.allocRequest();
    await this.request({
      type: "genSeek",
      runId,
      requestId,
      lastRevision,
      side,
      branchId,
      nodeId,
    });
    const found = () => [...this.log].reverse().find((m) => m.type === "genPreview" && m.requestId === requestId);
    let preview = found();
    const start = performance.now();
    while (!preview && performance.now() - start < 20000) {
      const msg = await this.read(500);
      if (!msg) continue;
      this.ingest(msg);
      preview = found();
    }
    return preview;
  }

  appliedCount(): number {
    return this.seen.size;
  }

  close(): void {
    this.worker.terminate();
  }
}

type WasmMod = Parameters<typeof createWasmGenEngine>[0] & {
  openSession: (text: string) => { sessionId: number; ids: unknown; error: string };
  closeSession: (sessionId: number) => void;
  initEngine: (modelPtr: number, modelLen: number, tokPtr: number, tokLen: number) => string;
  _malloc: (n: number) => number;
  _free: (ptr: number) => void;
  HEAPU8: Uint8Array;
  liveSessionCount?: () => number;
  shutdownEngine?: () => void;
};

async function loadPageWasm(): Promise<WasmMod> {
  const scriptUrl = assetUrl("wasm/glass-cortex.js?v=gc4.1-gen-v1");
  const imported = await import(/* @vite-ignore */ scriptUrl);
  const create = (imported.default ?? imported.createGlassCortexModule) as (opts?: {
    locateFile?: (p: string) => string;
  }) => Promise<WasmMod>;
  const mod = await create({
    locateFile: (p) => (p.endsWith(".wasm") ? assetUrl("wasm/glass-cortex.wasm?v=gc4.1-gen-v1") : p),
  });
  const [modelBuf, tokBuf] = await Promise.all([
    fetch(assetUrl("models/stories260K/stories260K.bin")).then((r) => r.arrayBuffer()),
    fetch(assetUrl("models/stories260K/tok512.bin")).then((r) => r.arrayBuffer()),
  ]);
  const modelPtr = mod._malloc(modelBuf.byteLength);
  const tokPtr = mod._malloc(tokBuf.byteLength);
  mod.HEAPU8.set(new Uint8Array(modelBuf), modelPtr);
  mod.HEAPU8.set(new Uint8Array(tokBuf), tokPtr);
  const err = mod.initEngine(modelPtr, modelBuf.byteLength, tokPtr, tokBuf.byteLength);
  mod._free(modelPtr);
  mod._free(tokPtr);
  if (err) throw new Error(err);
  return mod;
}

function oracle(mod: WasmMod, tokenIds: number[], seedHex: string, sampler: SamplerConfig, steps: number) {
  const engine = createWasmGenEngine(mod);
  const primed = engine.prime(tokenIds);
  if (!primed.ok) {
    engine.close();
    throw new Error(primed.error);
  }
  let history = createHistory(identity);
  const added = addPromptBranch(history, "A", "b", tokenIds, seedHex);
  if (!added.ok) {
    engine.close();
    throw new Error(added.error);
  }
  history = added.history;
  let rng = rngFromHex(seedHex);
  const ids: number[] = [];
  let stopped: string | null = null;
  for (let i = 0; i < steps; i++) {
    const node = tip(history, "b");
    if (!node) throw new Error("oracle tip missing");
    const result = stepSide({
      engine,
      history,
      branchId: "b",
      rng,
      sampler,
      expectedTipId: node.id,
      eosTokenId: 1,
      maxPositions: 512,
      aborted: () => false,
    });
    if (!result.ok) {
      stopped = result.error;
      break;
    }
    if (result.kind !== "token") {
      stopped = result.kind;
      history = result.history;
      rng = result.rng;
      break;
    }
    ids.push(result.tokenId);
    history = result.history;
    rng = result.rng;
  }
  const hex = rngToHex(rng);
  return { engine, ids, hex, history, stopped };
}

function capturePrefix(mod: WasmMod, tokenIds: number[], position: number) {
  const engine = createWasmGenEngine(mod);
  const primed = engine.prime(tokenIds);
  if (!primed.ok) {
    engine.close();
    throw new Error(primed.error);
  }
  const cap = engine.capture(position);
  engine.close();
  return cap;
}

async function runChecked(list: Check[], id: string, name: string, fn: () => Promise<string>): Promise<void> {
  try {
    const detail = await fn();
    list.push({ id, name, pass: true, detail });
  } catch (err) {
    const stack = err instanceof Error ? err.stack?.split("\n").slice(0, 3).join(" | ") : "";
    list.push({ id, name, pass: false, detail: err instanceof Error ? `${err.message} | ${stack}` : String(err) });
  }
}

async function runAudit(): Promise<{ scenarios: Check[]; checks: Check[] }> {
  const scenarios: Check[] = [];
  const checks: Check[] = [];
  const mod = await loadPageWasm();
  const client = new GenClient();
  const sampler = GC41B_FIXTURE.sampler;
  const seedHex = GC41B_FIXTURE.seedHex;
  let runSeq = 40;

  const quietTokens = async (ms: number) => {
    const start = performance.now();
    let extra = 0;
    while (performance.now() - start < ms) {
      const msg = await client.read(Math.max(20, ms - (performance.now() - start)));
      if (!msg) break;
      const before = client.appliedCount();
      client.ingest(msg);
      if (msg.type === "genDelta" && msg.kind === "token" && client.appliedCount() > before) extra += 1;
    }
    return extra;
  };

  try {
    await runChecked(checks, "10", "Start/Cancel releases the run", async () => {
      for (let i = 0; i < 8; i++) {
        const runId = ++runSeq;
        await client.start(runId, "A", GC41B_FIXTURE.prompt, sampler);
        const before = client.log.length;
        await client.cancel(runId);
        const leaked = client.log.slice(before).some((m) => m.type === "genDelta");
        assert(!leaked, "cancel published a delta");
      }
      return "8× Start/Cancel, brak delt po Cancel";
    });

    let promptIds: number[] = [];
    let control: number[] = [];
    let run1 = 0;

    await runChecked(scenarios, "1", "32 tokens and RNG", async () => {
      run1 = ++runSeq;
      await client.start(run1, "A", GC41B_FIXTURE.prompt, sampler);
      promptIds = client.sides.A!.tokenIds.slice();
      for (let i = 0; i < 32; i++) {
        const batch = await client.step(run1);
        const err = batch.find((m) => m.type === "genError");
        if (err) throw new Error(err.message || err.code);
      }
      control = client.generated("A", promptIds.length);
      assert(control.length === 32, `generated ${control.length}`);
      assert(sameNumbers(control, GC41B_FIXTURE.generatedTokenIds), `ids ${control.join(",")}`);
      assert(promptIds.length + control.length === promptIds.length + 32, "P+32");
      const hex = client.sides.A!.rngAfterHex;
      assert(hex === rngAfterDraws(seedHex, 32), `rng ${hex}`);
      const reproduced = oracle(mod, promptIds, seedHex, sampler, 32);
      reproduced.engine.close();
      assert(sameNumbers(control, reproduced.ids), "oracle ids");
      return `P=${promptIds.length} ids=32 rng=${hex}`;
    });

    await runChecked(scenarios, "2", "Seek step 12 returns that capture", async () => {
      const nodeId = client.sides.A!.nodeIds[promptIds.length + 11];
      const position = promptIds.length - 1 + 12;
      const tipBefore = client.sides.A!.tipId;
      const rngBefore = client.sides.A!.rngAfterHex;
      const preview = await client.seek(run1, "A", client.sides.A!.branchId, nodeId, client.lastRevision);
      assert(preview?.ok, preview?.error || "missing preview");
      assert(preview.capture, "capture missing");
      assert(preview.capture.position === position, `position ${preview.capture.position}`);
      assert(client.sides.A!.tipId === tipBefore, "seek moved tip");
      assert(client.sides.A!.rngAfterHex === rngBefore, "seek moved rng");
      return `node ${nodeId} position ${position} floats ${preview.capture.values.length}`;
    });

    await runChecked(scenarios, "3", "Seek capture matches an independent prefix", async () => {
      const nodeId = client.sides.A!.nodeIds[promptIds.length + 11];
      const position = promptIds.length - 1 + 12;
      const prefix = client.sides.A!.tokenIds.slice(0, promptIds.length + 12);
      const preview = [...client.log].reverse().find((m) => m.type === "genPreview" && m.ok && m.nodeId === nodeId);
      assert(preview?.capture, "no stored capture");
      const independent = capturePrefix(mod, prefix, position);
      assert(independent.schemaVersion === preview.capture.schemaVersion, "schema");
      assert(sameNumbers(preview.capture.values, independent.values), "capture bytes differ");
      return `bit-equal floats ${independent.values.length} schema ${independent.schemaVersion}`;
    });

    await runChecked(scenarios, "4", "Seek does not change the next token", async () => {
      const runId = ++runSeq;
      await client.start(runId, "A", GC41B_FIXTURE.prompt, sampler);
      for (let i = 0; i < 12; i++) await client.step(runId);
      const tipBefore = client.sides.A!.tipId;
      const rngBefore = client.sides.A!.rngAfterHex;
      const nodeId = client.sides.A!.nodeIds[promptIds.length + 11];
      const preview = await client.seek(runId, "A", client.sides.A!.branchId, nodeId, client.lastRevision);
      assert(preview?.ok, preview?.error || "seek failed");
      assert(client.sides.A!.tipId === tipBefore, "tip changed");
      assert(client.sides.A!.rngAfterHex === rngBefore, "rng changed");
      for (let i = 0; i < 20; i++) await client.step(runId);
      const got = client.generated("A", promptIds.length);
      assert(sameNumbers(got, control), `diverged at ${got.findIndex((id, i) => id !== control[i])}`);
      await client.cancel(runId);
      return "token 13 and the remaining 19 match the control run";
    });

    await runChecked(scenarios, "5", "Prefix at step 12 replays the tail", async () => {
      const prefix = promptIds.concat(control.slice(0, 12));
      const hex = rngAfterDraws(seedHex, 12);
      const reproduced = oracle(mod, prefix, hex, sampler, 20);
      reproduced.engine.close();
      assert(sameNumbers(reproduced.ids, control.slice(12)), "tail ids");
      assert(reproduced.hex === rngAfterDraws(seedHex, 32), "final rng");
      return `tail 20 rng ${reproduced.hex}`;
    });

    await runChecked(scenarios, "6", "A and B stay independent", async () => {
      const runA = ++runSeq;
      await client.start(runA, "A", GC41B_FIXTURE.prompt, sampler);
      const idsA = client.sides.A!.tokenIds.slice();
      for (let i = 0; i < 8; i++) await client.step(runA);
      const soloA = client.generated("A", idsA.length);
      const nodeA = client.sides.A!.nodeIds[idsA.length + 3];
      const capA = await client.seek(runA, "A", "bA", nodeA, client.lastRevision);
      assert(capA?.ok && capA.capture, "solo A capture");
      await client.cancel(runA);

      const runB = ++runSeq;
      await client.start(runB, "B", PROMPT_B, sampler);
      const idsB = client.sides.B!.tokenIds.slice();
      for (let i = 0; i < 8; i++) await client.step(runB);
      const soloB = client.generated("B", idsB.length);
      await client.cancel(runB);

      const runBoth = ++runSeq;
      await client.start(runBoth, "A", GC41B_FIXTURE.prompt, sampler);
      await client.start(runBoth, "B", PROMPT_B, sampler);
      assert(client.sides.A!.branchId !== client.sides.B!.branchId, "branch ids");
      for (let i = 0; i < 4; i++) await client.step(runBoth);
      const tipA = client.sides.A!.tipId;
      const rngA = client.sides.A!.rngAfterHex;
      const mid = client.sides.A!.nodeIds[idsA.length + 3];
      const capMid = await client.seek(runBoth, "A", client.sides.A!.branchId, mid, client.lastRevision);
      assert(capMid?.ok && capMid.capture, capMid?.error || "mid capture");
      assert(sameNumbers(capMid.capture.values, capA.capture.values), "A capture diverged while B ran");
      assert(client.sides.A!.tipId === tipA && client.sides.A!.rngAfterHex === rngA, "seek changed A");
      for (let i = 0; i < 4; i++) await client.step(runBoth);
      assert(sameNumbers(client.generated("A", idsA.length), soloA), "A diverged from solo");
      assert(sameNumbers(client.generated("B", idsB.length), soloB), "B diverged from solo");
      await client.cancel(runBoth);
      return `A ${soloA.length} B ${soloB.length} capture bit-equal`;
    });

    await runChecked(checks, "1", "Pause during play ignores a stale revision", async () => {
      const runId = ++runSeq;
      await client.start(runId, "A", GC41B_FIXTURE.prompt, sampler);
      const promptTip = client.sides.A!.tipId;
      const promptLength = client.sides.A!.tokenIds.length;
      await client.request({
        type: "genPlay",
        runId,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: { A: promptTip },
      });
      const start = performance.now();
      while (client.generated("A", promptLength).length < 3) {
        if (performance.now() - start > 15000) break;
        const msg = await client.read(500);
        if (!msg) continue;
        client.ingest(msg);
      }
      assert(client.generated("A", promptLength).length >= 1, "play produced no token");
      const batch = await client.request({
        type: "genPause",
        runId,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: { A: promptTip },
      });
      const pause = batch.find((m) => m.type === "genAck" && m.command === "genPause");
      assert(pause?.paused === true, batch.find((m) => m.type === "genError")?.message || "pause was not confirmed");
      const settled = client.generated("A", promptLength).length;
      const extra = await quietTokens(400);
      assert(extra === 0, `tokens after confirmed pause ${extra}`);
      assert(client.generated("A", promptLength).length === settled, "delta appended after pause");
      await client.cancel(runId);
      return `paused after ${settled} tokens, stale lastRevision 0`;
    });

    await runChecked(checks, "2", "Play/Pause/Play does not double the stream", async () => {
      const runId = ++runSeq;
      await client.start(runId, "A", GC41B_FIXTURE.prompt, sampler);
      const promptLength = client.sides.A!.tokenIds.length;
      const promptTip = client.sides.A!.tipId;
      const play = async () => {
        await client.request({
          type: "genPlay",
          runId,
          requestId: client.allocRequest(),
          lastRevision: client.lastRevision,
          expectedTips: client.tips(),
        });
      };
      const pause = async () => {
        const before = client.sides.A!.tokenIds.length;
        const start = performance.now();
        while (client.sides.A!.tokenIds.length < before + 2 && performance.now() - start < 10000) {
          const msg = await client.read(300);
          if (!msg) continue;
          client.ingest(msg);
        }
        const batch = await client.request({
          type: "genPause",
          runId,
          requestId: client.allocRequest(),
          lastRevision: 0,
          expectedTips: { A: promptTip },
        });
        assert(batch.some((m) => m.type === "genAck" && m.paused === true), "pause ack");
        const extra = await quietTokens(200);
        assert(extra === 0, "tokens after confirmed pause");
      };
      await play();
      await pause();
      await play();
      await pause();
      await play();
      await pause();
      const got = client.generated("A", promptLength);
      const reproduced = oracle(mod, promptIds, seedHex, sampler, got.length);
      reproduced.engine.close();
      assert(sameNumbers(got, reproduced.ids), "play/pause stream diverged");
      await client.cancel(runId);
      return `${got.length} tokens match one RNG stream`;
    });

    await runChecked(checks, "3", "Cancel then Start does not leak the old run", async () => {
      const oldId = ++runSeq;
      await client.start(oldId, "A", GC41B_FIXTURE.prompt, sampler);
      const tipOld = client.sides.A!.tipId;
      await client.request({
        type: "genPlay",
        runId: oldId,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: { A: tipOld },
      });
      const start = performance.now();
      while (!client.log.some((m) => m.type === "genDelta" && m.runId === oldId) && performance.now() - start < 10000) {
        const msg = await client.read(300);
        if (msg) client.ingest(msg);
      }
      await client.cancel(oldId);
      const fresh = ++runSeq;
      await client.start(fresh, "A", GC41B_FIXTURE.prompt, sampler);
      const tipNew = client.sides.A!.tipId;
      await client.request({
        type: "genPlay",
        runId: fresh,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: { A: tipNew },
      });
      const until = performance.now() + 1500;
      while (performance.now() < until) {
        const msg = await client.read(100);
        if (!msg) continue;
        client.ingest(msg);
      }
      await client.request({
        type: "genPause",
        runId: fresh,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: { A: tipNew },
      });
      const leaked = client.log.filter((m) => m.type === "genDelta" && m.runId === oldId && client.log.indexOf(m) > client.log.findIndex((x) => x.type === "genAck" && x.command === "genCancel" && x.runId === oldId));
      assert(leaked.length === 0, `old run published ${leaked.length} deltas`);
      const freshTokens = client.generated("A", promptIds.length);
      assert(freshTokens.length > 0, "new run produced nothing");
      const reproduced = oracle(mod, promptIds, seedHex, sampler, freshTokens.length);
      reproduced.engine.close();
      assert(sameNumbers(freshTokens, reproduced.ids), "new run diverged");
      await client.cancel(fresh);
      return `new run ${freshTokens.length} tokens, old run silent`;
    });

    await runChecked(checks, "4", "100 seeks during play keep the latest preview", async () => {
      const runId = ++runSeq;
      await client.start(runId, "A", GC41B_FIXTURE.prompt, sampler);
      const promptLength = client.sides.A!.tokenIds.length;
      const nodeId = client.sides.A!.nodeIds[0];
      const branchId = client.sides.A!.branchId;
      await client.request({
        type: "genPlay",
        runId,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: { A: client.sides.A!.tipId },
      });
      const ids: number[] = [];
      for (let i = 0; i < 100; i++) {
        const requestId = client.allocRequest();
        ids.push(requestId);
        client.post({
          type: "genSeek",
          runId,
          requestId,
          lastRevision: 0,
          side: "A",
          branchId,
          nodeId,
        });
      }
      const start = performance.now();
      while (performance.now() - start < 20000) {
        const msg = await client.read(200);
        if (!msg) {
          if (client.log.some((m) => m.type === "genAck" && m.requestId === ids[99])) break;
          continue;
        }
        client.ingest(msg);
        if (msg.type === "genAck" && msg.requestId === ids[99]) break;
      }
      await client.request({
        type: "genPause",
        runId,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: { A: client.sides.A!.nodeIds[0] },
      });
      const last = [...client.log].reverse().find((m) => m.type === "genPreview" && m.requestId === ids[99]);
      assert(last?.ok && !last.superseded, last?.error || "last preview missing");
      assert(last.nodeId === nodeId && last.branchId === branchId, "last preview address");
      const superseded = client.log.filter((m) => m.type === "genPreview" && m.superseded && ids.includes(m.requestId ?? -1)).length;
      assert(superseded >= 1, "no superseded preview");
      const got = client.generated("A", promptLength);
      const reproduced = oracle(mod, promptIds, seedHex, sampler, got.length);
      reproduced.engine.close();
      assert(sameNumbers(got, reproduced.ids), "seek changed the token stream");
      assert(client.sides.A!.rngAfterHex === rngAfterDraws(seedHex, got.length), "seek changed rng");
      await client.cancel(runId);
      return `latest of 100 ok, superseded ${superseded}, tokens ${got.length}`;
    });

    await runChecked(checks, "5", "Repeated requestId does not append twice", async () => {
      const runId = ++runSeq;
      await client.start(runId, "A", GC41B_FIXTURE.prompt, sampler);
      const promptLength = client.sides.A!.tokenIds.length;
      const requestId = client.allocRequest();
      const cmd = {
        type: "genStep",
        runId,
        requestId,
        lastRevision: client.lastRevision,
        expectedTips: client.tips(),
      };
      await client.request(cmd);
      const after = client.sides.A!.tokenIds.length;
      assert(after === promptLength + 1, "first step did not append");
      const seenBefore = client.appliedCount();
      const replay = await client.request(cmd);
      assert(client.sides.A!.tokenIds.length === after, "worker appended twice");
      assert(client.appliedCount() === seenBefore, "client applied a second revision");
      const replayDelta = replay.find((m) => m.type === "genDelta");
      assert(replayDelta?.revision === 1, "replay was not the stored delta");
      await client.cancel(runId);
      return "one token on the worker and on the client";
    });

    await runChecked(checks, "6", "Lost deltas rebuild and seek", async () => {
      const runId = ++runSeq;
      await client.start(runId, "A", GC41B_FIXTURE.prompt, sampler);
      for (let i = 0; i < 4; i++) await client.step(runId);
      const kept = client.lastRevision;
      const visible = client.sides.A!.tokenIds.length;
      let rev = kept;
      let tipId = client.sides.A!.tipId;
      client.holdDeltas = true;
      try {
        for (let i = 0; i < 3; i++) {
          const stepped = await client.request({
            type: "genStep",
            runId,
            requestId: client.allocRequest(),
            lastRevision: rev,
            expectedTips: { A: tipId },
          });
          const delta = stepped.find((m) => m.type === "genDelta" && m.side === "A" && m.kind === "token");
          assert(delta?.nodeId && delta.revision !== undefined, "held step did not append");
          rev = delta.revision;
          tipId = delta.nodeId;
        }
      } finally {
        client.holdDeltas = false;
      }
      const batch = await client.request({
        type: "genStep",
        runId,
        requestId: client.allocRequest(),
        lastRevision: kept,
        expectedTips: { A: client.sides.A!.tipId },
      });
      const gap = batch.find((m) => m.code === "revision-gap");
      assert(gap, "missing revision gap");
      assert(typeof gap.revision === "number" && gap.revision > kept, "gap revision");
      assert(!batch.some((m) => m.type === "genDelta"), "gap also appended");
      const branch = gap.revisionGap?.find((b) => b.side === "A");
      assert(branch, "branch summary missing");
      assert(branch.nodeIds.length === branch.tokenIds.length, "nodeIds");
      assert(branch.tokenIds.length === visible + 3, `resync length ${branch.tokenIds.length}`);
      const middle = branch.nodeIds[branch.nodeIds.length - 2];
      const preview = await client.seek(runId, "A", branch.branchId, middle, gap.revision);
      assert(preview?.ok, preview?.error || "seek after resync failed");
      assert(preview.nodeId === middle && preview.branchId === branch.branchId, "address");
      await client.cancel(runId);
      return `revision ${gap.revision} node ${middle} branch ${branch.branchId}`;
    });

    await runChecked(checks, "7", "Side B fails after side A commits", async () => {
      const runId = ++runSeq;
      const bad = { ...sampler, temperature: -1 };
      await client.start(runId, "A", GC41B_FIXTURE.prompt, sampler);
      await client.start(runId, "B", PROMPT_B, bad);
      if (!client.sides.A || !client.sides.B) {
        throw new Error(`missing side after start A=${Boolean(client.sides.A)} B=${Boolean(client.sides.B)}`);
      }
      const promptA = client.sides.A.tokenIds.length;
      const promptB = client.sides.B!.tokenIds.length;
      const rngB = client.sides.B!.rngAfterHex;
      const first = await client.step(runId);
      assert(first.some((m) => m.type === "genDelta" && m.side === "A" && m.kind === "token"), "A did not commit");
      assert(!first.some((m) => m.type === "genDelta" && m.side === "B"), "B appended");
      assert(first.some((m) => m.type === "genError"), "missing B error");
      assert(client.sides.B!.tokenIds.length === promptB, "B history grew");
      assert(client.sides.B!.rngAfterHex === rngB, "B rng moved");
      const tipA = client.sides.A!.tipId;
      const second = await client.step(runId);
      assert(second.some((m) => m.type === "genDelta" && m.side === "A"), "A could not continue");
      assert(client.sides.A!.tipId !== tipA, "A tip stuck");
      const preview = await client.seek(runId, "A", client.sides.A!.branchId, client.sides.A!.nodeIds[promptA], client.lastRevision);
      assert(preview?.ok && preview.capture, "A capture after B failure");
      const grown = client.sides.A.tokenIds.length - promptA;
      await client.cancel(runId);
      return `A tokens ${grown}, B unchanged`;
    });

    await runChecked(checks, "8", "One side reaches EOS while the other continues", async () => {
      const runId = ++runSeq;
      const greedy = { ...sampler, temperature: 0, topK: 0, topP: 0 };
      await client.start(runId, "A", GC41B_FIXTURE.prompt, greedy);
      await client.start(runId, "B", PROMPT_B, sampler);
      const lenB = client.sides.B!.tokenIds.length;
      await client.request({
        type: "genPlay",
        runId,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: client.tips(),
      });
      const start = performance.now();
      let eos: Msg | undefined;
      while (!eos && performance.now() - start < 60000) {
        const msg = await client.read(1000);
        if (!msg) continue;
        const before = client.sides.A?.tokenIds.length ?? 0;
        client.ingest(msg);
        if (msg.type === "genDelta" && msg.runId === runId && msg.side === "A" && msg.kind === "eos") {
          assert(client.sides.A!.tokenIds.length === before, "EOS created a node");
          eos = msg;
        }
      }
      assert(eos?.separatorTokenId === 1, "A did not publish EOS");
      assert(client.generated("B", lenB).length > 0, "B did not run beside A");
      await client.request({
        type: "genPause",
        runId,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: client.tips(),
      });
      const bBefore = client.sides.B!.tokenIds.length;
      const next = await client.step(runId);
      assert(!next.some((m) => m.side === "A" && m.kind === "token"), "A continued after EOS");
      assert(next.some((m) => m.side === "B" && m.kind === "token"), "B stopped after A's EOS");
      assert(client.sides.B!.tokenIds.length === bBefore + 1, "B did not grow by one");
      await client.cancel(runId);
      return `A eos without a new node, B kept generating`;
    });

    await runChecked(checks, "9", "Sensitivity does not drop history or the play wait", async () => {
      const compareRun = 7;
      client.post({
        type: "compare",
        requestId: client.allocRequest(),
        runId: compareRun,
        promptA: "A",
        promptB: "B",
      });
      let compared: Msg | undefined;
      const compareStart = performance.now();
      while (!compared && performance.now() - compareStart < 60000) {
        const msg = await client.read(1000);
        if (!msg) continue;
        client.ingest(msg);
        if (msg.type === "compare" && msg.runId === compareRun) compared = msg;
      }
      assert(compared?.ok, compared?.error || "compare failed");
      const runId = ++runSeq;
      await client.start(runId, "A", GC41B_FIXTURE.prompt, sampler);
      const promptLength = client.sides.A!.tokenIds.length;
      await client.request({
        type: "genPlay",
        runId,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: { A: client.sides.A!.tipId },
      });
      client.post({
        type: "computeSensitivity",
        runId: compareRun,
        side: "A",
        sessionId: compared.sessionIdA,
        position: compared.positionA,
      });
      let sens: Msg | undefined;
      const sensStart = performance.now();
      while (!sens && performance.now() - sensStart < 60000) {
        const msg = await client.read(500);
        if (!msg) continue;
        client.ingest(msg);
        if (msg.type === "genError" && msg.code === "round-failed" && String(msg.message).includes("sensitivity")) {
          throw new Error("play aborted on sensitivity-active");
        }
        if (msg.type === "sensitivityDone" && msg.runId === compareRun) sens = msg;
      }
      assert(sens?.ok !== false, sens?.error || "sensitivity did not finish");
      const waitStart = performance.now();
      while (client.generated("A", promptLength).length < 4 && performance.now() - waitStart < 15000) {
        const msg = await client.read(300);
        if (!msg) continue;
        client.ingest(msg);
      }
      await client.request({
        type: "genPause",
        runId,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: client.tips(),
      });
      const got = client.generated("A", promptLength);
      assert(got.length >= 4, `only ${got.length} tokens around sensitivity`);
      const reproduced = oracle(mod, promptIds, seedHex, sampler, got.length);
      reproduced.engine.close();
      assert(sameNumbers(got, reproduced.ids), "sensitivity changed the stream");
      await client.cancel(runId);
      return `${got.length} tokens, history kept, play resumed`;
    });

    await runChecked(checks, "11", "Inbox accepts a command during Play", async () => {
      const runId = ++runSeq;
      await client.start(runId, "A", GC41B_FIXTURE.prompt, sampler);
      const tipId = client.sides.A!.tipId;
      await client.request({
        type: "genPlay",
        runId,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: { A: tipId },
      });
      const started = performance.now();
      while (!client.log.some((m) => m.type === "genDelta" && m.runId === runId) && performance.now() - started < 10000) {
        const msg = await client.read(200);
        if (msg) client.ingest(msg);
      }
      assert(client.log.some((m) => m.type === "genDelta" && m.runId === runId), "play did not start");
      const batch = await client.request({
        type: "genPause",
        runId,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: { A: tipId },
      });
      assert(batch.some((m) => m.command === "genPause" && m.paused), "pause was not handled during play");
      await client.cancel(runId);
      return "genPause acknowledged while play had already published a delta";
    });

    await runChecked(scenarios, "7", "EOS, limit, cancel, duplicate request, commit rollback", async () => {
      const runId = ++runSeq;
      const greedy = { ...sampler, temperature: 0, topK: 0, topP: 0 };
      await client.start(runId, "A", GC41B_FIXTURE.prompt, greedy);
      const promptLength = client.sides.A!.tokenIds.length;
      const playBatch = await client.request({
        type: "genPlay",
        runId,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: { A: client.sides.A!.tipId },
      });
      const playErr = playBatch.find((m) => m.type === "genError");
      if (playErr) throw new Error(playErr.message || playErr.code || "play failed");
      const playStart = performance.now();
      let stopMsg: Msg | undefined;
      while (!stopMsg && performance.now() - playStart < 90000) {
        const msg = await client.read(1000);
        if (!msg) continue;
        client.ingest(msg);
        if (msg.type === "genDelta" && (msg.kind === "limit" || msg.kind === "eos") && msg.runId === runId) stopMsg = msg;
        if (msg.type === "genError" && msg.runId === runId) throw new Error(msg.message || msg.code || "play error");
        if ((client.sides.A?.tokenIds.length ?? 0) > 520) throw new Error("passed the position limit");
      }
      assert(stopMsg, `worker did not stop, tokens ${client.sides.A?.tokenIds.length ?? 0}`);
      await client.request({
        type: "genPause",
        runId,
        requestId: client.allocRequest(),
        lastRevision: 0,
        expectedTips: { A: client.sides.A!.tipId },
      });
      const stopped = client.sides.A!.tokenIds.length;
      if (stopMsg.kind === "limit") {
        assert(stopped === 512, `n tokens ${stopped}`);
        assert(client.sides.A!.termination?.reason === "limit", "history has no limit termination");
      } else {
        assert(stopMsg.separatorTokenId === 1, "EOS separator");
        assert(client.sides.A!.termination?.reason === "eos", "history has no eos termination");
        assert(stopped < 512, "EOS grew to the limit");
      }
      const extra = await quietTokens(300);
      assert(extra === 0, "tokens after limit");
      const beforeStep = client.sides.A!.tokenIds.length;
      const limited = await client.step(runId);
      assert(!limited.some((m) => m.kind === "token"), "step after limit appended");
      assert(client.sides.A!.tokenIds.length === beforeStep, "length changed after limit");

      const engine = createWasmGenEngine(mod);
      const primed = engine.prime(promptIds);
      assert(primed.ok, "prime");
      while (engine.nTokens() < engine.limit) {
        const id = 2 + (engine.nTokens() % 200);
        const token = id === 1 ? 2 : id;
        const proposed = engine.propose(token);
        assert(proposed.ok, proposed.ok ? "" : proposed.error);
        const committed = engine.commit(token);
        assert(committed.ok, committed.ok ? "" : committed.error);
      }
      const n = engine.nTokens();
      const hash = engine.kvHash();
      const rejected = engine.propose(2);
      assert(!rejected.ok, "propose at 512 succeeded");
      assert(engine.nTokens() === n && engine.kvHash() === hash, "full propose changed KV");
      engine.close();
      await client.cancel(runId);
      return `worker stopped on ${stopMsg.kind} at ${stopped} (prompt ${promptLength}); raw propose rejected, kv unchanged`;
    });
  } finally {
    client.close();
  }

  return { scenarios, checks };
}

const pending = runAudit();
(window as unknown as { __gcGenAudit: Promise<{ scenarios: Check[]; checks: Check[] }> }).__gcGenAudit = pending;
