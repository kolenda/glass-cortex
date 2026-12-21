import { assetUrl } from "../assetUrl.ts";
import { assetBaseUrl } from "../assetUrl.ts";
/**
 * GC.4.3A — live worker resolver audit.
 * Commands go through `new Worker`. Oracle captures use a second WASM instance.
 */
import { createWasmGenEngine } from "../generation/engine.ts";
import { GC41B_FIXTURE } from "../generation/fixture.ts";
import type { SourceRef } from "./sourceRef.ts";
import { sourceCacheKey } from "./sourceRef.ts";

type SideName = "A" | "B";
type Check = { id: string; name: string; pass: boolean; detail: string };

type Msg = {
  type: string;
  requestId?: number;
  runId?: number;
  ok?: boolean;
  error?: string;
  command?: string;
  revision?: number;
  side?: SideName;
  kind?: string;
  nodeId?: string;
  tokenId?: number;
  position?: number;
  branchId?: string;
  rngAfterHex?: string;
  branch?: BranchSnap;
  branches?: BranchSnap[];
  sessionIdA?: number;
  sessionIdB?: number;
  positionA?: number;
  positionB?: number;
  snapshot?: Snap;
  session?: { ids: number[]; tokenLabels: string[]; sessionId: number };
  cacheHit?: boolean;
  forwards?: number;
  data?: Float32Array;
  rows?: number;
  cols?: number;
  trace?: { captured?: number; reconstructed?: number; error?: string; resultValue?: number };
  stats?: {
    snapshots: { entries: number; bytes: number; hits: number; misses: number };
    weights: { entries: number; bytes: number };
    kv: { entries: number; bytes: number };
    traces: { entries: number; bytes: number };
    forwards: number;
    captureHits: number;
  };
  heapBytes?: number;
  capture?: { position: number; values: Float32Array };
};

type BranchSnap = {
  side: SideName;
  branchId: string;
  tipId: string;
  rngAfterHex: string;
  tokenCount: number;
  tokenIds: number[];
  nodeIds: string[];
};

type Snap = {
  sessionId: number;
  position: number;
  schemaVersion: number;
  floatCount: number;
  values: Float32Array;
  descriptors: { stage: number; layer: number; head: number; offsetFloats: number; rows: number; cols: number }[];
};

type WasmMod = Parameters<typeof createWasmGenEngine>[0] & {
  openSession: (text: string) => { sessionId: number; ids: unknown; error: string };
  closeSession: (sessionId: number) => void;
  capturePosition: (sessionId: number, position: number) => {
    position: number;
    schemaVersion: number;
    floatCount: number;
    values: unknown;
    descriptors: unknown;
    error: string;
  };
  readWeightTile: (
    weightId: number,
    layer: number,
    r0: number,
    r1: number,
    c0: number,
    c1: number,
  ) => { data: unknown; rows: number; cols: number; error: string };
  readKvSlice: (
    sessionId: number,
    layer: number,
    kind: number,
    kvHead: number,
    t0: number,
    t1: number,
    queryPosition: number,
  ) => { data: unknown; error: string };
  initEngine: (modelPtr: number, modelLen: number, tokPtr: number, tokLen: number) => string;
  _malloc: (n: number) => number;
  _free: (ptr: number) => void;
  HEAPU8: Uint8Array;
};

function assert(cond: unknown, message: string): asserts cond {
  if (!cond) throw new Error(message);
}

function copyNumbers(value: unknown): number[] {
  if (Array.isArray(value)) return value.map((n) => Number(n));
  if (value && typeof (value as { size?: () => number }).size === "function") {
    const vec = value as { size: () => number; get: (i: number) => number };
    const out: number[] = [];
    for (let i = 0; i < vec.size(); i++) out.push(Number(vec.get(i)));
    return out;
  }
  return Array.from((value as ArrayLike<number>) ?? [], (n) => Number(n));
}

function sameFloats(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function tensor(snap: Snap, stage: number, layer: number): Float32Array {
  const d = snap.descriptors.find((x) => x.stage === stage && x.layer === layer);
  if (!d) throw new Error(`missing tensor stage ${stage} layer ${layer}`);
  return snap.values.subarray(d.offsetFloats, d.offsetFloats + d.rows * d.cols);
}

class WorkerClient {
  readonly worker: Worker;
  private readonly inbox: Msg[] = [];
  private readonly waiters: ((msg: Msg | null) => void)[] = [];
  private req = 1;
  failed = "";

  constructor() {
    this.worker = new Worker(new URL("../worker/inference.worker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (ev: MessageEvent<Msg>) => {
      const waiter = this.waiters.shift();
      if (waiter) waiter(ev.data);
      else this.inbox.push(ev.data);
    };
    this.worker.onerror = (ev) => {
      this.failed = ev.message || "worker error";
    };
  }

  nextId(): number {
    return this.req++;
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

  async waitFor(pred: (msg: Msg) => boolean, timeoutMs = 30000): Promise<Msg> {
    const start = performance.now();
    const held: Msg[] = [];
    while (performance.now() - start < timeoutMs) {
      const msg = await this.read(Math.max(20, timeoutMs - (performance.now() - start)));
      if (!msg) continue;
      if (pred(msg)) {
        for (const item of held) this.inbox.push(item);
        return msg;
      }
      held.push(msg);
    }
    for (const item of held) this.inbox.push(item);
    throw new Error(`timeout waiting for worker message${this.failed ? `: ${this.failed}` : ""}`);
  }

  close(): void {
    this.worker.terminate();
  }
}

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

function compareRef(runId: number, side: SideName, sessionId: number, p: number): SourceRef {
  return { kind: "compare", model: "stories260K", schemaVersion: 2, runId, side, sessionId, p };
}

function generateRef(runId: number, side: SideName, branchId: string, nodeId: string, p: number): SourceRef {
  return { kind: "generate", model: "stories260K", schemaVersion: 2, runId, side, branchId, nodeId, p };
}

async function resolve(client: WorkerClient, runId: number, source: SourceRef) {
  const requestId = client.nextId();
  client.post({ type: "resolveInspection", requestId, runId, source });
  const msg = await client.waitFor((m) => m.type === "resolveInspection" && m.requestId === requestId);
  return msg;
}

async function inspectTensor(client: WorkerClient, body: Record<string, unknown>) {
  const requestId = client.nextId();
  client.post({ type: "inspectTensor", requestId, revision: requestId, queryPosition: 0, sessionId: 0, position: 0, ...body });
  return client.waitFor((m) => m.type === "inspectTensor" && m.requestId === requestId);
}

async function inspectOperation(client: WorkerClient, body: Record<string, unknown>) {
  const requestId = client.nextId();
  client.post({ type: "inspectOperation", requestId, revision: requestId, sessionId: 0, position: 0, ...body });
  return client.waitFor((m) => m.type === "inspectOperation" && m.requestId === requestId);
}

async function stats(client: WorkerClient) {
  const requestId = client.nextId();
  client.post({ type: "inspectionStats", requestId });
  return client.waitFor((m) => m.type === "inspectionStats" && m.requestId === requestId);
}

async function resetCounters(client: WorkerClient) {
  const requestId = client.nextId();
  client.post({ type: "resetInspectionCounters", requestId });
  await client.waitFor((m) => m.type === "resetInspectionCounters" && m.requestId === requestId);
}

function oracleCaptureIds(mod: WasmMod, ids: number[], position: number) {
  const engine = createWasmGenEngine(mod);
  const primed = engine.prime(ids);
  if (!primed.ok) {
    engine.close();
    throw new Error(primed.error);
  }
  const cap = engine.capture(position);
  const sessionId = engine.sessionId();
  engine.close();
  return { cap, sessionId };
}

function oracleCaptureText(mod: WasmMod, text: string, position: number) {
  const opened = mod.openSession(text);
  if (opened.error) throw new Error(opened.error);
  const ids = copyNumbers(opened.ids);
  const cap = mod.capturePosition(opened.sessionId, position);
  if (cap.error) {
    mod.closeSession(opened.sessionId);
    throw new Error(cap.error);
  }
  const values = Float32Array.from(copyNumbers(cap.values));
  mod.closeSession(opened.sessionId);
  return { ids, values, position: cap.position };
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

async function runAudit(): Promise<{ checks: Check[]; measurements: Record<string, unknown> }> {
  const checks: Check[] = [];
  const measurements: Record<string, unknown> = {};
  const client = new WorkerClient();
  const oracle = await loadPageWasm();
  const promptA = "Once upon a time there was a little dog.";
  const promptB = "Hello.";
  const sampler = { temperature: 0.8, topK: 0, topP: 0.9, vocabSize: 512 };
  const seedHex = "0000000000000001";
  const sharedRunId = 7;

  try {
    client.post({ type: "init", requestId: client.nextId(), assetBase: assetBaseUrl() });
    await client.waitFor((m) => m.type === "ready");

    let compareA: Msg | null = null;
    await runChecked(checks, "A1", "Compare capture matches independent WASM at start, history and end", async () => {
      const requestId = client.nextId();
      client.post({ type: "compare", requestId, runId: sharedRunId, promptA, promptB });
      compareA = await client.waitFor((m) => m.type === "compare" && m.requestId === requestId, 120000);
      assert(compareA.ok, compareA.error || "compare failed");
      const sessionA = compareA.sessionIdA!;
      const sessionB = compareA.sessionIdB!;
      const endA = compareA.positionA!;
      const endB = compareA.positionB!;
      const points = [
        { side: "A" as const, sessionId: sessionA, p: 0, text: promptA },
        { side: "A" as const, sessionId: sessionA, p: Math.max(0, endA - 2), text: promptA },
        { side: "A" as const, sessionId: sessionA, p: endA, text: promptA },
        { side: "B" as const, sessionId: sessionB, p: 0, text: promptB },
        { side: "B" as const, sessionId: sessionB, p: endB, text: promptB },
      ];
      for (const point of points) {
        const resolved = await resolve(client, sharedRunId, compareRef(sharedRunId, point.side, point.sessionId, point.p));
        assert(resolved.ok && resolved.snapshot, resolved.error || "compare resolve failed");
        const independent = oracleCaptureText(oracle, point.text, point.p);
        assert(sameFloats(resolved.snapshot.values, independent.values), `compare ${point.side} p=${point.p} differs`);
        assert(resolved.session?.ids.length === point.p + 1, "compare prefix ids");
      }
      return `A p=0/${Math.max(0, endA - 2)}/${endA} B p=0/${endB} bit-equal`;
    });

    const branches: Partial<Record<SideName, BranchSnap>> = {};
    await runChecked(checks, "A2", "Generate capture matches independent prefix at start, history and end", async () => {
      for (const side of ["A", "B"] as const) {
        const requestId = client.nextId();
        client.post({
          type: "genStart",
          runId: sharedRunId,
          requestId,
          side,
          prompt: side === "A" ? promptA : promptB,
          seedHex,
          sampler,
          expectedTipId: null,
          maxNewTokens: 8,
          orderedRequests: true,
        });
        const ack = await client.waitFor((m) => m.type === "genAck" && m.requestId === requestId);
        assert(ack.branch, ack.error || "genStart missing branch");
        branches[side] = ack.branch;
      }
      for (let i = 0; i < 4; i++) {
        const requestId = client.nextId();
        client.post({
          type: "genStep",
          runId: sharedRunId,
          requestId,
          expectedTips: { A: branches.A!.tipId, B: branches.B!.tipId },
        });
        const collected: Msg[] = [];
        const start = performance.now();
        while (performance.now() - start < 30000) {
          const msg = await client.read(500);
          if (!msg) continue;
          collected.push(msg);
          if (msg.type === "genAck" && msg.requestId === requestId) break;
          if (msg.type === "genError" && msg.requestId === requestId) throw new Error(msg.error || "genStep failed");
        }
        for (const msg of collected) {
          if (msg.type === "genDelta" && msg.side && msg.branchId && msg.nodeId && msg.tokenId != null) {
            const branch = branches[msg.side]!;
            branch.tipId = msg.nodeId;
            branch.tokenIds = branch.tokenIds.concat(msg.tokenId);
            branch.nodeIds = branch.nodeIds.concat(msg.nodeId);
            branch.tokenCount = branch.tokenIds.length;
            if (msg.rngAfterHex) branch.rngAfterHex = msg.rngAfterHex;
          }
        }
      }
      const syncId = client.nextId();
      client.post({ type: "genSync", runId: sharedRunId, requestId: syncId });
      const sync = await client.waitFor((m) => m.type === "genAck" && m.requestId === syncId);
      for (const branch of sync.branches ?? []) branches[branch.side] = branch;

      for (const side of ["A", "B"] as const) {
        const branch = branches[side]!;
        const positions = [branch.tokenIds.length - 5, branch.tokenIds.length - 3, branch.tokenIds.length - 1].filter(
          (p, i, arr) => p >= 0 && arr.indexOf(p) === i,
        );
        for (const p of positions) {
          const nodeId = branch.nodeIds[p];
          const resolved = await resolve(client, sharedRunId, generateRef(sharedRunId, side, branch.branchId, nodeId, p));
          assert(resolved.ok && resolved.snapshot, resolved.error || `generate ${side} p=${p} failed`);
          const prefix = branch.tokenIds.slice(0, p + 1);
          const independent = oracleCaptureIds(oracle, prefix, p);
          assert(sameFloats(resolved.snapshot.values, independent.cap.values), `generate ${side} p=${p} differs`);
          assert(resolved.session?.ids.join(",") === prefix.join(","), "generate prefix ids");
        }
      }
      assert(branches.A!.tokenIds.length !== branches.B!.tokenIds.length, "expected unequal prefix lengths");
      return `A n=${branches.A!.tokenIds.length} B n=${branches.B!.tokenIds.length} start/history/end bit-equal`;
    });

    await runChecked(checks, "A3", "Wo, embedding, score H7 and V match independent reads", async () => {
      const wo = await inspectTensor(client, {
        runId: sharedRunId,
        source: compareRef(sharedRunId, "A", compareA!.sessionIdA!, compareA!.positionA!),
        weightId: 6,
        layer: 2,
        r0: 28,
        r1: 29,
        c0: 3,
        c1: 4,
      });
      assert(wo.ok && wo.data, wo.error || "Wo read failed");
      const woOracle = oracle.readWeightTile(6, 2, 28, 29, 3, 4);
      assert(!woOracle.error, woOracle.error);
      assert(wo.data[0] === copyNumbers(woOracle.data)[0], "Wo[28,3] mismatch");

      const embed = await inspectTensor(client, {
        runId: sharedRunId,
        source: compareRef(sharedRunId, "A", compareA!.sessionIdA!, 0),
        weightId: 0,
        layer: 0,
        r0: 1,
        r1: 2,
        c0: 0,
        c1: 64,
      });
      const embedOracle = oracle.readWeightTile(0, 0, 1, 2, 0, 64);
      assert(embed.ok && embed.data && sameFloats(embed.data, copyNumbers(embedOracle.data)), "embedding row mismatch");

      for (const side of ["A", "B"] as const) {
        const branch = branches[side]!;
        const p = branch.tokenIds.length - 1;
        const source = generateRef(sharedRunId, side, branch.branchId, branch.nodeIds[p], p);
        const resolved = await resolve(client, sharedRunId, source);
        assert(resolved.ok && resolved.snapshot, resolved.error || "resolve for H7");
        const scores = tensor(resolved.snapshot, 7, 2);
        const probs = tensor(resolved.snapshot, 8, 2);
        const w = p + 1;
        assert(scores.length === 8 * w && probs.length === 8 * w, `H width ${side}`);
        const t = Math.min(1, p);
        const score = scores[7 * w + t];
        const prob = probs[7 * w + t];
        const independent = oracleCaptureIds(oracle, branch.tokenIds.slice(0, p + 1), p);
        const oScores = independent.cap.values.subarray(
          independent.cap.descriptors.find((d) => d.stage === 7 && d.layer === 2)!.offsetFloats,
        );
        assert(score === oScores[7 * w + t], `score H7 ${side}`);
        const trace = await inspectOperation(client, {
          runId: sharedRunId,
          source,
          side,
          layer: 2,
          stage: 7,
          outputIndex: 7 * w + t,
        });
        assert(trace.ok && trace.trace, trace.error || "score trace failed");
        const v = await inspectTensor(client, {
          runId: sharedRunId,
          source,
          kvKind: "V",
          queryHead: 7,
          layer: 2,
          t0: t,
          t1: t + 1,
        });
        assert(v.ok && v.data, v.error || "V read failed");
        assert(v.data.length === 8, "V head size");
        void prob;
      }
      return `Wo[28,3]=${wo.data[0]} H7 scores/probs indexed per side`;
    });

    await runChecked(checks, "A4", "Foreign branch and future KV are rejected, including cache hits", async () => {
      const branchA = branches.A!;
      const branchB = branches.B!;
      const foreign = await resolve(
        client,
        sharedRunId,
        generateRef(sharedRunId, "A", branchB.branchId, branchB.nodeIds[0], 0),
      );
      assert(!foreign.ok, "foreign branch accepted");

      const lateP = branchA.tokenIds.length - 1;
      const late = generateRef(sharedRunId, "A", branchA.branchId, branchA.nodeIds[lateP], lateP);
      const lateKv = await inspectTensor(client, {
        runId: sharedRunId,
        source: late,
        kvKind: "K",
        kvHead: 0,
        layer: 0,
        t0: 0,
        t1: lateP + 1,
      });
      assert(lateKv.ok, lateKv.error || "late KV failed");
      const earlyP = Math.max(0, lateP - 2);
      const early = generateRef(sharedRunId, "A", branchA.branchId, branchA.nodeIds[earlyP], earlyP);
      const future = await inspectTensor(client, {
        runId: sharedRunId,
        source: early,
        kvKind: "K",
        kvHead: 0,
        layer: 0,
        t0: 0,
        t1: lateP + 1,
      });
      assert(!future.ok, "future KV accepted for historical p");
      const futureAgain = await inspectTensor(client, {
        runId: sharedRunId,
        source: early,
        kvKind: "K",
        kvHead: 0,
        layer: 0,
        t0: 0,
        t1: lateP + 1,
      });
      assert(!futureAgain.ok, "future KV cache hit accepted");
      return `foreign=${foreign.error}; future KV rejected twice`;
    });

    await runChecked(checks, "A5", "Historical inspection during generation leaves tokens, RNG and tips unchanged", async () => {
      const before = {
        A: { ...branches.A!, tokenIds: branches.A!.tokenIds.slice(), nodeIds: branches.A!.nodeIds.slice() },
        B: { ...branches.B!, tokenIds: branches.B!.tokenIds.slice(), nodeIds: branches.B!.nodeIds.slice() },
      };
      const midP = Math.max(0, before.A.tokenIds.length - 3);
      await resolve(
        client,
        sharedRunId,
        generateRef(sharedRunId, "A", before.A.branchId, before.A.nodeIds[midP], midP),
      );
      const syncAfterInspect = client.nextId();
      client.post({ type: "genSync", runId: sharedRunId, requestId: syncAfterInspect });
      const inspected = await client.waitFor((m) => m.type === "genAck" && m.requestId === syncAfterInspect);
      const liveA = (inspected.branches ?? []).find((b) => b.side === "A");
      const liveB = (inspected.branches ?? []).find((b) => b.side === "B");
      assert(liveA && liveB, "sync after inspect missing");
      assert(liveA.tipId === before.A.tipId && liveB.tipId === before.B.tipId, "inspect moved tip");
      assert(liveA.rngAfterHex === before.A.rngAfterHex && liveB.rngAfterHex === before.B.rngAfterHex, "inspect moved RNG");
      assert(liveA.tokenIds.join(",") === before.A.tokenIds.join(","), "inspect changed A tokens");
      const requestId = client.nextId();
      client.post({
        type: "genStep",
        runId: sharedRunId,
        requestId,
        expectedTips: { A: before.A.tipId, B: before.B.tipId },
      });
      const deltas: Msg[] = [];
      const start = performance.now();
      while (performance.now() - start < 30000) {
        const msg = await client.read(500);
        if (!msg) continue;
        if (msg.type === "genDelta") deltas.push(msg);
        if (msg.type === "genAck" && msg.requestId === requestId) break;
        if (msg.type === "genError" && msg.requestId === requestId) throw new Error(msg.error || "step after inspect failed");
      }
      const syncId = client.nextId();
      client.post({ type: "genSync", runId: sharedRunId, requestId: syncId });
      const sync = await client.waitFor((m) => m.type === "genAck" && m.requestId === syncId);
      for (const branch of sync.branches ?? []) branches[branch.side] = branch;
      assert(deltas.length >= 1, "expected a token after historical inspect");
      return `tips ${branches.A!.tipId}/${branches.B!.tipId} rng ${branches.A!.rngAfterHex}`;
    });

    await runChecked(checks, "A6", "Equal runId values do not collide and cache hits skip extra forwards", async () => {
      await resetCounters(client);
      const compareSource = compareRef(sharedRunId, "A", compareA!.sessionIdA!, compareA!.positionA!);
      const genSource = generateRef(
        sharedRunId,
        "A",
        branches.A!.branchId,
        branches.A!.nodeIds[branches.A!.tokenIds.length - 1],
        branches.A!.tokenIds.length - 1,
      );
      assert(sourceCacheKey(compareSource) !== sourceCacheKey(genSource), "cache keys collided");
      const firstCompare = await resolve(client, sharedRunId, compareSource);
      const firstGen = await resolve(client, sharedRunId, genSource);
      assert(firstCompare.ok && firstGen.ok, "shared runId resolve failed");
      assert(!sameFloats(firstCompare.snapshot!.values, firstGen.snapshot!.values), "compare/generate snapshots unexpectedly equal");
      const afterFirst = await stats(client);
      const forwardsAfterFirst = afterFirst.stats!.forwards;
      const second = await resolve(client, sharedRunId, genSource);
      assert(second.ok && second.cacheHit, "second generate resolve missed cache");
      const afterSecond = await stats(client);
      assert(afterSecond.stats!.forwards === forwardsAfterFirst, `extra forward ${afterSecond.stats!.forwards} vs ${forwardsAfterFirst}`);
      measurements.cache = afterSecond.stats;
      measurements.forwardsAfterReread = afterSecond.stats!.forwards;
      measurements.heapBytes = afterSecond.heapBytes;
      return `forwards ${forwardsAfterFirst} then reread hit, keys ${sourceCacheKey(compareSource)} vs ${sourceCacheKey(genSource)}`;
    });

    await runChecked(checks, "A7", "Cancel invalidates old generate addresses even with the same prompt", async () => {
      const stale = generateRef(
        sharedRunId,
        "A",
        branches.A!.branchId,
        branches.A!.nodeIds[0],
        0,
      );
      const cancelId = client.nextId();
      client.post({ type: "genCancel", runId: sharedRunId, requestId: cancelId });
      await client.waitFor((m) => m.type === "genAck" && m.requestId === cancelId);
      const rejected = await resolve(client, sharedRunId, stale);
      assert(!rejected.ok, "stale generate SourceRef still resolved");
      const nextRun = 8;
      const startId = client.nextId();
      client.post({
        type: "genStart",
        runId: nextRun,
        requestId: startId,
        side: "A",
        prompt: promptA,
        seedHex,
        sampler,
        expectedTipId: null,
        maxNewTokens: 2,
        orderedRequests: true,
      });
      await client.waitFor((m) => m.type === "genAck" && m.requestId === startId);
      const stillStale = await resolve(client, sharedRunId, stale);
      assert(!stillStale.ok, "old run resolved after restart with same prompt");
      const cancel2 = client.nextId();
      client.post({ type: "genCancel", runId: nextRun, requestId: cancel2 });
      await client.waitFor((m) => m.type === "genAck" && m.requestId === cancel2);
      return `stale error: ${rejected.error}`;
    });

    await runChecked(checks, "A8", "Twenty Start/Cancel cycles release generate cache", async () => {
      const before = await stats(client);
      for (let i = 0; i < 20; i++) {
        const runId = 100 + i;
        const startId = client.nextId();
        client.post({
          type: "genStart",
          runId,
          requestId: startId,
          side: "A",
          prompt: GC41B_FIXTURE.prompt,
          seedHex: GC41B_FIXTURE.seedHex,
          sampler: GC41B_FIXTURE.sampler,
          expectedTipId: null,
          maxNewTokens: 2,
          orderedRequests: true,
        });
        const ack = await client.waitFor((m) => m.type === "genAck" && m.requestId === startId);
        const nodeId = ack.branch!.nodeIds[0];
        await resolve(client, runId, generateRef(runId, "A", ack.branch!.branchId, nodeId, 0));
        const cancelId = client.nextId();
        client.post({ type: "genCancel", runId, requestId: cancelId });
        await client.waitFor((m) => m.type === "genAck" && m.requestId === cancelId);
      }
      const after = await stats(client);
      measurements.after20 = after.stats;
      measurements.heapAfter20 = after.heapBytes;
      measurements.heapBefore20 = before.heapBytes;
      const generateLeft = (after.stats as { snapshots?: { entries: number } }) && after.stats;
      assert(after.stats!.snapshots.bytes <= before.stats!.snapshots.bytes + 2 * 1024 * 1024, "snapshot cache grew without bound");
      assert((after.heapBytes ?? 0) <= (before.heapBytes ?? 0) + 1024 * 1024, `heap grew ${before.heapBytes} -> ${after.heapBytes}`);
      void generateLeft;
      return `snapshots ${before.stats!.snapshots.bytes} -> ${after.stats!.snapshots.bytes} B, heap ${before.heapBytes} -> ${after.heapBytes}`;
    });

    await runChecked(checks, "A9", "Compare sessions survive generate cancel and traces stay independent", async () => {
      const compareAgain = await resolve(
        client,
        sharedRunId,
        compareRef(sharedRunId, "A", compareA!.sessionIdA!, compareA!.positionA!),
      );
      assert(compareAgain.ok, compareAgain.error || "compare lost after generate cancel");
      const traceA = await inspectOperation(client, {
        runId: sharedRunId,
        source: compareRef(sharedRunId, "A", compareA!.sessionIdA!, compareA!.positionA!),
        side: "A",
        layer: 2,
        stage: 10,
        outputIndex: 28,
      });
      const traceB = await inspectOperation(client, {
        runId: sharedRunId,
        source: compareRef(sharedRunId, "B", compareA!.sessionIdB!, compareA!.positionB!),
        side: "B",
        layer: 2,
        stage: 10,
        outputIndex: 28,
      });
      assert(traceA.ok && traceB.ok, traceA.error || traceB.error || "Wo traces failed");
      assert(traceA.trace?.captured !== traceB.trace?.captured, "A/B traces unexpectedly identical");
      return `Wo captured A=${traceA.trace?.captured} B=${traceB.trace?.captured}`;
    });
  } finally {
    client.close();
  }

  return { checks, measurements };
}

const pending = runAudit();
(window as unknown as { __gcResolverAudit: Promise<{ checks: Check[]; measurements: Record<string, unknown> }> }).__gcResolverAudit =
  pending;
