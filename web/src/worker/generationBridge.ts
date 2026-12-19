import { putCachedSourceSnapshot } from "../inspection/cache.ts";
import { snapshotFromGenCapture } from "../inspection/snapshotAdapter.ts";
import { sourceCacheKey } from "../inspection/sourceRef.ts";
import { createWasmGenEngine } from "../generation/engine.ts";
import { addPromptBranch, createHistory } from "../generation/history.ts";
import { GenRuntime, type GenTransportCommand } from "../generation/genRuntime.ts";
import { rngFromHex } from "../generation/rng.ts";
import type { Side, TokenHistory } from "../generation/types.ts";
import type {
  GenAckMessage,
  GenCancelRequest,
  GenDeltaMessage,
  GenErrorMessage,
  GenPauseRequest,
  GenPlayRequest,
  GenPreviewMessage,
  GenSeekRequest,
  GenSyncRequest,
  GenStartRequest,
  GenStepRequest,
  WorkerOut,
} from "./types.ts";

const GEN_IDENTITY: TokenHistory["identity"] = {
  modelDigest: "stories260K",
  tokenizerDigest: "tok512",
  engineVersion: "gc4.1",
  numericMode: "fp32-wasm",
  eosTokenId: 1,
  maxPositions: 512,
};

export type GenBridgeMod = Parameters<typeof createWasmGenEngine>[0] & {
  openSession: (text: string) => { sessionId: number; ids: unknown; error: string };
  closeSession: (sessionId: number) => void;
};

export type GenBridgeHost = {
  mod: GenBridgeMod;
  post(out: WorkerOut): void;
  yieldToEventLoop(): Promise<void>;
  isSensitivityActive(): boolean;
  normalizeIds(ids: unknown): number[];
};

function branchFor(side: Side): string {
  return side === "A" ? "bA" : "bB";
}

function toTransport(
  msg:
    | GenStartRequest
    | GenPlayRequest
    | GenPauseRequest
    | GenStepRequest
    | GenSeekRequest
    | GenSyncRequest
    | GenCancelRequest,
): GenTransportCommand {
  return msg as GenTransportCommand;
}

export type GenerationBridge = {
  runtime: GenRuntime;
  dispatch(
    msg:
      | GenStartRequest
      | GenPlayRequest
      | GenPauseRequest
      | GenStepRequest
      | GenSeekRequest
      | GenSyncRequest
      | GenCancelRequest,
  ): Promise<void>;
};

export function createGenerationBridge(host: GenBridgeHost): GenerationBridge {
  const runtime = new GenRuntime({
    yieldToEventLoop: () => host.yieldToEventLoop(),
    isSensitivityActive: () => host.isSensitivityActive(),
    identity: GEN_IDENTITY,
    eosTokenId: GEN_IDENTITY.eosTokenId,
    maxPositions: GEN_IDENTITY.maxPositions,
    decodeToken: (prev, id) => {
      const decode = (host.mod as { decodeToken?: (prev: number, id: number) => string }).decodeToken;
      return decode ? decode(prev, id) : String(id);
    },
    post(msg) {
      if (msg.type === "genPreview" && msg.ok && msg.capture && runtime.activeRunId === msg.runId) {
        const resolved = runtime.resolveInspectionTarget(msg.runId, msg.side, msg.branchId, msg.nodeId, msg.capture.position);
        if (resolved.ok) {
          const snap = snapshotFromGenCapture(resolved.sessionId, msg.capture, 0);
          if (!("error" in snap)) {
            putCachedSourceSnapshot(
              sourceCacheKey({
                kind: "generate",
                model: "stories260K",
                schemaVersion: 2,
                runId: msg.runId,
                side: msg.side,
                branchId: msg.branchId,
                nodeId: msg.nodeId,
                p: resolved.position,
              }),
              snap,
            );
          }
        }
      }
      host.post(msg as GenAckMessage | GenDeltaMessage | GenPreviewMessage | GenErrorMessage);
    },
    tokenizePrompt(text) {
      const raw = host.mod.openSession(text);
      if (raw.error) return { ok: false, error: raw.error };
      const tokenIds = host.normalizeIds(raw.ids);
      host.mod.closeSession(raw.sessionId);
      if (tokenIds.length > GEN_IDENTITY.maxPositions) {
        return { ok: false, error: `prompt length ${tokenIds.length} exceeds limit ${GEN_IDENTITY.maxPositions}` };
      }
      if (tokenIds.length < 1) return { ok: false, error: "prompt must contain at least one token" };
      return { ok: true, tokenIds };
    },
    startSide(side, promptTokenIds, seedHex, sampler, baseHistory) {
      const engine = createWasmGenEngine(host.mod);
      const primed = engine.prime(promptTokenIds);
      if (!primed.ok) {
        engine.close();
        return { ok: false, error: primed.error };
      }
      const base = baseHistory ?? createHistory(GEN_IDENTITY);
      const added = addPromptBranch(base, side, branchFor(side), promptTokenIds, seedHex);
      if (!added.ok) {
        engine.close();
        return { ok: false, error: added.error };
      }
      return {
        ok: true,
        history: added.history,
        runtime: {
          branchId: branchFor(side),
          engine,
          rng: rngFromHex(seedHex),
          sampler: Object.freeze({ ...sampler }),
        },
      };
    },
  });

  async function dispatch(
    msg:
      | GenStartRequest
      | GenPlayRequest
      | GenPauseRequest
      | GenStepRequest
      | GenSeekRequest
      | GenSyncRequest
      | GenCancelRequest,
  ): Promise<void> {
    await runtime.handle(toTransport(msg));
  }

  return { runtime, dispatch };
}

export function isGenCommand(type: string): boolean {
  return (
    type === "genStart" ||
    type === "genPlay" ||
    type === "genPause" ||
    type === "genStep" ||
    type === "genSeek" ||
    type === "genCancel" ||
    type === "genSync"
  );
}