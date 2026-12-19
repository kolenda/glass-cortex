import type { GenEngine } from "./engineTypes.ts";
import { appendChoice } from "./history.ts";
import { rngToHex } from "./rng.ts";
import { sampleToken } from "./sampler.ts";
import type { SamplerConfig, TokenHistory } from "./types.ts";
import type { RngState } from "./rng.ts";

export interface StepSideInput {
  engine: GenEngine;
  history: TokenHistory;
  branchId: string;
  rng: RngState;
  sampler: SamplerConfig;
  expectedTipId: string;
  eosTokenId: number;
  maxPositions: number;
  aborted: () => boolean;
}

export type StepSideResult =
  | {
      ok: true;
      kind: "token" | "eos";
      history: TokenHistory;
      rng: RngState;
      tokenId: number;
    }
  | {
      ok: true;
      kind: "limit" | "aborted";
      history: TokenHistory;
      rng: RngState;
    }
  | {
      ok: false;
      history: TokenHistory;
      rng: RngState;
      error: string;
    };

interface EngineSnap {
  nTokens: number;
  ids: number[];
  kvHash: number;
  logits: Float32Array;
}

function snapshot(engine: GenEngine): EngineSnap {
  return {
    nTokens: engine.nTokens(),
    ids: engine.tokenIds().slice(),
    kvHash: engine.kvHash(),
    logits: new Float32Array(engine.endLogits()),
  };
}

function sameIds(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function sameFloats(a: Float32Array, b: Float32Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function snapDiff(engine: GenEngine, snap: EngineSnap): string | null {
  if (engine.nTokens() !== snap.nTokens) return `n_tokens ${engine.nTokens()} != ${snap.nTokens}`;
  const ids = engine.tokenIds();
  if (!sameIds(ids, snap.ids)) return "token ids";
  if (engine.kvHash() !== snap.kvHash) return "kv prefix";
  if (!sameFloats(engine.endLogits(), snap.logits)) return "end_logits";
  return null;
}

/**
 * Roll back only a token this attempt published.
 * A commit that failed before n_tokens grew must not call uncommit: that would drop the previous valid token.
 */
function rollbackIfPublished(engine: GenEngine, snap: EngineSnap, mutated: boolean): { error?: string } {
  const n = engine.nTokens();
  if (n === snap.nTokens + 1) {
    const undone = engine.uncommit();
    if (!undone.ok) return { error: `uncommit failed: ${undone.error}` };
    if (engine.nTokens() !== snap.nTokens) return { error: "uncommit did not restore n_tokens" };
    return {};
  }
  if (n !== snap.nTokens) {
    return { error: `n_tokens ${n} != ${snap.nTokens}; uncommit skipped` };
  }
  engine.abort();
  if (mutated) return { error: "commit reported mutation without a new token; uncommit skipped" };
  return {};
}

export function stepSide(input: StepSideInput): StepSideResult {
  const { engine, history, branchId, rng, sampler, expectedTipId, eosTokenId, maxPositions, aborted } = input;
  if (engine.nTokens() < 1) {
    return { ok: false, history, rng, error: "session not primed" };
  }
  const limit = Math.min(maxPositions, engine.limit);
  if (engine.nTokens() >= limit) {
    return { ok: true, kind: "limit", history, rng };
  }
  if (aborted()) {
    return { ok: true, kind: "aborted", history, rng };
  }

  let sampled;
  try {
    const logits = new Float32Array(engine.endLogits());
    sampled = sampleToken(logits, rng, sampler);
  } catch (err) {
    return { ok: false, history, rng, error: err instanceof Error ? err.message : String(err) };
  }
  if (aborted()) {
    return { ok: true, kind: "aborted", history, rng };
  }

  const choice = {
    tokenId: sampled.tokenId,
    source: sampled.source,
    rngAfterHex: rngToHex(sampled.rngAfter),
    samplerVersion: sampled.samplerVersion,
    samplerConfig: sampled.samplerConfig,
  };

  if (sampled.tokenId === eosTokenId) {
    const snap = snapshot(engine);
    const appended = appendChoice(history, branchId, choice, expectedTipId, eosTokenId);
    if (!appended.ok) return { ok: false, history, rng, error: appended.error };
    const diff = snapDiff(engine, snap);
    if (diff) return { ok: false, history, rng, error: `eos changed engine: ${diff}` };
    return {
      ok: true,
      kind: "eos",
      history: appended.history,
      rng: sampled.rngAfter,
      tokenId: sampled.tokenId,
    };
  }

  const appended = appendChoice(history, branchId, choice, expectedTipId, eosTokenId);
  if (!appended.ok) return { ok: false, history, rng, error: appended.error };

  const snap = snapshot(engine);
  const proposed = engine.propose(sampled.tokenId);
  if (!proposed.ok) {
    engine.abort();
    const diff = snapDiff(engine, snap);
    if (diff) {
      return { ok: false, history, rng, error: `propose failed and state diverged (${diff}): ${proposed.error}` };
    }
    return { ok: false, history, rng, error: proposed.error };
  }

  const committed = engine.commit(sampled.tokenId);
  if (!committed.ok) {
    const rolled = rollbackIfPublished(engine, snap, committed.mutated);
    if (rolled.error) return { ok: false, history, rng, error: `${committed.error}; ${rolled.error}` };
    const diff = snapDiff(engine, snap);
    if (diff) return { ok: false, history, rng, error: `commit rollback diverged (${diff}): ${committed.error}` };
    return { ok: false, history, rng, error: committed.error };
  }

  if (engine.nTokens() !== snap.nTokens + 1) {
    const rolled = rollbackIfPublished(engine, snap, false);
    const extra = rolled.error ? `; ${rolled.error}` : "";
    return { ok: false, history, rng, error: `commit did not publish one token${extra}` };
  }
  const ids = engine.tokenIds();
  if (ids.length !== snap.nTokens + 1 || ids[ids.length - 1] !== sampled.tokenId) {
    rollbackIfPublished(engine, snap, true);
    return { ok: false, history, rng, error: "commit published an unexpected token" };
  }

  return {
    ok: true,
    kind: "token",
    history: appended.history,
    rng: sampled.rngAfter,
    tokenId: sampled.tokenId,
  };
}
