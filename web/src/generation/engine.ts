import type { GenEngine, GenCapture, GenTensorDesc } from "./engineTypes.ts";

export type { GenCapture, GenEngine, GenTensorDesc } from "./engineTypes.ts";

type EmbindVec<T> = { size: () => number; get: (i: number) => T; delete?: () => void };

function releaseEmbind(value: unknown): void {
  if (value && typeof (value as EmbindVec<unknown>).delete === "function") {
    (value as EmbindVec<unknown>).delete!();
  }
}

type WasmGenModule = {
  HEAPU8: Uint8Array;
  VectorInt: new () => { push_back: (n: number) => void; delete: () => void };
  openSessionIds: (ids: { push_back: (n: number) => void }) => {
    sessionId: number;
    ids: unknown;
    schemaVersion: number;
    nTokens: number;
    error: string;
  };
  closeSession: (sessionId: number) => void;
  sessionPropose: (sessionId: number, tokenId: number) => { ok: number; mutated: number; error: string };
  sessionCommit: (sessionId: number, tokenId: number) => { ok: number; mutated: number; error: string };
  sessionAbort: (sessionId: number) => void;
  sessionUncommit: (sessionId: number) => { ok: number; error: string };
  sessionEndLogits: (sessionId: number) => { values: unknown; error: string };
  sessionView: (sessionId: number) => {
    nTokens: number;
    kvCapacity: number;
    pending: number;
    vocabSize: number;
    ids: unknown;
    error: string;
  };
  sessionKvHash: (sessionId: number) => { hash: number; bytes: number; error: string };
  capturePosition: (sessionId: number, position: number) => {
    position: number;
    schemaVersion: number;
    floatCount: number;
    values: unknown;
    descriptors: unknown;
    error: string;
  };
};

function copyNumbers(value: unknown): number[] {
  if (typeof value === "string") {
    return value
      .split(",")
      .map((part) => Number(part.trim()))
      .filter((n) => Number.isFinite(n));
  }
  if (Array.isArray(value)) return value.map((n) => Number(n));
  if (value && typeof (value as EmbindVec<number>).size === "function") {
    const vec = value as EmbindVec<number>;
    const out: number[] = [];
    for (let i = 0; i < vec.size(); i++) out.push(Number(vec.get(i)));
    return out;
  }
  if (value && typeof (value as ArrayLike<number>).length === "number") {
    return Array.from(value as ArrayLike<number>, (n) => Number(n));
  }
  return [];
}

function copyFloats(value: unknown): Float32Array {
  const nums = copyNumbers(value);
  const out = new Float32Array(nums.length);
  for (let i = 0; i < nums.length; i++) out[i] = nums[i];
  return out;
}

function copyDescriptors(value: unknown): GenTensorDesc[] {
  const items: unknown[] = [];
  if (Array.isArray(value)) {
    items.push(...value);
  } else if (value && typeof (value as EmbindVec<unknown>).size === "function") {
    const vec = value as EmbindVec<unknown>;
    for (let i = 0; i < vec.size(); i++) items.push(vec.get(i));
  }
  return items.map((item) => {
    const row = item as GenTensorDesc;
    return {
      stage: Number(row.stage),
      layer: Number(row.layer),
      head: Number(row.head),
      offsetFloats: Number(row.offsetFloats),
      rows: Number(row.rows),
      cols: Number(row.cols),
      rank: Number(row.rank),
    };
  });
}

export interface WasmGenEngine extends GenEngine {
  sessionId(): number | null;
  kvBytes(): number;
}

/**
 * One generation session. It is not stored in the worker's heldSessionA / heldSessionB.
 * Logits and captures returned here are copies, never views of the WASM heap.
 */
export function createWasmGenEngine(mod: WasmGenModule): WasmGenEngine {
  let sessionId: number | null = null;
  let limit = 0;

  function requireId(): number {
    if (sessionId == null) throw new Error("session not primed");
    return sessionId;
  }

  return {
    get limit() {
      return limit;
    },
    sessionId: () => sessionId,
    prime(tokenIds: readonly number[]) {
      if (sessionId != null) return { ok: false, error: "session already primed" };
      const vec = new mod.VectorInt();
      try {
        for (const id of tokenIds) vec.push_back(id | 0);
        const raw = mod.openSessionIds(vec);
        if (raw.error) return { ok: false, error: raw.error };
        sessionId = raw.sessionId;
        releaseEmbind(raw.ids);
        const view = mod.sessionView(sessionId);
        try {
          if (view.error) {
            mod.closeSession(sessionId);
            sessionId = null;
            return { ok: false, error: view.error };
          }
          limit = view.kvCapacity;
          return { ok: true };
        } finally {
          releaseEmbind(view.ids);
        }
      } finally {
        vec.delete();
      }
    },
    nTokens() {
      if (sessionId == null) return 0;
      const view = mod.sessionView(sessionId);
      try {
        if (view.error) throw new Error(view.error);
        return view.nTokens;
      } finally {
        releaseEmbind(view.ids);
      }
    },
    tokenIds() {
      if (sessionId == null) return [];
      const view = mod.sessionView(sessionId);
      try {
        if (view.error) throw new Error(view.error);
        return copyNumbers(view.ids);
      } finally {
        releaseEmbind(view.ids);
      }
    },
    kvHash() {
      const raw = mod.sessionKvHash(requireId());
      if (raw.error) throw new Error(raw.error);
      return raw.hash;
    },
    kvBytes() {
      const raw = mod.sessionKvHash(requireId());
      if (raw.error) throw new Error(raw.error);
      return raw.bytes;
    },
    endLogits() {
      const raw = mod.sessionEndLogits(requireId());
      try {
        if (raw.error) throw new Error(raw.error);
        return copyFloats(raw.values);
      } finally {
        releaseEmbind(raw.values);
      }
    },
    propose(tokenId: number) {
      const raw = mod.sessionPropose(requireId(), tokenId | 0);
      if (!raw.ok) return { ok: false, error: raw.error || "propose failed" };
      return { ok: true };
    },
    commit(tokenId: number) {
      const raw = mod.sessionCommit(requireId(), tokenId | 0);
      if (!raw.ok) return { ok: false, mutated: raw.mutated === 1, error: raw.error || "commit failed" };
      return { ok: true };
    },
    abort() {
      if (sessionId == null) return;
      mod.sessionAbort(sessionId);
    },
    uncommit() {
      const raw = mod.sessionUncommit(requireId());
      if (!raw.ok) return { ok: false, error: raw.error || "uncommit failed" };
      return { ok: true };
    },
    capture(position: number): GenCapture {
      const raw = mod.capturePosition(requireId(), position | 0);
      try {
        if (raw.error) throw new Error(raw.error);
        const values = copyFloats(raw.values);
        return {
          position: raw.position,
          schemaVersion: raw.schemaVersion,
          floatCount: raw.floatCount,
          values,
          descriptors: copyDescriptors(raw.descriptors),
        };
      } finally {
        releaseEmbind(raw.values);
        releaseEmbind(raw.descriptors);
      }
    },
    close() {
      if (sessionId == null) return;
      mod.closeSession(sessionId);
      sessionId = null;
      limit = 0;
    },
  };
}
