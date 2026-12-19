export interface GenTensorDesc {
  stage: number;
  layer: number;
  head: number;
  offsetFloats: number;
  rows: number;
  cols: number;
  rank: number;
}

export interface GenCapture {
  position: number;
  schemaVersion: number;
  floatCount: number;
  values: Float32Array;
  descriptors: GenTensorDesc[];
}

export interface GenEngine {
  readonly limit: number;
  prime(tokenIds: readonly number[]): { ok: true } | { ok: false; error: string };
  nTokens(): number;
  tokenIds(): number[];
  kvHash(): number;
  endLogits(): Float32Array;
  propose(tokenId: number): { ok: true } | { ok: false; error: string };
  commit(tokenId: number): { ok: true } | { ok: false; mutated: boolean; error: string };
  abort(): void;
  uncommit(): { ok: true } | { ok: false; error: string };
  capture(position: number): GenCapture;
  close(): void;
  sessionId?(): number | null;
}
