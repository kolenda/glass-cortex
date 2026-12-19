export type Side = "A" | "B";

export interface SamplerConfig {
  readonly temperature: number;
  readonly topK: number;
  readonly topP: number;
  readonly vocabSize: number;
}

export type ChoiceSource = "prompt" | "greedy" | "sample";

export interface RunIdentity {
  readonly modelDigest: string;
  readonly tokenizerDigest: string;
  readonly engineVersion: string;
  readonly numericMode: "fp32-wasm";
  readonly eosTokenId: number;
  readonly maxPositions: number;
}

export interface HistoryNode {
  readonly id: string;
  readonly parentId: string | null;
  readonly position: number;
  readonly tokenId: number;
  readonly source: ChoiceSource;
  readonly samplerVersion: number | null;
  readonly samplerConfig: Readonly<SamplerConfig> | null;
  readonly rngAfterHex: string;
  readonly interventionRef: null;
}

export type TerminationReason = "eos" | "limit" | "cancel";

export interface Termination {
  readonly reason: TerminationReason;
  readonly separatorTokenId: number;
  readonly rngAfterHex: string;
  readonly atNodeId: string;
}

export interface Branch {
  readonly id: string;
  readonly side: Side;
  readonly promptLength: number;
  readonly tipId: string;
  readonly termination: Termination | null;
}

export interface TokenHistory {
  readonly identity: RunIdentity;
  readonly nodes: ReadonlyMap<string, HistoryNode>;
  readonly branches: ReadonlyMap<string, Branch>;
  readonly children: ReadonlyMap<string, readonly string[]>;
  readonly nextNodeId: number;
}

export interface AppendChoiceInput {
  readonly tokenId: number;
  readonly source: "greedy" | "sample";
  readonly rngAfterHex: string;
  readonly samplerVersion: number;
  readonly samplerConfig: SamplerConfig;
}