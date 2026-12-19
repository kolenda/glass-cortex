import type { SamplerConfig } from "./types.ts";

/** Frozen after one WASM check. Generated ids must not include EOS (1). */
export const GC41B_FIXTURE: {
  prompt: string;
  seedHex: string;
  sampler: SamplerConfig;
  eosTokenId: number;
  generatedTokenIds: readonly number[];
} = {
  prompt: "Once upon a time there was a little dog.",
  seedHex: "0000000000000001",
  sampler: {
    temperature: 1,
    topK: 0,
    topP: 0.9,
    vocabSize: 512,
  },
  eosTokenId: 1,
  generatedTokenIds: [
    291, 400, 428, 286, 399, 278, 412, 451, 422, 426, 291, 400, 428, 401, 396, 267, 337, 335, 345,
    268, 388, 426, 346, 263, 389, 349, 295, 413, 267, 337, 335, 345,
  ],
};
