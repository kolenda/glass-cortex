/** Semantic operation registry (shared by scene, inspector, trace). */

import {
  GC_STAGE_ATTENTION_PROBS,
  GC_STAGE_ATTENTION_SCORES,
  GC_STAGE_ATTN_PROJECTION,
  GC_STAGE_ATTN_RMSNORM,
  GC_STAGE_BLOCK_INPUT,
  GC_STAGE_BLOCK_OUTPUT,
  GC_STAGE_DOWN,
  GC_STAGE_FFN_RMSNORM,
  GC_STAGE_FINAL_RMSNORM,
  GC_STAGE_GATE,
  GC_STAGE_HEAD_OUTPUTS,
  GC_STAGE_K_POST_ROPE,
  GC_STAGE_K_PRE_ROPE,
  GC_STAGE_LOGITS,
  GC_STAGE_Q_POST_ROPE,
  GC_STAGE_Q_PRE_ROPE,
  GC_STAGE_RESIDUAL_AFTER_ATTN,
  GC_STAGE_SWIGLU,
  GC_STAGE_UP,
  GC_STAGE_VALUE,
} from "./stages";
import {
  GC_WEIGHT_RMS_ATT,
  GC_WEIGHT_RMS_FINAL,
  GC_WEIGHT_RMS_FFN,
  GC_WEIGHT_TOKEN_EMBED,
  GC_WEIGHT_W1,
  GC_WEIGHT_W2,
  GC_WEIGHT_W3,
  GC_WEIGHT_WK,
  GC_WEIGHT_WO,
  GC_WEIGHT_WQ,
  GC_WEIGHT_WV,
} from "./types";

export type OpKind =
  | "gather"
  | "linear"
  | "rmsnorm"
  | "rotatePair"
  | "dotScaled"
  | "softmax"
  | "weightedSum"
  | "reshape"
  | "add"
  | "silu"
  | "multiply"
  | "rank"
  | "alias";

export type OpPort = { name: string; tensorKey: string };

export type OpSpec = {
  id: string;
  ownerNodeId: string;
  kind: OpKind;
  stage: number;
  layer: number;
  inputs: OpPort[];
  outputs: OpPort[];
  weightId?: number;
  inputStage?: number;
};

const D = 64;
const F = 172;
const H = 8;
const HKV = 4;
const HEAD = 8;

export const MODEL_DIMS = { D, F, H, HKV, HEAD };

export function blockOpId(layer: number, stage: number): string {
  return `block/${layer}/s${stage}`;
}

export function buildOperationGraph(): OpSpec[] {
  const ops: OpSpec[] = [];
  const add = (o: OpSpec) => ops.push(o);

  add({
    id: "embed/gather",
    ownerNodeId: "embedding/table",
    kind: "gather",
    stage: GC_STAGE_BLOCK_INPUT,
    layer: 0,
    inputs: [{ name: "token_id", tensorKey: "sessionIds" }],
    outputs: [{ name: "x", tensorKey: "activation:0:0" }],
    weightId: GC_WEIGHT_TOKEN_EMBED,
  });

  for (let L = 0; L < 5; L++) {
    const nid = (s: number) => `block/${L}/${s}`;
    add({
      id: blockOpId(L, GC_STAGE_BLOCK_INPUT),
      ownerNodeId: nid(GC_STAGE_BLOCK_INPUT),
      kind: L === 0 ? "alias" : "alias",
      stage: GC_STAGE_BLOCK_INPUT,
      layer: L,
      inputs: L === 0 ? [{ name: "embed", tensorKey: "embed" }] : [{ name: "prev", tensorKey: `activation:${L - 1}:17` }],
      outputs: [{ name: "x", tensorKey: `activation:${L}:0` }],
    });
    add({
      id: blockOpId(L, GC_STAGE_ATTN_RMSNORM),
      ownerNodeId: nid(GC_STAGE_ATTN_RMSNORM),
      kind: "rmsnorm",
      stage: GC_STAGE_ATTN_RMSNORM,
      layer: L,
      inputs: [{ name: "x", tensorKey: `activation:${L}:0` }],
      outputs: [{ name: "y", tensorKey: `activation:${L}:1` }],
      weightId: GC_WEIGHT_RMS_ATT,
    });
    for (const [st, w, label] of [
      [GC_STAGE_Q_PRE_ROPE, GC_WEIGHT_WQ, "Q"],
      [GC_STAGE_K_PRE_ROPE, GC_WEIGHT_WK, "K"],
      [GC_STAGE_VALUE, GC_WEIGHT_WV, "V"],
    ] as const) {
      add({
        id: blockOpId(L, st),
        ownerNodeId: nid(st),
        kind: "linear",
        stage: st,
        layer: L,
        inputs: [{ name: "x", tensorKey: `activation:${L}:1` }],
        outputs: [{ name: label, tensorKey: `activation:${L}:${st}` }],
        weightId: w,
        inputStage: GC_STAGE_ATTN_RMSNORM,
      });
    }
    add({
      id: blockOpId(L, GC_STAGE_Q_POST_ROPE),
      ownerNodeId: nid(GC_STAGE_Q_POST_ROPE),
      kind: "rotatePair",
      stage: GC_STAGE_Q_POST_ROPE,
      layer: L,
      inputs: [{ name: "Q", tensorKey: `activation:${L}:2` }],
      outputs: [{ name: "Q_rope", tensorKey: `activation:${L}:5` }],
    });
    add({
      id: blockOpId(L, GC_STAGE_K_POST_ROPE),
      ownerNodeId: nid(GC_STAGE_K_POST_ROPE),
      kind: "rotatePair",
      stage: GC_STAGE_K_POST_ROPE,
      layer: L,
      inputs: [{ name: "K", tensorKey: `activation:${L}:3` }],
      outputs: [{ name: "K_hist", tensorKey: `kv:K` }],
    });
    add({
      id: blockOpId(L, GC_STAGE_ATTENTION_SCORES),
      ownerNodeId: nid(GC_STAGE_ATTENTION_SCORES),
      kind: "dotScaled",
      stage: GC_STAGE_ATTENTION_SCORES,
      layer: L,
      inputs: [
        { name: "Q", tensorKey: `activation:${L}:5` },
        { name: "K", tensorKey: `kv:K` },
      ],
      outputs: [{ name: "scores", tensorKey: `activation:${L}:7` }],
    });
    add({
      id: blockOpId(L, GC_STAGE_ATTENTION_PROBS),
      ownerNodeId: nid(GC_STAGE_ATTENTION_PROBS),
      kind: "softmax",
      stage: GC_STAGE_ATTENTION_PROBS,
      layer: L,
      inputs: [{ name: "scores", tensorKey: `activation:${L}:7` }],
      outputs: [{ name: "P", tensorKey: `activation:${L}:8` }],
    });
    add({
      id: blockOpId(L, GC_STAGE_HEAD_OUTPUTS),
      ownerNodeId: nid(GC_STAGE_HEAD_OUTPUTS),
      kind: "weightedSum",
      stage: GC_STAGE_HEAD_OUTPUTS,
      layer: L,
      inputs: [
        { name: "P", tensorKey: `activation:${L}:8` },
        { name: "V", tensorKey: `kv:V` },
      ],
      outputs: [{ name: "heads", tensorKey: `activation:${L}:9` }],
    });
    add({
      id: blockOpId(L, GC_STAGE_ATTN_PROJECTION),
      ownerNodeId: nid(GC_STAGE_ATTN_PROJECTION),
      kind: "linear",
      stage: GC_STAGE_ATTN_PROJECTION,
      layer: L,
      inputs: [{ name: "heads", tensorKey: `activation:${L}:9` }],
      outputs: [{ name: "Wo", tensorKey: `activation:${L}:10` }],
      weightId: GC_WEIGHT_WO,
    });
    add({
      id: blockOpId(L, GC_STAGE_RESIDUAL_AFTER_ATTN),
      ownerNodeId: nid(GC_STAGE_RESIDUAL_AFTER_ATTN),
      kind: "add",
      stage: GC_STAGE_RESIDUAL_AFTER_ATTN,
      layer: L,
      inputs: [
        { name: "x0", tensorKey: `activation:${L}:0` },
        { name: "attn", tensorKey: `activation:${L}:10` },
      ],
      outputs: [{ name: "y", tensorKey: `activation:${L}:11` }],
    });
    add({
      id: blockOpId(L, GC_STAGE_FFN_RMSNORM),
      ownerNodeId: nid(GC_STAGE_FFN_RMSNORM),
      kind: "rmsnorm",
      stage: GC_STAGE_FFN_RMSNORM,
      layer: L,
      inputs: [{ name: "x", tensorKey: `activation:${L}:11` }],
      outputs: [{ name: "y", tensorKey: `activation:${L}:12` }],
      weightId: GC_WEIGHT_RMS_FFN,
    });
    add({
      id: blockOpId(L, GC_STAGE_GATE),
      ownerNodeId: nid(GC_STAGE_GATE),
      kind: "linear",
      stage: GC_STAGE_GATE,
      layer: L,
      inputs: [{ name: "x", tensorKey: `activation:${L}:12` }],
      outputs: [{ name: "gate", tensorKey: `activation:${L}:13` }],
      weightId: GC_WEIGHT_W1,
    });
    add({
      id: blockOpId(L, GC_STAGE_UP),
      ownerNodeId: nid(GC_STAGE_UP),
      kind: "linear",
      stage: GC_STAGE_UP,
      layer: L,
      inputs: [{ name: "x", tensorKey: `activation:${L}:12` }],
      outputs: [{ name: "up", tensorKey: `activation:${L}:14` }],
      weightId: GC_WEIGHT_W3,
    });
    add({
      id: blockOpId(L, GC_STAGE_SWIGLU),
      ownerNodeId: nid(GC_STAGE_SWIGLU),
      kind: "multiply",
      stage: GC_STAGE_SWIGLU,
      layer: L,
      inputs: [
        { name: "silu", tensorKey: `activation:${L}:13:silu` },
        { name: "up", tensorKey: `activation:${L}:14` },
      ],
      outputs: [{ name: "hidden", tensorKey: `activation:${L}:15` }],
    });
    add({
      id: blockOpId(L, GC_STAGE_DOWN),
      ownerNodeId: nid(GC_STAGE_DOWN),
      kind: "linear",
      stage: GC_STAGE_DOWN,
      layer: L,
      inputs: [{ name: "hidden", tensorKey: `activation:${L}:15` }],
      outputs: [{ name: "down", tensorKey: `activation:${L}:16` }],
      weightId: GC_WEIGHT_W2,
    });
    add({
      id: blockOpId(L, GC_STAGE_BLOCK_OUTPUT),
      ownerNodeId: nid(GC_STAGE_BLOCK_OUTPUT),
      kind: "add",
      stage: GC_STAGE_BLOCK_OUTPUT,
      layer: L,
      inputs: [
        { name: "res", tensorKey: `activation:${L}:11` },
        { name: "ffn", tensorKey: `activation:${L}:16` },
      ],
      outputs: [{ name: "out", tensorKey: `activation:${L}:17` }],
    });
  }

  add({
    id: "output/final_rms",
    ownerNodeId: "output/final_rms",
    kind: "rmsnorm",
    stage: GC_STAGE_FINAL_RMSNORM,
    layer: -1,
    inputs: [{ name: "x", tensorKey: "activation:4:17" }],
    outputs: [{ name: "y", tensorKey: "activation:-1:18" }],
    weightId: GC_WEIGHT_RMS_FINAL,
  });
  add({
    id: "output/projection",
    ownerNodeId: "output/projection",
    kind: "linear",
    stage: GC_STAGE_LOGITS,
    layer: -1,
    inputs: [{ name: "x", tensorKey: "activation:-1:18" }],
    outputs: [{ name: "logits", tensorKey: "activation:-1:19" }],
    weightId: GC_WEIGHT_TOKEN_EMBED,
  });
  add({
    id: "output/softmax",
    ownerNodeId: "output/softmax",
    kind: "softmax",
    stage: 20,
    layer: -1,
    inputs: [{ name: "logits", tensorKey: "activation:-1:19" }],
    outputs: [{ name: "probs", tensorKey: "distribution" }],
  });
  add({
    id: "output/rank",
    ownerNodeId: "output/prediction",
    kind: "rank",
    stage: 21,
    layer: -1,
    inputs: [{ name: "probs", tensorKey: "distribution" }],
    outputs: [{ name: "top5", tensorKey: "top5" }],
  });

  return ops;
}

export function opByStage(graph: OpSpec[], layer: number, stage: number): OpSpec | undefined {
  return graph.find((o) => o.layer === layer && o.stage === stage);
}