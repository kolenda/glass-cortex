/** Mirrors engine GcStage (schema v2). */
export const GC_STAGE_BLOCK_INPUT = 0;
export const GC_STAGE_ATTN_RMSNORM = 1;
export const GC_STAGE_Q_PRE_ROPE = 2;
export const GC_STAGE_K_PRE_ROPE = 3;
export const GC_STAGE_VALUE = 4;
export const GC_STAGE_Q_POST_ROPE = 5;
export const GC_STAGE_K_POST_ROPE = 6;
export const GC_STAGE_ATTENTION_SCORES = 7;
export const GC_STAGE_ATTENTION_PROBS = 8;
export const GC_STAGE_HEAD_OUTPUTS = 9;
export const GC_STAGE_ATTN_PROJECTION = 10;
export const GC_STAGE_RESIDUAL_AFTER_ATTN = 11;
export const GC_STAGE_FFN_RMSNORM = 12;
export const GC_STAGE_GATE = 13;
export const GC_STAGE_UP = 14;
export const GC_STAGE_SWIGLU = 15;
export const GC_STAGE_DOWN = 16;
export const GC_STAGE_BLOCK_OUTPUT = 17;
export const GC_STAGE_FINAL_RMSNORM = 18;
export const GC_STAGE_LOGITS = 19;

export const INSPECTION_SCHEMA_VERSION = 2;
export const GC_INSPECTION_DESC_COUNT = 92;

export const STAGE_LABELS: Record<number, string> = {
  [GC_STAGE_BLOCK_INPUT]: "Block input",
  [GC_STAGE_ATTN_RMSNORM]: "Attn RMSNorm",
  [GC_STAGE_Q_PRE_ROPE]: "Q pre-RoPE",
  [GC_STAGE_K_PRE_ROPE]: "K pre-RoPE",
  [GC_STAGE_VALUE]: "Value",
  [GC_STAGE_Q_POST_ROPE]: "Q post-RoPE",
  [GC_STAGE_K_POST_ROPE]: "K post-RoPE",
  [GC_STAGE_ATTENTION_SCORES]: "Attention scores",
  [GC_STAGE_ATTENTION_PROBS]: "Attention probs",
  [GC_STAGE_HEAD_OUTPUTS]: "Head outputs",
  [GC_STAGE_ATTN_PROJECTION]: "Attn projection",
  [GC_STAGE_RESIDUAL_AFTER_ATTN]: "Residual after attn",
  [GC_STAGE_FFN_RMSNORM]: "FFN RMSNorm",
  [GC_STAGE_GATE]: "Gate",
  [GC_STAGE_UP]: "Up",
  [GC_STAGE_SWIGLU]: "SwiGLU",
  [GC_STAGE_DOWN]: "Down",
  [GC_STAGE_BLOCK_OUTPUT]: "Block output",
  [GC_STAGE_FINAL_RMSNORM]: "Final RMSNorm",
  [GC_STAGE_LOGITS]: "Logits",
};