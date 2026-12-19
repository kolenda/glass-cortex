#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GC_INSPECTION_SCHEMA_VERSION 2
#define GC_INSPECTION_DESC_COUNT 92
#define GC_INSPECTION_MAX_POSITION 512

typedef enum GcStage {
    GC_STAGE_BLOCK_INPUT = 0,
    GC_STAGE_ATTN_RMSNORM,
    GC_STAGE_Q_PRE_ROPE,
    GC_STAGE_K_PRE_ROPE,
    GC_STAGE_VALUE,
    GC_STAGE_Q_POST_ROPE,
    GC_STAGE_K_POST_ROPE,
    GC_STAGE_ATTENTION_SCORES,
    GC_STAGE_ATTENTION_PROBS,
    GC_STAGE_HEAD_OUTPUTS,
    GC_STAGE_ATTN_PROJECTION,
    GC_STAGE_RESIDUAL_AFTER_ATTN,
    GC_STAGE_FFN_RMSNORM,
    GC_STAGE_GATE,
    GC_STAGE_UP,
    GC_STAGE_SWIGLU,
    GC_STAGE_DOWN,
    GC_STAGE_BLOCK_OUTPUT,
    GC_STAGE_FINAL_RMSNORM,
    GC_STAGE_LOGITS,
} GcStage;

typedef struct GcTensorDesc {
    int stage;
    int layer; /* -1 for global stages */
    int head;  /* -1 if N/A */
    uint32_t offset_floats;
    int rows;
    int cols;
    int rank;
} GcTensorDesc;

typedef struct GcPositionCapture {
    int position;
    int schema_version;
    int float_count;
    int n_tokens;
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    float* data;
    int desc_count;
    GcTensorDesc desc[GC_INSPECTION_DESC_COUNT];
} GcPositionCapture;

typedef struct GcSession {
    uint64_t session_id;
    int* ids;
    int n_tokens;
    int schema_version;
    float* key_kv;   /* packed [n_layers, kv_capacity, kv_dim] */
    float* value_kv;
    int kv_capacity;
    int vocab_size;
    float* end_logits;
    float* pending_logits;
    float* undo_logits;
    int pending;
    int pending_token;
    int undo_valid;
    uint32_t scratch_epoch;
} GcSession;

typedef struct GcSensitivityJob {
    int active;
    int* ids;
    int n;
    int cursor_pair; /* linear index in (L,i) pairs */
    int pairs_total;
    float* blocks_base;
    float* sens_out;
} GcSensitivityJob;

int glasscortex_encode_prompt(const char* text, int* ids, int ids_cap, int* n_out, char* error, size_t error_cap);

uint32_t glasscortex_inspection_float_count(int position);

int glasscortex_open_session(const char* text, GcSession* out, int* last_position,
                             char* error, size_t error_cap);
int glasscortex_open_session_ids(const int* ids, int n, GcSession* out, int* last_position,
                                 char* error, size_t error_cap);
int glasscortex_session_limit(void);
int glasscortex_session_propose(GcSession* session, int token_id, char* error, size_t error_cap);
int glasscortex_session_commit(GcSession* session, int token_id, char* error, size_t error_cap);
void glasscortex_session_abort(GcSession* session);
int glasscortex_session_uncommit(GcSession* session, char* error, size_t error_cap);
int glasscortex_session_end_logits(const GcSession* session, float* dest, size_t dest_floats,
                                   char* error, size_t error_cap);
uint32_t glasscortex_session_kv_hash(const GcSession* session);
int glasscortex_session_kv_bytes(const GcSession* session);
int glasscortex_forward_count(void);
int glasscortex_kv_restore_count(void);
int glasscortex_capture_position(const GcSession* session, int position,
                                 GcPositionCapture* out, char* error, size_t error_cap);
void glasscortex_free_position_capture(GcPositionCapture* cap);
void glasscortex_close_session(GcSession* session);

int glasscortex_start_sensitivity(const int* ids, int n, float** sens_out,
                                  char* error, size_t error_cap);
int glasscortex_start_sensitivity_blocks(const int* ids, int n, const float* block_outputs,
                                         float** sens_out, char* error, size_t error_cap);
int glasscortex_step_sensitivity(int steps, int* done, char* error, size_t error_cap);
int glasscortex_peek_sensitivity(float* dest, size_t n_floats);
void glasscortex_free_sensitivity(float* sens);
void glasscortex_discard_sensitivity_job(void);

#define GC_TENSOR_DETAIL_API_VERSION 1

typedef struct GcModelConfigView {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
    int shared_classifier;
    int tensor_detail_api_version;
} GcModelConfigView;

typedef struct GcWeightInfo {
    int weight_id;
    const char* name;
    int rows;
    int cols;
    int per_layer;
    int alias_of;
} GcWeightInfo;

int glasscortex_model_config_view(GcModelConfigView* out);
int glasscortex_weight_catalog(GcWeightInfo* out, int capacity, int* count_out);
int glasscortex_read_weight_tile(int weight_id, int layer, int r0, int r1, int c0, int c1, float* dest,
                                 size_t dest_cap, int* out_rows, int* out_cols, char* err, size_t err_cap);

/** kind: 0=K, 1=V. Returns rows=(t1-t0), cols=head_size. queryPosition=p. */
int glasscortex_read_session_kv(const GcSession* session, int layer, int kind, int kv_head, int t0, int t1,
                                int query_position, float* dest, size_t dest_cap, int* out_rows, int* out_cols,
                                char* err, size_t err_cap);

#ifdef __cplusplus
}
#endif