#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GlassCortexRunResult {
    int* ids;
    int n_tokens;
    float* logits;
    int vocab_size;
    float* last_layer_attention; /* n_heads * seq_len, valid width = n_tokens */
    int n_heads;
    int seq_len;
    float* block_outputs;       /* n_layers * dim — residual after each block, last token */
    float* all_layer_attention; /* n_layers * n_heads * seq_len, width = n_tokens */
    int n_layers;
    int dim;
} GlassCortexRunResult;

#define GLASSCORTEX_SENS_FLOATS 40960

typedef struct GlassCortexAnalysis {
    GlassCortexRunResult run;
    float* sensitivity; /* GLASSCORTEX_SENS_FLOATS, pairs L<M row-major i then j */
} GlassCortexAnalysis;

int glasscortex_init(const uint8_t* model, size_t model_bytes,
                     const uint8_t* tokenizer, size_t tokenizer_bytes,
                     char* error, size_t error_cap);

void glasscortex_shutdown(void);

/* Runs one forward pass over all tokens; resets KV cache first. */
int glasscortex_run_prompt(const char* text, GlassCortexRunResult* out, char* error, size_t error_cap);

void glasscortex_free_run_result(GlassCortexRunResult* out);

const char* glasscortex_decode_token(int prev_id, int id);

int glasscortex_max_seq_len(void);

int glasscortex_analyze_prompt(const char* text, GlassCortexAnalysis* out, char* error, size_t error_cap);

void glasscortex_free_analysis(GlassCortexAnalysis* out);

#ifdef __cplusplus
}
#endif