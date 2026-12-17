/* Independent reference capture using third_party/llama2.c (not the WASM port). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#define TESTING
#define forward forward_baseline
#include "../third_party/llama2.c/run.c"
#undef forward

#include "../engine/glasscortex_inspection.h"
#include "../engine/gc_inspection_hooks.inc.c"
#include "reference_capture_forward.inc.c"

#define REF_MAGIC 0x47435246u /* GCRF */

static int ref_capture_at(Transformer* model, const int* ids, int n, int position, GcPositionCapture* out) {
    if (position < 0 || position >= n) return -1;
    Config* cfg = &model->config;
    int kv_dim = (cfg->dim * cfg->n_kv_heads) / cfg->n_heads;
    size_t kv_floats = (size_t)cfg->n_layers * cfg->seq_len * kv_dim;
    memset(model->state.key_cache, 0, kv_floats * sizeof(float));
    memset(model->state.value_cache, 0, kv_floats * sizeof(float));
    memset(out, 0, sizeof(*out));
    int fc = (int)gc_ins_total_float_count(position, &model->config);
    out->data = (float*)malloc((size_t)fc * sizeof(float));
    if (!out->data) return -1;
    for (int i = 0; i < fc; i++) {
        uint32_t bits = 0x7fc00000u;
        memcpy(out->data + i, &bits, 4);
    }
    gc_ins_begin(position, out->data, fc, out->desc, &model->config);
    if (!g_gc_pos_cap.active) {
        free(out->data);
        memset(out, 0, sizeof(*out));
        return -1;
    }
    g_ref_skip_embed = 0;
    g_ref_layer_start = 0;
    for (int pos = 0; pos < n; pos++) {
        if (pos == position) {
            reference_capture_forward(model, ids[pos], pos);
        } else {
            forward_baseline(model, ids[pos], pos);
        }
    }
    out->desc_count = GC_INSPECTION_DESC_COUNT;
    out->position = position;
    out->schema_version = GC_INSPECTION_SCHEMA_VERSION;
    out->float_count = fc;
    gc_ins_end();
    return 0;
}

static void write_capture_binary(const GcPositionCapture* cap) {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    uint32_t magic = REF_MAGIC;
    fwrite(&magic, 4, 1, stdout);
    int32_t ver = cap->schema_version;
    fwrite(&ver, 4, 1, stdout);
    int32_t pos = cap->position;
    fwrite(&pos, 4, 1, stdout);
    int32_t fc = cap->float_count;
    fwrite(&fc, 4, 1, stdout);
    int32_t dc = cap->desc_count;
    fwrite(&dc, 4, 1, stdout);
    fwrite(cap->desc, sizeof(GcTensorDesc), (size_t)dc, stdout);
    fwrite(cap->data, sizeof(float), (size_t)fc, stdout);
    fflush(stdout);
}

int main(int argc, char** argv) {
    const char* model_path = "public/models/stories260K/stories260K.bin";
    const char* tok_path = "public/models/stories260K/tok512.bin";
    char prompt_buf[4096] = "Once upon a time there was a little dog.";
    const char* prompt = prompt_buf;
    int position = -1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "--tok") && i + 1 < argc) tok_path = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "--prompt-file") && i + 1 < argc) {
            FILE* pf = fopen(argv[++i], "rb");
            if (!pf) return 1;
            size_t n = fread(prompt_buf, 1, sizeof(prompt_buf) - 1, pf);
            prompt_buf[n] = '\0';
            fclose(pf);
            prompt = prompt_buf;
        } else if (!strcmp(argv[i], "--pos") && i + 1 < argc) position = atoi(argv[++i]);
    }
    Transformer model = {0};
    Tokenizer tokenizer = {0};
    build_transformer(&model, (char*)model_path);
    build_tokenizer(&tokenizer, (char*)tok_path, model.config.vocab_size);
    int ids[512];
    int n = 0;
    encode(&tokenizer, (char*)prompt, 1, 0, ids, &n);
    if (position < 0) position = n - 1;
    GcPositionCapture cap = {0};
    if (ref_capture_at(&model, ids, n, position, &cap) != 0) {
        fprintf(stderr, "reference capture failed\n");
        return 1;
    }
    write_capture_binary(&cap);
    free(cap.data);
    free_tokenizer(&tokenizer);
    free_transformer(&model);
    return 0;
}