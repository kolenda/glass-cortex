/* Session, capture, sensitivity — included after g_gc_model */

static uint64_t g_gc_next_session_id = 1;
static GcSensitivityJob g_gc_sens_job;

static uint32_t g_gc_scratch_epoch = 1;
static int g_gc_kv_restore_count = 0;

typedef struct GcScratchMark {
    int valid;
    uint64_t session_id;
    int n_tokens;
} GcScratchMark;

static GcScratchMark g_gc_scratch;

static void gc_scratch_invalidate(void) {
    g_gc_scratch.valid = 0;
    g_gc_scratch_epoch++;
    if (g_gc_scratch_epoch == 0) g_gc_scratch_epoch = 1;
}

static void gc_scratch_set(uint64_t session_id, int n_tokens) {
    g_gc_scratch.valid = 1;
    g_gc_scratch.session_id = session_id;
    g_gc_scratch.n_tokens = n_tokens;
}

static int gc_scratch_matches(uint64_t session_id, int n_tokens) {
    return g_gc_scratch.valid && g_gc_scratch.session_id == session_id && g_gc_scratch.n_tokens == n_tokens;
}

uint32_t glasscortex_inspection_float_count(int position) {
    if (!g_gc_ready) return 0;
    return gc_ins_total_float_count(position, &g_gc_model.config);
}

int glasscortex_encode_prompt(const char* text, int* ids, int ids_cap, int* n_out, char* error, size_t error_cap) {
    return gc_encode_prompt(text, ids, ids_cap, n_out, error, error_cap);
}

static int gc_kv_dim(void) {
    Config* p = &g_gc_model.config;
    if (p->n_heads < 1) return 0;
    return (p->dim * p->n_kv_heads) / p->n_heads;
}

static int gc_session_limit_impl(void) {
    int seq = g_gc_model.config.seq_len;
    if (seq < 1) return 0;
    return seq < GC_INSPECTION_MAX_POSITION ? seq : GC_INSPECTION_MAX_POSITION;
}

int glasscortex_session_limit(void) {
    if (!g_gc_ready) return 0;
    return gc_session_limit_impl();
}

int glasscortex_kv_restore_count(void) {
    return g_gc_kv_restore_count;
}

static void gc_session_release(GcSession* session) {
    if (!session) return;
    free(session->ids);
    free(session->key_kv);
    free(session->value_kv);
    free(session->end_logits);
    free(session->pending_logits);
    free(session->undo_logits);
    memset(session, 0, sizeof(*session));
}

static void gc_session_copy_kv(const GcSession* session, int prefix_len) {
    Config* p = &g_gc_model.config;
    int kv_dim = gc_kv_dim();
    int cap = session->kv_capacity;
    if (kv_dim < 1 || cap < 1 || !session->key_kv || !session->value_kv) return;
    if (prefix_len < 0) prefix_len = 0;
    if (prefix_len > session->n_tokens) prefix_len = session->n_tokens;
    for (int l = 0; l < p->n_layers; l++) {
        int cache_loff = l * p->seq_len * kv_dim;
        size_t layer = (size_t)l * (size_t)cap * (size_t)kv_dim;
        for (int t = 0; t < prefix_len; t++) {
            memcpy(
                g_gc_model.state.key_cache + cache_loff + t * kv_dim,
                session->key_kv + layer + (size_t)t * (size_t)kv_dim,
                (size_t)kv_dim * sizeof(float));
            memcpy(
                g_gc_model.state.value_cache + cache_loff + t * kv_dim,
                session->value_kv + layer + (size_t)t * (size_t)kv_dim,
                (size_t)kv_dim * sizeof(float));
        }
    }
}

static void gc_session_store_working_row(GcSession* session, int t) {
    Config* p = &g_gc_model.config;
    int kv_dim = gc_kv_dim();
    int cap = session->kv_capacity;
    if (kv_dim < 1 || t < 0 || t >= cap) return;
    for (int l = 0; l < p->n_layers; l++) {
        int cache_loff = l * p->seq_len * kv_dim;
        size_t slot = (size_t)l * (size_t)cap * (size_t)kv_dim + (size_t)t * (size_t)kv_dim;
        memcpy(
            session->key_kv + slot,
            g_gc_model.state.key_cache + cache_loff + t * kv_dim,
            (size_t)kv_dim * sizeof(float));
        memcpy(
            session->value_kv + slot,
            g_gc_model.state.value_cache + cache_loff + t * kv_dim,
            (size_t)kv_dim * sizeof(float));
    }
}

static uint32_t gc_hash_mix(uint32_t h, const void* data, size_t n) {
    const unsigned char* bytes = (const unsigned char*)data;
    for (size_t i = 0; i < n; i++) {
        h ^= bytes[i];
        h *= 16777619u;
    }
    return h;
}

uint32_t glasscortex_session_kv_hash(const GcSession* session) {
    if (!g_gc_ready || !session || !session->key_kv || !session->value_kv || session->n_tokens < 1) return 0;
    Config* p = &g_gc_model.config;
    int kv_dim = gc_kv_dim();
    int cap = session->kv_capacity;
    if (kv_dim < 1 || cap < 1) return 0;
    uint32_t h = 2166136261u;
    for (int kind = 0; kind < 2; kind++) {
        const float* src = kind == 0 ? session->key_kv : session->value_kv;
        for (int l = 0; l < p->n_layers; l++) {
            size_t layer = (size_t)l * (size_t)cap * (size_t)kv_dim;
            for (int t = 0; t < session->n_tokens; t++) {
                h = gc_hash_mix(
                    h,
                    src + layer + (size_t)t * (size_t)kv_dim,
                    (size_t)kv_dim * sizeof(float));
            }
        }
    }
    return h;
}

int glasscortex_session_kv_bytes(const GcSession* session) {
    if (!g_gc_ready || !session) return 0;
    int kv_dim = gc_kv_dim();
    if (kv_dim < 1 || session->kv_capacity < 1) return 0;
    size_t bytes = (size_t)2 * (size_t)g_gc_model.config.n_layers * (size_t)session->kv_capacity *
                   (size_t)kv_dim * sizeof(float);
    if (bytes > 0x7fffffff) return -1;
    return (int)bytes;
}

int glasscortex_open_session_ids(const int* ids, int n, GcSession* out, int* last_position,
                                 char* error, size_t error_cap) {
    if (!out) {
        snprintf(error, error_cap, "invalid session");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (!g_gc_ready) {
        snprintf(error, error_cap, "engine not initialized");
        return -1;
    }
    if (!ids || n < 1) {
        snprintf(error, error_cap, "empty token sequence");
        return -1;
    }
    int limit = gc_session_limit_impl();
    if (n > limit) {
        snprintf(error, error_cap, "sequence exceeds limit of %d tokens", limit);
        return -1;
    }
    Config* p = &g_gc_model.config;
    int vocab = p->vocab_size;
    int kv_dim = gc_kv_dim();
    if (vocab < 1 || p->n_layers < 1 || kv_dim < 1) {
        snprintf(error, error_cap, "invalid model config");
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= vocab) {
            snprintf(error, error_cap, "token id out of range");
            return -1;
        }
    }

    size_t kv_floats = (size_t)p->n_layers * (size_t)limit * (size_t)kv_dim;
    out->ids = (int*)calloc((size_t)limit, sizeof(int));
    out->key_kv = (float*)calloc(kv_floats, sizeof(float));
    out->value_kv = (float*)calloc(kv_floats, sizeof(float));
    out->end_logits = (float*)calloc((size_t)vocab, sizeof(float));
    out->pending_logits = (float*)calloc((size_t)vocab, sizeof(float));
    out->undo_logits = (float*)calloc((size_t)vocab, sizeof(float));
    if (!out->ids || !out->key_kv || !out->value_kv || !out->end_logits || !out->pending_logits || !out->undo_logits) {
        gc_session_release(out);
        snprintf(error, error_cap, "allocation failed");
        return -1;
    }
    out->kv_capacity = limit;
    out->vocab_size = vocab;
    out->pending_token = -1;

    gc_ins_end();
    glasscortex_reset_run_state(&g_gc_model);
    g_gc_fwd_cap.active = 0;
    g_gc_layer_start = 0;
    g_gc_skip_embed = 0;
    float* logits = NULL;
    for (int pos = 0; pos < n; pos++) logits = forward(&g_gc_model, ids[pos], pos);
    if (!logits) {
        gc_session_release(out);
        snprintf(error, error_cap, "forward failed");
        return -1;
    }

    out->session_id = g_gc_next_session_id++;
    out->n_tokens = n;
    out->schema_version = GC_INSPECTION_SCHEMA_VERSION;
    memcpy(out->ids, ids, (size_t)n * sizeof(int));
    for (int t = 0; t < n; t++) gc_session_store_working_row(out, t);
    memcpy(out->end_logits, logits, (size_t)vocab * sizeof(float));
    gc_scratch_set(out->session_id, out->n_tokens);
    if (last_position) *last_position = n - 1;
    return 0;
}

int glasscortex_open_session(const char* text, GcSession* out, int* last_position,
                             char* error, size_t error_cap) {
    if (!g_gc_ready) {
        snprintf(error, error_cap, "engine not initialized");
        return -1;
    }
    int* ids = NULL;
    int n = 0;
    if (gc_tokenize_checked(text ? text : "", &ids, &n, gc_session_limit_impl(), error, error_cap) != 0) {
        return -1;
    }
    int rc = glasscortex_open_session_ids(ids, n, out, last_position, error, error_cap);
    free(ids);
    return rc;
}

int glasscortex_session_propose(GcSession* session, int token_id, char* error, size_t error_cap) {
    if (!g_gc_ready || !session || !session->ids || !session->pending_logits) {
        snprintf(error, error_cap, "invalid session");
        return -1;
    }
    if (g_gc_sens_job.active) {
        snprintf(error, error_cap, "sensitivity-active");
        return -1;
    }
    if (session->n_tokens >= session->kv_capacity) {
        snprintf(error, error_cap, "sequence exceeds limit of %d tokens", session->kv_capacity);
        return -1;
    }
    if (token_id < 0 || token_id >= session->vocab_size) {
        snprintf(error, error_cap, "token id out of range");
        return -1;
    }

    if (!gc_scratch_matches(session->session_id, session->n_tokens)) {
        gc_session_copy_kv(session, session->n_tokens);
        g_gc_kv_restore_count++;
    }
    g_gc_scratch_epoch++;
    if (g_gc_scratch_epoch == 0) g_gc_scratch_epoch = 1;
    session->scratch_epoch = g_gc_scratch_epoch;
    g_gc_scratch.valid = 0;

    gc_ins_end();
    g_gc_fwd_cap.active = 0;
    g_gc_layer_start = 0;
    g_gc_skip_embed = 0;
    float* logits = forward(&g_gc_model, token_id, session->n_tokens);
    if (!logits) {
        session->pending = 0;
        session->pending_token = -1;
        snprintf(error, error_cap, "forward failed");
        return -1;
    }
    gc_session_store_working_row(session, session->n_tokens);
    memcpy(session->pending_logits, logits, (size_t)session->vocab_size * sizeof(float));
    session->pending = 1;
    session->pending_token = token_id;
    return 0;
}

int glasscortex_session_commit(GcSession* session, int token_id, char* error, size_t error_cap) {
    if (!session || !session->ids || !session->end_logits || !session->undo_logits || !session->pending_logits) {
        snprintf(error, error_cap, "invalid session");
        return -1;
    }
    if (g_gc_sens_job.active) {
        snprintf(error, error_cap, "sensitivity-active");
        return -1;
    }
    if (!session->pending) {
        snprintf(error, error_cap, "no pending proposal");
        return -1;
    }
    if (token_id != session->pending_token) {
        snprintf(error, error_cap, "token does not match proposal");
        return -1;
    }
    if (session->n_tokens >= session->kv_capacity) {
        snprintf(error, error_cap, "sequence exceeds limit of %d tokens", session->kv_capacity);
        return -1;
    }
    if (token_id < 0 || token_id >= session->vocab_size) {
        snprintf(error, error_cap, "token id out of range");
        return -1;
    }

    /* Publish is allocation-free. Checks above leave n_tokens, ids and end_logits untouched. */
    int n = session->n_tokens;
    memcpy(session->undo_logits, session->end_logits, (size_t)session->vocab_size * sizeof(float));
    session->ids[n] = token_id;
    memcpy(session->end_logits, session->pending_logits, (size_t)session->vocab_size * sizeof(float));
    session->n_tokens = n + 1;
    session->pending = 0;
    session->pending_token = -1;
    session->undo_valid = 1;
    if (session->scratch_epoch == g_gc_scratch_epoch) {
        gc_scratch_set(session->session_id, session->n_tokens);
    }
    return 0;
}

void glasscortex_session_abort(GcSession* session) {
    if (!session) return;
    session->pending = 0;
    session->pending_token = -1;
}

int glasscortex_session_uncommit(GcSession* session, char* error, size_t error_cap) {
    if (!session || !session->ids || !session->end_logits || !session->undo_logits) {
        snprintf(error, error_cap, "invalid session");
        return -1;
    }
    if (session->pending) {
        snprintf(error, error_cap, "pending proposal");
        return -1;
    }
    if (!session->undo_valid || session->n_tokens < 1) {
        snprintf(error, error_cap, "nothing to uncommit");
        return -1;
    }
    int n = session->n_tokens - 1;
    session->n_tokens = n;
    session->ids[n] = -1;
    memcpy(session->end_logits, session->undo_logits, (size_t)session->vocab_size * sizeof(float));
    session->undo_valid = 0;
    if (session->scratch_epoch == g_gc_scratch_epoch) {
        gc_scratch_set(session->session_id, session->n_tokens);
    } else {
        g_gc_scratch.valid = 0;
    }
    return 0;
}

int glasscortex_session_end_logits(const GcSession* session, float* dest, size_t dest_floats,
                                   char* error, size_t error_cap) {
    if (!session || !session->end_logits || !dest) {
        snprintf(error, error_cap, "invalid session");
        return -1;
    }
    if (session->vocab_size < 1 || dest_floats < (size_t)session->vocab_size) {
        snprintf(error, error_cap, "dest too small");
        return -1;
    }
    memcpy(dest, session->end_logits, (size_t)session->vocab_size * sizeof(float));
    return session->vocab_size;
}

int glasscortex_capture_position(const GcSession* session, int position,
                                 GcPositionCapture* out, char* error, size_t error_cap) {
    if (!g_gc_ready || !session || !session->ids) {
        snprintf(error, error_cap, "invalid session");
        return -1;
    }
    if (position < 0 || position >= session->n_tokens) {
        snprintf(error, error_cap, "position out of range");
        return -1;
    }
    Config* p = &g_gc_model.config;
    memset(out, 0, sizeof(*out));
    int fc = (int)gc_ins_total_float_count(position, p);
    out->data = (float*)malloc((size_t)fc * sizeof(float));
    if (!out->data) {
        snprintf(error, error_cap, "allocation failed");
        return -1;
    }
    memset(out->data, 0, (size_t)fc * sizeof(float));
    gc_ins_end();
    gc_ins_begin(position, out->data, fc, out->desc, p);

    glasscortex_reset_run_state(&g_gc_model);
    g_gc_fwd_cap.active = 0;
    g_gc_layer_start = 0;
    g_gc_skip_embed = 0;
    if (position > 0) gc_session_copy_kv(session, position);
    forward(&g_gc_model, session->ids[position], position);
    out->desc_count = GC_INSPECTION_DESC_COUNT;
    memcpy(out->desc, g_gc_pos_cap.desc, sizeof(GcTensorDesc) * GC_INSPECTION_DESC_COUNT);
    gc_ins_end();

    out->position = position;
    out->schema_version = GC_INSPECTION_SCHEMA_VERSION;
    out->float_count = fc;
    out->n_tokens = session->n_tokens;
    out->dim = p->dim;
    out->hidden_dim = p->hidden_dim;
    out->n_layers = p->n_layers;
    out->n_heads = p->n_heads;
    out->n_kv_heads = p->n_kv_heads;
    out->vocab_size = p->vocab_size;
    return 0;
}

void glasscortex_free_position_capture(GcPositionCapture* cap) {
    if (!cap) return;
    free(cap->data);
    memset(cap, 0, sizeof(*cap));
}

int glasscortex_read_session_kv(const GcSession* session, int layer, int kind, int kv_head, int t0, int t1,
                                int query_position, float* dest, size_t dest_cap, int* out_rows, int* out_cols,
                                char* err, size_t err_cap) {
    if (!session || !dest || !out_rows || !out_cols) {
        snprintf(err, err_cap, "invalid args");
        return -1;
    }
    if (!g_gc_ready) {
        snprintf(err, err_cap, "engine not initialized");
        return -1;
    }
    Config* p = &g_gc_model.config;
    int kv_dim = gc_kv_dim();
    int head_size = p->n_heads > 0 ? p->dim / p->n_heads : 0;
    if (layer < 0 || layer >= p->n_layers) {
        snprintf(err, err_cap, "layer out of range");
        return -1;
    }
    if (kv_head < 0 || kv_head >= p->n_kv_heads) {
        snprintf(err, err_cap, "kv head out of range");
        return -1;
    }
    if (kind != 0 && kind != 1) {
        snprintf(err, err_cap, "kind must be 0=K or 1=V");
        return -1;
    }
    if (t0 < 0 || t1 <= t0) {
        snprintf(err, err_cap, "invalid token range");
        return -1;
    }
    if (t1 > query_position + 1) {
        snprintf(err, err_cap, "token range beyond query position");
        return -1;
    }
    if (t1 > session->n_tokens) {
        snprintf(err, err_cap, "token range beyond session");
        return -1;
    }
    const float* src = (kind == 0) ? session->key_kv : session->value_kv;
    if (!src || session->kv_capacity < 1 || kv_dim < 1 || head_size < 1) {
        snprintf(err, err_cap, "session kv missing");
        return -1;
    }
    int rows = t1 - t0;
    size_t need = (size_t)rows * (size_t)head_size;
    if (need > dest_cap / sizeof(float)) {
        snprintf(err, err_cap, "dest too small");
        return -1;
    }
    size_t per_layer = (size_t)session->kv_capacity * (size_t)kv_dim;
    size_t layer_base = (size_t)layer * per_layer;
    int head_off = kv_head * head_size;
    size_t w = 0;
    for (int t = t0; t < t1; t++) {
        const float* row = src + layer_base + (size_t)t * (size_t)kv_dim + (size_t)head_off;
        for (int d = 0; d < head_size; d++) dest[w++] = row[d];
    }
    *out_rows = rows;
    *out_cols = head_size;
    return 0;
}

void glasscortex_close_session(GcSession* session) {
    gc_session_release(session);
}

static int gc_sensitivity_job_begin(const int* ids, int n, const float* blocks_in, float** sens_out,
                                    char* error, size_t error_cap) {
    if (!g_gc_ready || !ids || n < 1) {
        snprintf(error, error_cap, "invalid input");
        return -1;
    }
    if (g_gc_sens_job.active) {
        snprintf(error, error_cap, "sensitivity job already active");
        return -1;
    }
    Config* cfg = &g_gc_model.config;
    size_t blocks_sz = (size_t)cfg->n_layers * (size_t)cfg->dim;
    float* blocks = (float*)malloc(blocks_sz * sizeof(float));
    float* sens = (float*)malloc(GLASSCORTEX_SENS_FLOATS * sizeof(float));
    if (!blocks || !sens) {
        free(blocks);
        free(sens);
        snprintf(error, error_cap, "allocation failed");
        return -1;
    }
    int* id_copy = (int*)malloc((size_t)n * sizeof(int));
    if (!id_copy) {
        free(blocks);
        free(sens);
        snprintf(error, error_cap, "allocation failed");
        return -1;
    }
    memcpy(id_copy, ids, (size_t)n * sizeof(int));
    if (blocks_in) {
        gc_ins_end();
        glasscortex_reset_run_state(&g_gc_model);
        g_gc_fwd_cap.active = 0;
        g_gc_layer_start = 0;
        g_gc_skip_embed = 0;
        for (int pos = 0; pos < n; pos++) {
            forward(&g_gc_model, id_copy[pos], pos);
        }
        memcpy(blocks, blocks_in, blocks_sz * sizeof(float));
    } else {
        size_t att_sz = (size_t)cfg->n_layers * (size_t)cfg->n_heads * (size_t)cfg->seq_len;
        float* att = (float*)malloc(att_sz * sizeof(float));
        if (!att) {
            free(blocks);
            free(sens);
            free(id_copy);
            snprintf(error, error_cap, "allocation failed");
            return -1;
        }
        gc_ins_end();
        gc_forward_prefix_last(id_copy, n, blocks, att);
        free(att);
    }

    memset(&g_gc_sens_job, 0, sizeof(g_gc_sens_job));
    g_gc_sens_job.active = 1;
    g_gc_sens_job.ids = id_copy;
    g_gc_sens_job.n = n;
    g_gc_sens_job.blocks_base = blocks;
    g_gc_sens_job.sens_out = sens;
    g_gc_sens_job.pairs_total = (cfg->n_layers - 1) * cfg->dim;
    g_gc_sens_job.cursor_pair = 0;
    memset(sens, 0, GLASSCORTEX_SENS_FLOATS * sizeof(float));
    gc_ins_end();
    *sens_out = sens;
    return 0;
}

int glasscortex_start_sensitivity(const int* ids, int n, float** sens_out,
                                  char* error, size_t error_cap) {
    return gc_sensitivity_job_begin(ids, n, NULL, sens_out, error, error_cap);
}

int glasscortex_start_sensitivity_blocks(const int* ids, int n, const float* block_outputs,
                                         float** sens_out, char* error, size_t error_cap) {
    if (!block_outputs) {
        snprintf(error, error_cap, "missing block outputs");
        return -1;
    }
    return gc_sensitivity_job_begin(ids, n, block_outputs, sens_out, error, error_cap);
}

int glasscortex_step_sensitivity(int steps, int* done, char* error, size_t error_cap) {
    if (!g_gc_sens_job.active) {
        snprintf(error, error_cap, "no sensitivity job");
        return -1;
    }
    if (steps < 1) steps = 1;
    gc_ins_end();
    Config* p = &g_gc_model.config;
    int dim = p->dim;
    const float h = 0.002f;
    int n = g_gc_sens_job.n;
    int last = g_gc_sens_job.ids[n - 1];
    int pos = n - 1;
    const float* blocks = g_gc_sens_job.blocks_base;
    float* sens = g_gc_sens_job.sens_out;
    float x_work[512];
    float cap[5 * 512];

    int processed = 0;
    while (processed < steps && g_gc_sens_job.cursor_pair < g_gc_sens_job.pairs_total) {
        int flat = g_gc_sens_job.cursor_pair++;
        int L = flat / dim;
        int i = flat % dim;
        if (L >= p->n_layers - 1) continue;

        memcpy(x_work, blocks + L * dim, (size_t)dim * sizeof(float));
        x_work[i] += h;
        memset(cap, 0, sizeof(cap));
        gc_forward_from_layer(last, pos, L + 1, x_work, cap);

        memcpy(x_work, blocks + L * dim, (size_t)dim * sizeof(float));
        x_work[i] -= h;
        float cap_minus[5 * 512];
        memset(cap_minus, 0, sizeof(cap_minus));
        gc_forward_from_layer(last, pos, L + 1, x_work, cap_minus);

        for (int M = L + 1; M < p->n_layers; M++) {
            int off = gc_layer_pair_offset(L, M);
            const float* xM_p = cap + M * dim;
            const float* xM_m = cap_minus + M * dim;
            for (int j = 0; j < dim; j++) {
                sens[off + i * dim + j] = (xM_p[j] - xM_m[j]) / (2.0f * h);
            }
        }
        processed++;
    }
    if (done) *done = g_gc_sens_job.cursor_pair >= g_gc_sens_job.pairs_total ? 1 : 0;
    return 0;
}

int glasscortex_peek_sensitivity(float* dest, size_t n_floats) {
    if (!dest || n_floats < (size_t)GLASSCORTEX_SENS_FLOATS) return -1;
    if (!g_gc_sens_job.active || !g_gc_sens_job.sens_out) return -1;
    memcpy(dest, g_gc_sens_job.sens_out, GLASSCORTEX_SENS_FLOATS * sizeof(float));
    return 0;
}

void glasscortex_free_sensitivity(float* sens) {
    if (g_gc_sens_job.active) {
        free(g_gc_sens_job.ids);
        free(g_gc_sens_job.blocks_base);
        if (g_gc_sens_job.sens_out && (!sens || sens == g_gc_sens_job.sens_out)) {
            free(g_gc_sens_job.sens_out);
            g_gc_sens_job.sens_out = NULL;
        }
        memset(&g_gc_sens_job, 0, sizeof(g_gc_sens_job));
    } else if (sens) {
        free(sens);
    }
}

void glasscortex_discard_sensitivity_job(void) {
    if (!g_gc_sens_job.active) return;
    glasscortex_free_sensitivity(g_gc_sens_job.sens_out);
}
