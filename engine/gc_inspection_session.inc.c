/* Session, capture, sensitivity — included after g_gc_model */

static uint64_t g_gc_next_session_id = 1;
static GcSensitivityJob g_gc_sens_job;

uint32_t glasscortex_inspection_float_count(int position) {
    if (!g_gc_ready) return 0;
    return gc_ins_total_float_count(position, &g_gc_model.config);
}

int glasscortex_encode_prompt(const char* text, int* ids, int* n_out, char* error, size_t error_cap) {
    return gc_encode_prompt(text, ids, n_out, error, error_cap);
}

static void gc_session_copy_kv(const GcSession* session, int prefix_len) {
    Config* p = &g_gc_model.config;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int n = session->n_tokens;
    for (int l = 0; l < p->n_layers; l++) {
        int cache_loff = l * p->seq_len * kv_dim;
        size_t slot = (size_t)l * (size_t)n * (size_t)kv_dim;
        for (int t = 0; t < prefix_len; t++) {
            memcpy(
                g_gc_model.state.key_cache + cache_loff + t * kv_dim,
                session->key_kv + slot + (size_t)t * (size_t)kv_dim,
                (size_t)kv_dim * sizeof(float));
            memcpy(
                g_gc_model.state.value_cache + cache_loff + t * kv_dim,
                session->value_kv + slot + (size_t)t * (size_t)kv_dim,
                (size_t)kv_dim * sizeof(float));
        }
    }
}

static int gc_session_fill_kv(GcSession* session, int n) {
    Config* p = &g_gc_model.config;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    size_t per_layer = (size_t)n * (size_t)kv_dim;
    size_t total = (size_t)p->n_layers * per_layer;
    session->key_kv = (float*)malloc(total * sizeof(float));
    session->value_kv = (float*)malloc(total * sizeof(float));
    if (!session->key_kv || !session->value_kv) return -1;
    for (int l = 0; l < p->n_layers; l++) {
        int cache_loff = l * p->seq_len * kv_dim;
        size_t slot = (size_t)l * per_layer;
        for (int t = 0; t < n; t++) {
            memcpy(
                session->key_kv + slot + (size_t)t * (size_t)kv_dim,
                g_gc_model.state.key_cache + cache_loff + t * kv_dim,
                (size_t)kv_dim * sizeof(float));
            memcpy(
                session->value_kv + slot + (size_t)t * (size_t)kv_dim,
                g_gc_model.state.value_cache + cache_loff + t * kv_dim,
                (size_t)kv_dim * sizeof(float));
        }
    }
    return 0;
}

int glasscortex_open_session(const char* text, GcSession* out, int* last_position,
                             char* error, size_t error_cap) {
    if (!g_gc_ready) {
        snprintf(error, error_cap, "engine not initialized");
        return -1;
    }
  memset(out, 0, sizeof(*out));
  int ids[GC_INSPECTION_MAX_POSITION];
  int n = 0;
  if (gc_encode_prompt(text, ids, &n, error, error_cap) != 0) return -1;

  gc_ins_end();
  glasscortex_reset_run_state(&g_gc_model);
  g_gc_fwd_cap.active = 0;
  g_gc_layer_start = 0;
  g_gc_skip_embed = 0;
  for (int pos = 0; pos < n; pos++) forward(&g_gc_model, ids[pos], pos);

  out->session_id = g_gc_next_session_id++;
  out->n_tokens = n;
  out->schema_version = GC_INSPECTION_SCHEMA_VERSION;
  out->ids = (int*)malloc((size_t)n * sizeof(int));
  if (!out->ids) {
    snprintf(error, error_cap, "allocation failed");
    return -1;
  }
  memcpy(out->ids, ids, (size_t)n * sizeof(int));
  if (gc_session_fill_kv(out, n) != 0) {
    free(out->ids);
    memset(out, 0, sizeof(*out));
    snprintf(error, error_cap, "allocation failed");
    return -1;
  }
  if (last_position) *last_position = n - 1;
  return 0;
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
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int head_size = p->dim / p->n_heads;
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
    if (!src) {
        snprintf(err, err_cap, "session kv missing");
        return -1;
    }
    int rows = t1 - t0;
    size_t need = (size_t)rows * (size_t)head_size;
    if (need > dest_cap / sizeof(float)) {
        snprintf(err, err_cap, "dest too small");
        return -1;
    }
    size_t per_layer = (size_t)session->n_tokens * (size_t)kv_dim;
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
    if (!session) return;
    free(session->ids);
    free(session->key_kv);
    free(session->value_kv);
    memset(session, 0, sizeof(*session));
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