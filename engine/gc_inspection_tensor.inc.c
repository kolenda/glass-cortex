/* Read-only weight catalog and tile reads — after g_gc_model */

#define GC_TENSOR_DETAIL_API_VERSION 1

typedef enum GcWeightId {
    GC_W_TOKEN_EMBED = 0,
    GC_W_WCLS = 1,
    GC_W_RMS_ATT = 2,
    GC_W_WQ = 3,
    GC_W_WK = 4,
    GC_W_WV = 5,
    GC_W_WO = 6,
    GC_W_RMS_FFN = 7,
    GC_W_W1 = 8,
    GC_W_W2 = 9,
    GC_W_W3 = 10,
    GC_W_RMS_FINAL = 11,
    GC_W_COUNT = 12
} GcWeightId;

static const GcWeightInfo g_gc_weight_table[GC_W_COUNT] = {
    {GC_W_TOKEN_EMBED, "token_embedding_table", 512, 64, 0, -1},
    {GC_W_WCLS, "wcls", 512, 64, 0, GC_W_TOKEN_EMBED},
    {GC_W_RMS_ATT, "rms_att_weight", 64, 1, 1, -1},
    {GC_W_WQ, "wq", 64, 64, 1, -1},
    {GC_W_WK, "wk", 32, 64, 1, -1},
    {GC_W_WV, "wv", 32, 64, 1, -1},
    {GC_W_WO, "wo", 64, 64, 1, -1},
    {GC_W_RMS_FFN, "rms_ffn_weight", 64, 1, 1, -1},
    {GC_W_W1, "w1", 172, 64, 1, -1},
    {GC_W_W2, "w2", 64, 172, 1, -1},
    {GC_W_W3, "w3", 172, 64, 1, -1},
    {GC_W_RMS_FINAL, "rms_final_weight", 64, 1, 0, -1},
};

int glasscortex_model_config_view(GcModelConfigView* out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!g_gc_ready) return -1;
    Config* p = &g_gc_model.config;
    TransformerWeights* w = &g_gc_model.weights;
    out->dim = p->dim;
    out->hidden_dim = p->hidden_dim;
    out->n_layers = p->n_layers;
    out->n_heads = p->n_heads;
    out->n_kv_heads = p->n_kv_heads;
    out->vocab_size = p->vocab_size;
    out->seq_len = p->seq_len;
    out->shared_classifier = (w->wcls == w->token_embedding_table) ? 1 : 0;
    out->tensor_detail_api_version = GC_TENSOR_DETAIL_API_VERSION;
    return 0;
}

int glasscortex_weight_catalog(GcWeightInfo* out, int capacity, int* count_out) {
    if (!count_out) return -1;
    if (!g_gc_ready) {
        *count_out = 0;
        return -1;
    }
    int n = GC_W_COUNT;
    if (capacity < n) n = capacity;
    if (out) {
        memcpy(out, g_gc_weight_table, (size_t)n * sizeof(GcWeightInfo));
    }
    *count_out = GC_W_COUNT;
    return 0;
}

static int gc_weight_layer_stride(const GcWeightInfo* info, Config* p) {
    (void)p;
    switch (info->weight_id) {
        case GC_W_RMS_ATT:
        case GC_W_RMS_FFN:
            return info->rows * info->cols;
        case GC_W_WQ:
            return p->dim * p->dim;
        case GC_W_WK:
        case GC_W_WV:
            return ((p->dim * p->n_kv_heads) / p->n_heads) * p->dim;
        case GC_W_WO:
            return p->dim * p->dim;
        case GC_W_W1:
        case GC_W_W3:
            return p->hidden_dim * p->dim;
        case GC_W_W2:
            return p->dim * p->hidden_dim;
        default:
            return 0;
    }
}

static float* gc_weight_base(int weight_id, int layer, Config* p, TransformerWeights* w, char* err,
                            size_t err_cap) {
    const GcWeightInfo* info = NULL;
    for (int i = 0; i < GC_W_COUNT; i++) {
        if (g_gc_weight_table[i].weight_id == weight_id) {
            info = &g_gc_weight_table[i];
            break;
        }
    }
    if (!info) {
        snprintf(err, err_cap, "unknown weight_id");
        return NULL;
    }
    int wid = info->alias_of >= 0 ? info->alias_of : weight_id;
    const GcWeightInfo* resolved = info;
    if (info->alias_of >= 0) {
        for (int i = 0; i < GC_W_COUNT; i++) {
            if (g_gc_weight_table[i].weight_id == wid) {
                resolved = &g_gc_weight_table[i];
                break;
            }
        }
    }
    if (resolved->per_layer) {
        if (layer < 0 || layer >= p->n_layers) {
            snprintf(err, err_cap, "layer out of range");
            return NULL;
        }
    } else if (layer > 0) {
        snprintf(err, err_cap, "weight is not layered");
        return NULL;
    }
    float* base = NULL;
    size_t layer_off = resolved->per_layer ? (size_t)layer * (size_t)gc_weight_layer_stride(resolved, p) : 0;
    switch (wid) {
        case GC_W_TOKEN_EMBED:
            base = w->token_embedding_table;
            break;
        case GC_W_RMS_ATT:
            base = w->rms_att_weight + layer_off;
            break;
        case GC_W_WQ:
            base = w->wq + layer_off;
            break;
        case GC_W_WK:
            base = w->wk + layer_off;
            break;
        case GC_W_WV:
            base = w->wv + layer_off;
            break;
        case GC_W_WO:
            base = w->wo + layer_off;
            break;
        case GC_W_RMS_FFN:
            base = w->rms_ffn_weight + layer_off;
            break;
        case GC_W_W1:
            base = w->w1 + layer_off;
            break;
        case GC_W_W2:
            base = w->w2 + layer_off;
            break;
        case GC_W_W3:
            base = w->w3 + layer_off;
            break;
        case GC_W_RMS_FINAL:
            base = w->rms_final_weight;
            break;
        default:
            snprintf(err, err_cap, "weight not mapped");
            return NULL;
    }
    return base;
}

int glasscortex_read_weight_tile(int weight_id, int layer, int r0, int r1, int c0, int c1, float* dest,
                                 size_t dest_cap, int* out_rows, int* out_cols, char* err, size_t err_cap) {
    if (!dest || !out_rows || !out_cols) return -1;
    if (!g_gc_ready) {
        snprintf(err, err_cap, "engine not initialized");
        return -1;
    }
    Config* p = &g_gc_model.config;
    TransformerWeights* w = &g_gc_model.weights;
    const GcWeightInfo* info = NULL;
    for (int i = 0; i < GC_W_COUNT; i++) {
        if (g_gc_weight_table[i].weight_id == weight_id) {
            info = &g_gc_weight_table[i];
            break;
        }
    }
    if (!info) {
        snprintf(err, err_cap, "unknown weight_id");
        return -1;
    }
    int rows = info->rows;
    int cols = info->cols;
    if (r0 < 0 || c0 < 0 || r1 < r0 || c1 < c0 || r1 > rows || c1 > cols) {
        snprintf(err, err_cap, "tile range out of bounds");
        return -1;
    }
    int tr = r1 - r0;
    int tc = c1 - c0;
    if (tr <= 0 || tc <= 0) {
        snprintf(err, err_cap, "empty tile");
        return -1;
    }
    size_t need = (size_t)tr * (size_t)tc;
    if (need > dest_cap / sizeof(float)) {
        snprintf(err, err_cap, "dest too small");
        return -1;
    }
    float* base = gc_weight_base(weight_id, layer, p, w, err, err_cap);
    if (!base) return -1;
    size_t idx = 0;
    for (int r = r0; r < r1; r++) {
        for (int c = c0; c < c1; c++) {
            dest[idx++] = base[(size_t)r * (size_t)cols + (size_t)c];
        }
    }
    *out_rows = tr;
    *out_cols = tc;
    return 0;
}