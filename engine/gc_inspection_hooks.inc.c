/* Included from run_glasscortex.c before forward(). Schema v2: 5×18+2 descriptors. */

typedef struct GcPosCapWriter {
    int active;
    int position;
    float* data;
    int cap_floats;
    GcTensorDesc* desc;
    int desc_count;
    Config* cfg;
} GcPosCapWriter;

static GcPosCapWriter g_gc_pos_cap;

#define GC_INS_GUARD()                                                                            \
    do {                                                                                          \
        if (!g_gc_pos_cap.active || !g_gc_pos_cap.cfg || !g_gc_pos_cap.data) return;             \
    } while (0)

#define GC_INS_STAGES_PER_LAYER 18
#define GC_INS_GLOBAL_SLOTS 2

static int gc_ins_slot_for(int layer, GcStage stage) {
    if (layer < 0) {
        if (stage == GC_STAGE_FINAL_RMSNORM) return GC_INSPECTION_DESC_COUNT - 2;
        if (stage == GC_STAGE_LOGITS) return GC_INSPECTION_DESC_COUNT - 1;
        return -1;
    }
    if (stage < 0 || stage >= GC_INS_STAGES_PER_LAYER) return -1;
    return layer * GC_INS_STAGES_PER_LAYER + (int)stage;
}

static uint32_t gc_ins_layer_bytes(int position) {
    int w = position + 1;
    return (uint32_t)(1252 + 16 * w);
}

uint32_t gc_ins_total_float_count(int position, const Config* cfg) {
    if (position < 0 || !cfg) return 0;
    return (uint32_t)cfg->n_layers * gc_ins_layer_bytes(position) + 64u + (uint32_t)cfg->vocab_size;
}

static int gc_ins_build_plan(const Config* cfg, int position, GcTensorDesc* desc, uint32_t* float_count) {
    const int dim = cfg->dim;
    const int hidden = cfg->hidden_dim;
    const int n_heads = cfg->n_heads;
    const int n_kv = cfg->n_kv_heads;
    const int head_size = dim / n_heads;
    const int w = position + 1;
    const int vocab = cfg->vocab_size;
    uint32_t ofs = 0;
    int slot = 0;

    for (int L = 0; L < cfg->n_layers; L++) {
        struct { GcStage st; int rows; int cols; size_t n; } stages[] = {
            { GC_STAGE_BLOCK_INPUT, dim, 1, (size_t)dim },
            { GC_STAGE_ATTN_RMSNORM, dim, 1, (size_t)dim },
            { GC_STAGE_Q_PRE_ROPE, n_heads, head_size, (size_t)dim },
            { GC_STAGE_K_PRE_ROPE, n_kv, head_size, (size_t)(n_kv * head_size) },
            { GC_STAGE_VALUE, n_kv, head_size, (size_t)(n_kv * head_size) },
            { GC_STAGE_Q_POST_ROPE, n_heads, head_size, (size_t)dim },
            { GC_STAGE_K_POST_ROPE, n_kv, head_size, (size_t)(n_kv * head_size) },
            { GC_STAGE_ATTENTION_SCORES, n_heads, w, (size_t)(n_heads * w) },
            { GC_STAGE_ATTENTION_PROBS, n_heads, w, (size_t)(n_heads * w) },
            { GC_STAGE_HEAD_OUTPUTS, n_heads, head_size, (size_t)dim },
            { GC_STAGE_ATTN_PROJECTION, dim, 1, (size_t)dim },
            { GC_STAGE_RESIDUAL_AFTER_ATTN, dim, 1, (size_t)dim },
            { GC_STAGE_FFN_RMSNORM, dim, 1, (size_t)dim },
            { GC_STAGE_GATE, hidden, 1, (size_t)hidden },
            { GC_STAGE_UP, hidden, 1, (size_t)hidden },
            { GC_STAGE_SWIGLU, hidden, 1, (size_t)hidden },
            { GC_STAGE_DOWN, dim, 1, (size_t)dim },
            { GC_STAGE_BLOCK_OUTPUT, dim, 1, (size_t)dim },
        };
        for (size_t i = 0; i < sizeof(stages) / sizeof(stages[0]); i++) {
            if (slot >= GC_INSPECTION_DESC_COUNT) return -1;
            GcTensorDesc* d = &desc[slot];
            d->stage = (int)stages[i].st;
            d->layer = L;
            d->head = -1;
            d->offset_floats = ofs;
            d->rows = stages[i].rows;
            d->cols = stages[i].cols;
            d->rank = (stages[i].rows > 1 && stages[i].cols > 1) ? 2 : 1;
            ofs += (uint32_t)stages[i].n;
            slot++;
        }
    }
    if (slot + 2 != GC_INSPECTION_DESC_COUNT) return -1;
    desc[slot].stage = GC_STAGE_FINAL_RMSNORM;
    desc[slot].layer = -1;
    desc[slot].head = -1;
    desc[slot].offset_floats = ofs;
    desc[slot].rows = dim;
    desc[slot].cols = 1;
    desc[slot].rank = 1;
    ofs += (uint32_t)dim;
    slot++;
    desc[slot].stage = GC_STAGE_LOGITS;
    desc[slot].layer = -1;
    desc[slot].head = -1;
    desc[slot].offset_floats = ofs;
    desc[slot].rows = vocab;
    desc[slot].cols = 1;
    desc[slot].rank = 1;
    ofs += (uint32_t)vocab;
    slot++;
    if (float_count) *float_count = ofs;
    return slot;
}

static void gc_ins_put(int layer, GcStage stage, const float* src, size_t n_floats) {
    GC_INS_GUARD();
    int slot = gc_ins_slot_for(layer, stage);
    if (slot < 0 || slot >= GC_INSPECTION_DESC_COUNT) return;
    GcTensorDesc* d = &g_gc_pos_cap.desc[slot];
    size_t expect = (size_t)(d->rows * d->cols);
    if (n_floats != expect) return;
    uint32_t off = d->offset_floats;
    if (off + n_floats > (uint32_t)g_gc_pos_cap.cap_floats) return;
    memcpy(g_gc_pos_cap.data + off, src, n_floats * sizeof(float));
}

static void gc_ins_begin(int position, float* data, int cap_floats, GcTensorDesc* desc, Config* cfg) {
    memset(&g_gc_pos_cap, 0, sizeof(g_gc_pos_cap));
    memset(desc, 0, sizeof(GcTensorDesc) * GC_INSPECTION_DESC_COUNT);
    uint32_t need = 0;
    int n = gc_ins_build_plan(cfg, position, desc, &need);
    if (n != GC_INSPECTION_DESC_COUNT || (int)need > cap_floats) {
        memset(&g_gc_pos_cap, 0, sizeof(g_gc_pos_cap));
        return;
    }
    g_gc_pos_cap.active = 1;
    g_gc_pos_cap.position = position;
    g_gc_pos_cap.data = data;
    g_gc_pos_cap.cap_floats = cap_floats;
    g_gc_pos_cap.desc = desc;
    g_gc_pos_cap.desc_count = GC_INSPECTION_DESC_COUNT;
    g_gc_pos_cap.cfg = cfg;
}

static void gc_ins_end(void) {
    memset(&g_gc_pos_cap, 0, sizeof(g_gc_pos_cap));
}

static void gc_ins_block_input(unsigned long long l, float* x) {
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_BLOCK_INPUT, x, (size_t)g_gc_pos_cap.cfg->dim);
}

static void gc_ins_attn_rms(unsigned long long l, float* xb) {
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_ATTN_RMSNORM, xb, (size_t)g_gc_pos_cap.cfg->dim);
}

static void gc_ins_q_pre(unsigned long long l, float* q, int dim) {
    (void)dim;
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_Q_PRE_ROPE, q, (size_t)g_gc_pos_cap.cfg->dim);
}

static void gc_ins_k_pre(unsigned long long l, float* k, int kv_dim) {
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_K_PRE_ROPE, k, (size_t)kv_dim);
}

static void gc_ins_value(unsigned long long l, float* v, int kv_dim) {
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_VALUE, v, (size_t)kv_dim);
}

static void gc_ins_q_post(unsigned long long l, float* q, int dim) {
    (void)dim;
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_Q_POST_ROPE, q, (size_t)g_gc_pos_cap.cfg->dim);
}

static void gc_ins_k_post(unsigned long long l, float* k, int kv_dim) {
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_K_POST_ROPE, k, (size_t)kv_dim);
}

static void gc_ins_attn_row(unsigned long long l, int h, int is_probs, const float* att, int width) {
    if (!g_gc_pos_cap.active) return;
    GcStage st = is_probs ? GC_STAGE_ATTENTION_PROBS : GC_STAGE_ATTENTION_SCORES;
    int slot = gc_ins_slot_for((int)l, st);
    if (slot < 0) return;
    uint32_t base = g_gc_pos_cap.desc[slot].offset_floats;
    uint32_t off = base + (uint32_t)(h * width);
    if (off + (uint32_t)width > (uint32_t)g_gc_pos_cap.cap_floats) return;
    memcpy(g_gc_pos_cap.data + off, att, (size_t)width * sizeof(float));
}

static void gc_ins_head_outputs(unsigned long long l, float* xb, int dim) {
    (void)dim;
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_HEAD_OUTPUTS, xb, (size_t)g_gc_pos_cap.cfg->dim);
}

static void gc_ins_attn_proj(unsigned long long l, float* xb2, int dim) {
    (void)dim;
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_ATTN_PROJECTION, xb2, (size_t)g_gc_pos_cap.cfg->dim);
}

static void gc_ins_resid_attn(unsigned long long l, float* x, int dim) {
    (void)dim;
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_RESIDUAL_AFTER_ATTN, x, (size_t)g_gc_pos_cap.cfg->dim);
}

static void gc_ins_ffn_rms(unsigned long long l, float* xb, int dim) {
    (void)dim;
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_FFN_RMSNORM, xb, (size_t)g_gc_pos_cap.cfg->dim);
}

static void gc_ins_gate(unsigned long long l, float* hb, int hidden) {
    (void)hidden;
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_GATE, hb, (size_t)g_gc_pos_cap.cfg->hidden_dim);
}

static void gc_ins_up(unsigned long long l, float* hb2, int hidden) {
    (void)hidden;
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_UP, hb2, (size_t)g_gc_pos_cap.cfg->hidden_dim);
}

static void gc_ins_swiglu(unsigned long long l, float* hb, int hidden) {
    (void)hidden;
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_SWIGLU, hb, (size_t)g_gc_pos_cap.cfg->hidden_dim);
}

static void gc_ins_down(unsigned long long l, float* xb, int dim) {
    (void)dim;
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_DOWN, xb, (size_t)g_gc_pos_cap.cfg->dim);
}

static void gc_ins_block_out(unsigned long long l, float* x, int dim) {
    (void)dim;
    GC_INS_GUARD();
    gc_ins_put((int)l, GC_STAGE_BLOCK_OUTPUT, x, (size_t)g_gc_pos_cap.cfg->dim);
}

static void gc_ins_final_rms(float* x, int dim) {
    (void)dim;
    GC_INS_GUARD();
    gc_ins_put(-1, GC_STAGE_FINAL_RMSNORM, x, (size_t)g_gc_pos_cap.cfg->dim);
}

static void gc_ins_logits(float* logits, int vocab) {
    (void)vocab;
    GC_INS_GUARD();
    gc_ins_put(-1, GC_STAGE_LOGITS, logits, (size_t)g_gc_pos_cap.cfg->vocab_size);
}