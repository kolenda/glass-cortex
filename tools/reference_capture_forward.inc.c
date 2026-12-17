/* Instrumented forward for third_party/llama2.c — independent of production port. */
static int g_ref_skip_embed;
static int g_ref_layer_start;

static void ref_capture_layer(Config* p, RunState* s, float* x, unsigned long long l, int pos) {
    (void)p;
    (void)s;
    (void)x;
    (void)l;
    (void)pos;
}

static float* reference_capture_forward(Transformer* transformer, int token, int pos) {
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    float* x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;

    if (!g_ref_skip_embed) {
        float* content_row = w->token_embedding_table + token * dim;
        memcpy(x, content_row, dim * sizeof(*x));
    }

    unsigned long long l_start = (unsigned long long)g_ref_layer_start;
    for (unsigned long long l = l_start; l < p->n_layers; l++) {
        gc_ins_block_input(l, x);
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim);
        gc_ins_attn_rms(l, s->xb);

        int loff = l * p->seq_len * kv_dim;
        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        matmul(s->q, s->xb, w->wq + l * dim * dim, dim, dim);
        matmul(s->k, s->xb, w->wk + l * dim * kv_dim, dim, kv_dim);
        matmul(s->v, s->xb, w->wv + l * dim * kv_dim, dim, kv_dim);
        gc_ins_q_pre(l, s->q, dim);
        gc_ins_k_pre(l, s->k, kv_dim);
        gc_ins_value(l, s->v, kv_dim);

        for (int i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
            float val = pos * freq;
            float fcr = cosf(val);
            float fci = sinf(val);
            int rotn = i < kv_dim ? 2 : 1;
            for (int v = 0; v < rotn; v++) {
                float* vec = v == 0 ? s->q : s->k;
                float v0 = vec[i];
                float v1 = vec[i + 1];
                vec[i] = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }
        gc_ins_q_post(l, s->q, dim);
        gc_ins_k_post(l, s->k, kv_dim);

        for (int h = 0; h < p->n_heads; h++) {
            float* q = s->q + h * head_size;
            float* att = s->att + h * p->seq_len;
            for (int t = 0; t <= pos; t++) {
                float* k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += q[i] * k[i];
                att[t] = score / sqrtf(head_size);
            }
            gc_ins_attn_row(l, h, 0, att, pos + 1);
            softmax(att, pos + 1);
            gc_ins_attn_row(l, h, 1, att, pos + 1);
            float* xb = s->xb + h * head_size;
            memset(xb, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float* v = s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float a = att[t];
                for (int i = 0; i < head_size; i++) xb[i] += a * v[i];
            }
        }
        gc_ins_head_outputs(l, s->xb, dim);

        matmul(s->xb2, s->xb, w->wo + l * dim * dim, dim, dim);
        gc_ins_attn_proj(l, s->xb2, dim);
        for (int i = 0; i < dim; i++) x[i] += s->xb2[i];
        gc_ins_resid_attn(l, x, dim);

        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim);
        gc_ins_ffn_rms(l, s->xb, dim);
        matmul(s->hb, s->xb, w->w1 + l * dim * hidden_dim, dim, hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + l * dim * hidden_dim, dim, hidden_dim);
        gc_ins_gate(l, s->hb, hidden_dim);
        gc_ins_up(l, s->hb2, hidden_dim);
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= (1.0f / (1.0f + expf(-val)));
            val *= s->hb2[i];
            s->hb[i] = val;
        }
        gc_ins_swiglu(l, s->hb, hidden_dim);
        matmul(s->xb, s->hb, w->w2 + l * dim * hidden_dim, hidden_dim, dim);
        gc_ins_down(l, s->xb, dim);
        for (int i = 0; i < dim; i++) x[i] += s->xb[i];
        gc_ins_block_out(l, x, dim);
        ref_capture_layer(p, s, x, l, pos);
    }

    rmsnorm(x, x, w->rms_final_weight, dim);
    if (g_gc_pos_cap.active) gc_ins_final_rms(x, dim);
    matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);
    if (g_gc_pos_cap.active) gc_ins_logits(s->logits, p->vocab_size);
    return s->logits;
}