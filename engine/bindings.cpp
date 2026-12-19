#include "glasscortex_api.h"
#include "glasscortex_inspection.h"
#include <cmath>
#include <cstring>
#include <emscripten/bind.h>
#include <unordered_map>
#include <vector>

namespace {

struct RunPayload {
    std::vector<int> ids;
    std::vector<float> logits;
    std::vector<std::vector<float>> attention;
    std::string error;
};

struct AnalyzePayload : RunPayload {
    std::vector<float> blockOutputs;
    std::vector<std::vector<std::vector<float>>> layerAttention;
    std::vector<float> sensitivity;
    int nLayers = 0;
    int dim = 0;
};

struct TensorDescJs {
    int stage = 0;
    int layer = 0;
    int head = 0;
    int offsetFloats = 0;
    int rows = 0;
    int cols = 0;
    int rank = 0;
};

struct SessionPayload {
    double sessionId = 0;
    std::vector<int> ids;
    int schemaVersion = 0;
    int nTokens = 0;
    std::string error;
};

struct CapturePayload {
    int position = 0;
    int schemaVersion = 0;
    int floatCount = 0;
    std::vector<float> values;
    std::vector<TensorDescJs> descriptors;
    std::string error;
};

struct WeightInfoJs {
    int weightId = 0;
    std::string name;
    int rows = 0;
    int cols = 0;
    int perLayer = 0;
    int aliasOf = -1;
};

struct TensorCatalogPayload {
    int tensorDetailApiVersion = 0;
    int dim = 0;
    int hiddenDim = 0;
    int nLayers = 0;
    int nHeads = 0;
    int nKvHeads = 0;
    int vocabSize = 0;
    int seqLen = 0;
    int sharedClassifier = 0;
    std::vector<WeightInfoJs> weights;
    std::string error;
};

struct TilePayload {
    std::vector<float> data;
    int rows = 0;
    int cols = 0;
    std::string error;
};

struct KvSlicePayload {
    std::vector<float> data;
    int rows = 0;
    int cols = 0;
    std::string error;
};

static std::unordered_map<uint64_t, GcSession> g_wasm_sessions;

RunPayload run_prompt_cpp(const std::string& text) {
    RunPayload out;
    GlassCortexRunResult raw{};
    char err[256]{};
    if (glasscortex_run_prompt(text.c_str(), &raw, err, sizeof err) != 0) {
        out.error = err;
        return out;
    }
    out.ids.assign(raw.ids, raw.ids + raw.n_tokens);
    out.logits.assign(raw.logits, raw.logits + raw.vocab_size);
    out.attention.resize((size_t)raw.n_heads);
    for (int h = 0; h < raw.n_heads; ++h) {
        const float* row = raw.last_layer_attention + h * raw.seq_len;
        out.attention[(size_t)h].assign(row, row + raw.n_tokens);
    }
    glasscortex_free_run_result(&raw);
    return out;
}

AnalyzePayload analyze_prompt_cpp(const std::string& text) {
    AnalyzePayload out;
    GlassCortexAnalysis raw{};
    char err[256]{};
    if (glasscortex_analyze_prompt(text.c_str(), &raw, err, sizeof err) != 0) {
        out.error = err;
        return out;
    }
    auto& r = raw.run;
    out.nLayers = r.n_layers;
    out.dim = r.dim;
    out.ids.assign(r.ids, r.ids + r.n_tokens);
    out.logits.assign(r.logits, r.logits + r.vocab_size);
    out.blockOutputs.assign(r.block_outputs, r.block_outputs + (size_t)r.n_layers * (size_t)r.dim);
    out.sensitivity.assign(raw.sensitivity, raw.sensitivity + GLASSCORTEX_SENS_FLOATS);
    out.attention.resize((size_t)r.n_heads);
    const float* last = r.last_layer_attention;
    for (int h = 0; h < r.n_heads; ++h) {
        out.attention[(size_t)h].assign(last + h * r.seq_len, last + h * r.seq_len + r.n_tokens);
    }
    out.layerAttention.resize((size_t)r.n_layers);
    for (int l = 0; l < r.n_layers; ++l) {
        out.layerAttention[(size_t)l].resize((size_t)r.n_heads);
        for (int h = 0; h < r.n_heads; ++h) {
            const float* row = r.all_layer_attention + (l * r.n_heads + h) * r.seq_len;
            out.layerAttention[(size_t)l][(size_t)h].assign(row, row + r.n_tokens);
        }
    }
    glasscortex_free_analysis(&raw);
    return out;
}

SessionPayload open_session_cpp(const std::string& text) {
    SessionPayload out;
    GcSession session{};
    int last = 0;
    char err[256]{};
    if (glasscortex_open_session(text.c_str(), &session, &last, err, sizeof err) != 0) {
        out.error = err;
        return out;
    }
    out.sessionId = (double)session.session_id;
    out.schemaVersion = session.schema_version;
    out.nTokens = session.n_tokens;
    out.ids.assign(session.ids, session.ids + session.n_tokens);
    g_wasm_sessions[session.session_id] = session;
    return out;
}

void close_session_cpp(double sessionId) {
    auto it = g_wasm_sessions.find((uint64_t)sessionId);
    if (it == g_wasm_sessions.end()) return;
    glasscortex_close_session(&it->second);
    g_wasm_sessions.erase(it);
}

CapturePayload capture_position_cpp(double sessionId, int position) {
    CapturePayload out;
    auto it = g_wasm_sessions.find((uint64_t)sessionId);
    if (it == g_wasm_sessions.end()) {
        out.error = "unknown session";
        return out;
    }
    GcPositionCapture cap{};
    char err[256]{};
    if (glasscortex_capture_position(&it->second, position, &cap, err, sizeof err) != 0) {
        out.error = err;
        return out;
    }
    out.position = cap.position;
    out.schemaVersion = cap.schema_version;
    out.floatCount = cap.float_count;
    out.values.assign(cap.data, cap.data + cap.float_count);
  int n_desc = cap.desc_count;
  if (n_desc <= 0 || n_desc > GC_INSPECTION_DESC_COUNT) {
        glasscortex_free_position_capture(&cap);
        out.error = "invalid descriptor count";
        return out;
    }
  for (int i = 0; i < n_desc; i++) {
        const GcTensorDesc& d = cap.desc[i];
        if (d.rows == 0 && d.cols == 0) {
            glasscortex_free_position_capture(&cap);
            out.error = "incomplete descriptors";
            return out;
        }
        TensorDescJs js;
        js.stage = d.stage;
        js.layer = d.layer;
        js.head = d.head;
        js.offsetFloats = (int)d.offset_floats;
        js.rows = d.rows;
        js.cols = d.cols;
        js.rank = d.rank;
        out.descriptors.push_back(js);
    }
    glasscortex_free_position_capture(&cap);
    return out;
}

struct SensStartPayload {
    std::vector<float> sensitivity;
    std::string error;
};

SensStartPayload start_sensitivity_cpp(const std::vector<int>& ids) {
    SensStartPayload out;
    float* sens = nullptr;
    char err[256]{};
    if (glasscortex_start_sensitivity(ids.data(), (int)ids.size(), &sens, err, sizeof err) != 0) {
        out.error = err;
        return out;
    }
    out.sensitivity.assign(sens, sens + GLASSCORTEX_SENS_FLOATS);
    return out;
}

SensStartPayload start_sensitivity_blocks_cpp(const std::vector<int>& ids,
                                              const std::vector<float>& blocks) {
    SensStartPayload out;
    if ((int)blocks.size() < 5 * 64) {
        out.error = "block_outputs too small";
        return out;
    }
    float* sens = nullptr;
    char err[256]{};
    if (glasscortex_start_sensitivity_blocks(ids.data(), (int)ids.size(), blocks.data(), &sens, err,
                                             sizeof err) != 0) {
        out.error = err;
        return out;
    }
    out.sensitivity.assign(sens, sens + GLASSCORTEX_SENS_FLOATS);
    return out;
}

struct SensStepPayload {
    int done = 0;
    std::string error;
};

SensStepPayload step_sensitivity_cpp(int steps) {
    SensStepPayload out;
    int done = 0;
    char err[256]{};
    if (glasscortex_step_sensitivity(steps, &done, err, sizeof err) != 0) {
        out.error = err;
        return out;
    }
    out.done = done;
    return out;
}

void free_sensitivity_job_cpp() { glasscortex_discard_sensitivity_job(); }

std::vector<float> peek_sensitivity_cpp() {
    std::vector<float> out(GLASSCORTEX_SENS_FLOATS);
    if (glasscortex_peek_sensitivity(out.data(), out.size()) != 0) return {};
    return out;
}

TensorCatalogPayload get_tensor_catalog_cpp() {
    TensorCatalogPayload out;
    GcModelConfigView cfg{};
    char err[128]{};
    if (glasscortex_model_config_view(&cfg) != 0) {
        out.error = "engine not initialized";
        return out;
    }
    out.tensorDetailApiVersion = cfg.tensor_detail_api_version;
    out.dim = cfg.dim;
    out.hiddenDim = cfg.hidden_dim;
    out.nLayers = cfg.n_layers;
    out.nHeads = cfg.n_heads;
    out.nKvHeads = cfg.n_kv_heads;
    out.vocabSize = cfg.vocab_size;
    out.seqLen = cfg.seq_len;
    out.sharedClassifier = cfg.shared_classifier;
    GcWeightInfo table[16]{};
    int count = 0;
    if (glasscortex_weight_catalog(table, 16, &count) != 0 || count < 1) {
        out.error = "catalog unavailable";
        return out;
    }
    out.weights.reserve((size_t)count);
    for (int i = 0; i < count; i++) {
        WeightInfoJs w;
        w.weightId = table[i].weight_id;
        w.name = table[i].name ? table[i].name : "";
        w.rows = table[i].rows;
        w.cols = table[i].cols;
        w.perLayer = table[i].per_layer;
        w.aliasOf = table[i].alias_of;
        out.weights.push_back(w);
    }
    (void)err;
    return out;
}

TilePayload read_weight_tile_cpp(int weightId, int layer, int r0, int r1, int c0, int c1) {
    TilePayload out;
    const size_t max_cells = 65536;
    size_t cells = (size_t)std::max(0, r1 - r0) * (size_t)std::max(0, c1 - c0);
    if (cells == 0 || cells > max_cells) {
        out.error = "invalid tile dimensions";
        return out;
    }
    out.data.resize(cells);
    int tr = 0, tc = 0;
    char err[256]{};
    if (glasscortex_read_weight_tile(weightId, layer, r0, r1, c0, c1, out.data.data(), out.data.size() * sizeof(float),
                                     &tr, &tc, err, sizeof err) != 0) {
        out.error = err;
        out.data.clear();
        return out;
    }
    out.rows = tr;
    out.cols = tc;
    return out;
}

KvSlicePayload read_kv_slice_cpp(double sessionId, int layer, int kind, int kvHead, int t0, int t1,
                                 int queryPosition) {
    KvSlicePayload out;
    auto it = g_wasm_sessions.find((uint64_t)sessionId);
    if (it == g_wasm_sessions.end()) {
        out.error = "unknown session";
        return out;
    }
    const GcSession& session = it->second;
    int rows = 0;
    int cols = 0;
    out.data.resize(4096);
    char err[256]{};
    if (glasscortex_read_session_kv(&session, layer, kind, kvHead, t0, t1, queryPosition, out.data.data(),
                                    out.data.size() * sizeof(float), &rows, &cols, err, sizeof err) != 0) {
        out.error = err;
        out.data.clear();
        return out;
    }
    out.data.resize((size_t)rows * (size_t)cols);
    out.rows = rows;
    out.cols = cols;
    return out;
}

struct TxPayload {
    int ok = 0;
    int mutated = 0;
    std::string error;
};

struct LogitsPayload {
    std::vector<float> values;
    std::string error;
};

struct SessionViewPayload {
    int nTokens = 0;
    int kvCapacity = 0;
    int pending = 0;
    int vocabSize = 0;
    std::vector<int> ids;
    std::string error;
};

struct KvHashPayload {
    double hash = 0;
    int bytes = 0;
    std::string error;
};

static GcSession* find_session(double sessionId, std::string* error) {
    auto it = g_wasm_sessions.find((uint64_t)sessionId);
    if (it == g_wasm_sessions.end()) {
        if (error) *error = "unknown session";
        return nullptr;
    }
    return &it->second;
}

SessionPayload open_session_ids_cpp(const std::vector<int>& ids) {
    SessionPayload out;
    GcSession session{};
    int last = 0;
    char err[256]{};
    if (glasscortex_open_session_ids(ids.data(), (int)ids.size(), &session, &last, err, sizeof err) != 0) {
        out.error = err;
        return out;
    }
    out.sessionId = (double)session.session_id;
    out.schemaVersion = session.schema_version;
    out.nTokens = session.n_tokens;
    out.ids.assign(session.ids, session.ids + session.n_tokens);
    g_wasm_sessions[session.session_id] = session;
    return out;
}

TxPayload session_propose_cpp(double sessionId, int tokenId) {
    TxPayload out;
    std::string missing;
    GcSession* session = find_session(sessionId, &missing);
    if (!session) {
        out.error = missing;
        return out;
    }
    char err[256]{};
    if (glasscortex_session_propose(session, tokenId, err, sizeof err) != 0) {
        out.error = err;
        return out;
    }
    out.ok = 1;
    return out;
}

TxPayload session_commit_cpp(double sessionId, int tokenId) {
    TxPayload out;
    std::string missing;
    GcSession* session = find_session(sessionId, &missing);
    if (!session) {
        out.error = missing;
        return out;
    }
    char err[256]{};
    if (glasscortex_session_commit(session, tokenId, err, sizeof err) != 0) {
        out.ok = 0;
        out.mutated = 0;
        out.error = err;
        return out;
    }
    out.ok = 1;
    out.mutated = 0;
    return out;
}

void session_abort_cpp(double sessionId) {
    GcSession* session = find_session(sessionId, nullptr);
    if (!session) return;
    glasscortex_session_abort(session);
}

TxPayload session_uncommit_cpp(double sessionId) {
    TxPayload out;
    std::string missing;
    GcSession* session = find_session(sessionId, &missing);
    if (!session) {
        out.error = missing;
        return out;
    }
    char err[256]{};
    if (glasscortex_session_uncommit(session, err, sizeof err) != 0) {
        out.error = err;
        return out;
    }
    out.ok = 1;
    return out;
}

LogitsPayload session_end_logits_cpp(double sessionId) {
    LogitsPayload out;
    std::string missing;
    GcSession* session = find_session(sessionId, &missing);
    if (!session) {
        out.error = missing;
        return out;
    }
    if (session->vocab_size < 1 || !session->end_logits) {
        out.error = "end logits missing";
        return out;
    }
    out.values.resize((size_t)session->vocab_size);
    char err[256]{};
    int n = glasscortex_session_end_logits(session, out.values.data(), out.values.size(), err, sizeof err);
    if (n < 0) {
        out.values.clear();
        out.error = err;
        return out;
    }
    return out;
}

SessionViewPayload session_view_cpp(double sessionId) {
    SessionViewPayload out;
    std::string missing;
    GcSession* session = find_session(sessionId, &missing);
    if (!session) {
        out.error = missing;
        return out;
    }
    out.nTokens = session->n_tokens;
    out.kvCapacity = session->kv_capacity;
    out.pending = session->pending;
    out.vocabSize = session->vocab_size;
    if (session->ids && session->n_tokens > 0) {
        out.ids.assign(session->ids, session->ids + session->n_tokens);
    }
    return out;
}

KvHashPayload session_kv_hash_cpp(double sessionId) {
    KvHashPayload out;
    std::string missing;
    GcSession* session = find_session(sessionId, &missing);
    if (!session) {
        out.error = missing;
        return out;
    }
    out.hash = (double)glasscortex_session_kv_hash(session);
    out.bytes = glasscortex_session_kv_bytes(session);
    return out;
}

double fp32_op_cpp(const std::string& op, double a, double b) {
    float x = (float)a;
    float y = (float)b;
    if (op == "exp") return (double)expf(x);
    if (op == "sqrt") return (double)sqrtf(x);
    if (op == "pow") return (double)powf(x, y);
    if (op == "sin") return (double)sinf(x);
    if (op == "cos") return (double)cosf(x);
    if (op == "fround") return (double)nearbyintf(x);
    return 0.0;
}

} // namespace

EMSCRIPTEN_BINDINGS(glasscortex) {
    emscripten::register_vector<int>("VectorInt");
    emscripten::register_vector<float>("VectorFloat");
    emscripten::register_vector<std::vector<float>>("VectorVectorFloat");
    emscripten::function("initEngine", +[](uintptr_t modelPtr, size_t modelLen, uintptr_t tokPtr, size_t tokLen) {
        char err[256]{};
        int rc = glasscortex_init(reinterpret_cast<const uint8_t*>(modelPtr), modelLen,
                                  reinterpret_cast<const uint8_t*>(tokPtr), tokLen, err, sizeof err);
        if (rc != 0) return std::string(err);
        return std::string();
    });
    emscripten::function("maxSeqLen", +[]() { return glasscortex_max_seq_len(); });
    emscripten::function("decodeToken", +[](int prev, int id) {
        return std::string(glasscortex_decode_token(prev, id));
    });
    emscripten::function("runPrompt", &run_prompt_cpp);
    emscripten::function("analyzePrompt", &analyze_prompt_cpp);
    emscripten::function("openSession", &open_session_cpp);
    emscripten::function("openSessionIds", &open_session_ids_cpp);
    emscripten::function("closeSession", &close_session_cpp);
    emscripten::function("sessionPropose", &session_propose_cpp);
    emscripten::function("sessionCommit", &session_commit_cpp);
    emscripten::function("sessionAbort", &session_abort_cpp);
    emscripten::function("sessionUncommit", &session_uncommit_cpp);
    emscripten::function("sessionEndLogits", &session_end_logits_cpp);
    emscripten::function("sessionView", &session_view_cpp);
    emscripten::function("sessionKvHash", &session_kv_hash_cpp);
    emscripten::function("sessionLimit", +[]() { return glasscortex_session_limit(); });
    emscripten::function("forwardCount", +[]() { return glasscortex_forward_count(); });
    emscripten::function("kvRestoreCount", +[]() { return glasscortex_kv_restore_count(); });
    emscripten::function("liveSessionCount", +[]() { return (int)g_wasm_sessions.size(); });
    emscripten::function("capturePosition", &capture_position_cpp);
    emscripten::function("getTensorCatalog", &get_tensor_catalog_cpp);
    emscripten::function("readWeightTile", &read_weight_tile_cpp);
    emscripten::function("readKvSlice", &read_kv_slice_cpp);
    emscripten::function("fp32Op", &fp32_op_cpp);
    emscripten::function("startSensitivity", &start_sensitivity_cpp);
    emscripten::function("startSensitivityBlocks", &start_sensitivity_blocks_cpp);
    emscripten::function("stepSensitivity", &step_sensitivity_cpp);
    emscripten::function("freeSensitivity", &free_sensitivity_job_cpp);
    emscripten::function("peekSensitivity", &peek_sensitivity_cpp);
    emscripten::function("shutdownEngine", +[]() {
        for (auto& kv : g_wasm_sessions) glasscortex_close_session(&kv.second);
        g_wasm_sessions.clear();
        glasscortex_shutdown();
    });

    emscripten::value_object<RunPayload>("RunPayload")
        .field("ids", &RunPayload::ids)
        .field("logits", &RunPayload::logits)
        .field("attention", &RunPayload::attention)
        .field("error", &RunPayload::error);

    emscripten::register_vector<std::vector<std::vector<float>>>("VectorVectorVectorFloat");

    emscripten::value_object<AnalyzePayload>("AnalyzePayload")
        .field("ids", &AnalyzePayload::ids)
        .field("logits", &AnalyzePayload::logits)
        .field("attention", &AnalyzePayload::attention)
        .field("blockOutputs", &AnalyzePayload::blockOutputs)
        .field("layerAttention", &AnalyzePayload::layerAttention)
        .field("sensitivity", &AnalyzePayload::sensitivity)
        .field("nLayers", &AnalyzePayload::nLayers)
        .field("dim", &AnalyzePayload::dim)
        .field("error", &AnalyzePayload::error);

    emscripten::value_object<TensorDescJs>("TensorDescJs")
        .field("stage", &TensorDescJs::stage)
        .field("layer", &TensorDescJs::layer)
        .field("head", &TensorDescJs::head)
        .field("offsetFloats", &TensorDescJs::offsetFloats)
        .field("rows", &TensorDescJs::rows)
        .field("cols", &TensorDescJs::cols)
        .field("rank", &TensorDescJs::rank);

    emscripten::register_vector<TensorDescJs>("VectorTensorDescJs");

    emscripten::value_object<SessionPayload>("SessionPayload")
        .field("sessionId", &SessionPayload::sessionId)
        .field("ids", &SessionPayload::ids)
        .field("schemaVersion", &SessionPayload::schemaVersion)
        .field("nTokens", &SessionPayload::nTokens)
        .field("error", &SessionPayload::error);

    emscripten::value_object<CapturePayload>("CapturePayload")
        .field("position", &CapturePayload::position)
        .field("schemaVersion", &CapturePayload::schemaVersion)
        .field("floatCount", &CapturePayload::floatCount)
        .field("values", &CapturePayload::values)
        .field("descriptors", &CapturePayload::descriptors)
        .field("error", &CapturePayload::error);

    emscripten::value_object<SensStartPayload>("SensStartPayload")
        .field("sensitivity", &SensStartPayload::sensitivity)
        .field("error", &SensStartPayload::error);

    emscripten::value_object<SensStepPayload>("SensStepPayload")
        .field("done", &SensStepPayload::done)
        .field("error", &SensStepPayload::error);

    emscripten::value_object<WeightInfoJs>("WeightInfoJs")
        .field("weightId", &WeightInfoJs::weightId)
        .field("name", &WeightInfoJs::name)
        .field("rows", &WeightInfoJs::rows)
        .field("cols", &WeightInfoJs::cols)
        .field("perLayer", &WeightInfoJs::perLayer)
        .field("aliasOf", &WeightInfoJs::aliasOf);

    emscripten::register_vector<WeightInfoJs>("VectorWeightInfoJs");

    emscripten::value_object<TensorCatalogPayload>("TensorCatalogPayload")
        .field("tensorDetailApiVersion", &TensorCatalogPayload::tensorDetailApiVersion)
        .field("dim", &TensorCatalogPayload::dim)
        .field("hiddenDim", &TensorCatalogPayload::hiddenDim)
        .field("nLayers", &TensorCatalogPayload::nLayers)
        .field("nHeads", &TensorCatalogPayload::nHeads)
        .field("nKvHeads", &TensorCatalogPayload::nKvHeads)
        .field("vocabSize", &TensorCatalogPayload::vocabSize)
        .field("seqLen", &TensorCatalogPayload::seqLen)
        .field("sharedClassifier", &TensorCatalogPayload::sharedClassifier)
        .field("weights", &TensorCatalogPayload::weights)
        .field("error", &TensorCatalogPayload::error);

    emscripten::value_object<TilePayload>("TilePayload")
        .field("data", &TilePayload::data)
        .field("rows", &TilePayload::rows)
        .field("cols", &TilePayload::cols)
        .field("error", &TilePayload::error);

    emscripten::value_object<KvSlicePayload>("KvSlicePayload")
        .field("data", &KvSlicePayload::data)
        .field("rows", &KvSlicePayload::rows)
        .field("cols", &KvSlicePayload::cols)
        .field("error", &KvSlicePayload::error);

    emscripten::value_object<TxPayload>("TxPayload")
        .field("ok", &TxPayload::ok)
        .field("mutated", &TxPayload::mutated)
        .field("error", &TxPayload::error);

    emscripten::value_object<LogitsPayload>("LogitsPayload")
        .field("values", &LogitsPayload::values)
        .field("error", &LogitsPayload::error);

    emscripten::value_object<SessionViewPayload>("SessionViewPayload")
        .field("nTokens", &SessionViewPayload::nTokens)
        .field("kvCapacity", &SessionViewPayload::kvCapacity)
        .field("pending", &SessionViewPayload::pending)
        .field("vocabSize", &SessionViewPayload::vocabSize)
        .field("ids", &SessionViewPayload::ids)
        .field("error", &SessionViewPayload::error);

    emscripten::value_object<KvHashPayload>("KvHashPayload")
        .field("hash", &KvHashPayload::hash)
        .field("bytes", &KvHashPayload::bytes)
        .field("error", &KvHashPayload::error);
}