#include "../engine/glasscortex_api.h"
#include "../engine/glasscortex_inspection.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static constexpr uint32_t REF_MAGIC = 0x47435246u;

static bool tol(float a, float b) {
    return std::fabs(a - b) <= 1e-4f + 1e-4f * std::fabs(b);
}

static std::vector<uint8_t> readFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("open failed: " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct RefCapture {
    GcPositionCapture cap{};
};

static RefCapture loadRefBinary(const std::vector<uint8_t>& blob) {
    if (blob.size() < 20) throw std::runtime_error("ref blob too small");
    size_t o = 0;
    auto take32 = [&](int32_t& out) {
        if (o + 4 > blob.size()) throw std::runtime_error("truncated ref");
        std::memcpy(&out, blob.data() + o, 4);
        o += 4;
    };
    uint32_t magic = 0;
    std::memcpy(&magic, blob.data() + o, 4);
    o += 4;
    require(magic == REF_MAGIC, "bad ref magic");
    int32_t ver = 0, pos = 0, fc = 0, dc = 0;
    take32(ver);
    take32(pos);
    take32(fc);
    take32(dc);
    require(ver == GC_INSPECTION_SCHEMA_VERSION, "ref schema mismatch");
    require(dc == GC_INSPECTION_DESC_COUNT, "ref desc count");
    RefCapture out;
    out.cap.schema_version = ver;
    out.cap.position = pos;
    out.cap.float_count = fc;
    out.cap.desc_count = dc;
    if (o + sizeof(GcTensorDesc) * (size_t)dc > blob.size()) throw std::runtime_error("ref desc truncated");
    std::memcpy(out.cap.desc, blob.data() + o, sizeof(GcTensorDesc) * (size_t)dc);
    o += sizeof(GcTensorDesc) * (size_t)dc;
    if (o + sizeof(float) * (size_t)fc > blob.size()) throw std::runtime_error("ref data truncated");
    out.cap.data = (float*)malloc(sizeof(float) * (size_t)fc);
    require(out.cap.data != nullptr, "malloc ref data");
    std::memcpy(out.cap.data, blob.data() + o, sizeof(float) * (size_t)fc);
    return out;
}

static std::vector<uint8_t> runReferenceExe(const std::string& refExe, const std::string& root,
                                            const std::string& prompt, int pos) {
    const std::string model = (std::filesystem::path(root) / "public/models/stories260K/stories260K.bin").string();
    const std::string tok = (std::filesystem::path(root) / "public/models/stories260K/tok512.bin").string();
    std::ostringstream cmd;
#ifdef _WIN32
    cmd << "cmd /c \"" << refExe << " --model " << model << " --tok " << tok << " --prompt \"" << prompt << "\" --pos "
        << pos << "\"";
#else
    cmd << refExe << " --model " << model << " --tok " << tok << " --prompt '" << prompt << "' --pos " << pos;
#endif
#ifdef _WIN32
    FILE* pipe = _popen(cmd.str().c_str(), "rb");
#else
    FILE* pipe = popen(cmd.str().c_str(), "rb");
#endif
    if (!pipe) throw std::runtime_error("reference process failed to start");
    std::vector<uint8_t> out;
    char buf[4096];
    while (true) {
        size_t n = fread(buf, 1, sizeof(buf), pipe);
        if (n > 0) out.insert(out.end(), buf, buf + n);
        if (n < sizeof(buf)) break;
    }
#ifdef _WIN32
    int code = _pclose(pipe);
#else
    int code = pclose(pipe);
#endif
    if (code != 0) throw std::runtime_error("reference exit nonzero");
    return out;
}

static void validateDescriptors(const GcPositionCapture& cap) {
    require(cap.desc_count == GC_INSPECTION_DESC_COUNT, "desc_count");
    require(cap.schema_version == GC_INSPECTION_SCHEMA_VERSION, "schema");
    uint32_t end = 0;
    for (int i = 0; i < GC_INSPECTION_DESC_COUNT; i++) {
        const GcTensorDesc& d = cap.desc[i];
        require(d.rows > 0 && d.cols > 0, "empty shape");
        require(d.head == -1, "head must be -1 in v2");
        require(d.offset_floats >= end, "overlapping offsets");
        size_t n = (size_t)(d.rows * d.cols);
        end = d.offset_floats + (uint32_t)n;
    }
    require(end == (uint32_t)cap.float_count, "float_count tail");
}

static void compareCaptures(const GcPositionCapture& port, const GcPositionCapture& ref) {
    validateDescriptors(port);
    validateDescriptors(ref);
    require(port.float_count == ref.float_count, "float_count mismatch");
    for (int i = 0; i < GC_INSPECTION_DESC_COUNT; i++) {
        const GcTensorDesc& a = port.desc[i];
        const GcTensorDesc& b = ref.desc[i];
        require(a.stage == b.stage && a.layer == b.layer, "desc meta mismatch");
        require(a.rows == b.rows && a.cols == b.cols, "desc shape mismatch");
        require(a.offset_floats == b.offset_floats, "desc offset mismatch");
    }
    for (int i = 0; i < port.float_count; i++) {
        if (!std::isfinite(port.data[i]) || !std::isfinite(ref.data[i])) {
            throw std::runtime_error("non-finite capture value");
        }
        if (!tol(port.data[i], ref.data[i])) {
            throw std::runtime_error(std::string("tensor mismatch at float ") + std::to_string(i));
        }
    }
}

static GcPositionCapture portCapture(const char* prompt, int position) {
    GcSession session{};
    char err[256]{};
    int last = 0;
    require(glasscortex_open_session(prompt, &session, &last, err, sizeof err) == 0, err);
    GcPositionCapture cap{};
    require(glasscortex_capture_position(&session, position, &cap, err, sizeof err) == 0, err);
    glasscortex_close_session(&session);
    return cap;
}

static void testLogitsVsRunPrompt(const char* prompt, int pos) {
    char err[256]{};
    GlassCortexRunResult run{};
    require(glasscortex_run_prompt(prompt, &run, err, sizeof err) == 0, err);
    require(pos >= 0 && pos < run.n_tokens, "pos range");
    GcPositionCapture cap = portCapture(prompt, pos);
    const GcTensorDesc& logitDesc = cap.desc[GC_INSPECTION_DESC_COUNT - 1];
    require(logitDesc.stage == GC_STAGE_LOGITS, "logits stage");
    for (int i = 0; i < run.vocab_size; i++) {
        float a = cap.data[logitDesc.offset_floats + (uint32_t)i];
        require(tol(a, run.logits[i]), "logits vs capture");
    }
    GlassCortexRunResult run2{};
    require(glasscortex_run_prompt(prompt, &run2, err, sizeof err) == 0, err);
    for (int i = 0; i < run.vocab_size; i++) {
        require(run.logits[i] == run2.logits[i], "capture must not change forward logits");
    }
    glasscortex_free_run_result(&run);
    glasscortex_free_run_result(&run2);
    glasscortex_free_position_capture(&cap);
}

static int run_catalog_test(const std::string& modelPath, const std::string& tokPath) {
    auto model = readFile(modelPath);
    auto tok = readFile(tokPath);
    char err[256]{};
    require(glasscortex_init(model.data(), model.size(), tok.data(), tok.size(), err, sizeof err) == 0, err);

    GcModelConfigView cfg{};
    require(glasscortex_model_config_view(&cfg) == 0, "model_config_view");
    require(cfg.tensor_detail_api_version == GC_TENSOR_DETAIL_API_VERSION, "tensor_detail_api_version");
    require(cfg.dim == 64 && cfg.n_layers == 5 && cfg.vocab_size == 512, "config dims");
    require(cfg.shared_classifier == 1, "shared_classifier");

    GcWeightInfo infos[16]{};
    int n = 0;
    require(glasscortex_weight_catalog(infos, 16, &n) == 0, "weight_catalog");
    require(n == 12, "12 weights in catalog");
    bool aliasOk = false;
  for (int i = 0; i < n; i++) {
    if (infos[i].weight_id == 1 && infos[i].alias_of == 0) aliasOk = true;
  }
    require(aliasOk, "wcls aliases embed");

    float tile[64]{};
    int outR = 0, outC = 0;
    require(glasscortex_read_weight_tile(0, 0, 0, 1, 0, 64, tile, sizeof(tile), &outR, &outC, err, sizeof err) == 0,
            err);
    require(outR == 1 && outC == 64, "embed row shape");
    float tile2[64]{};
    require(glasscortex_read_weight_tile(0, 0, 0, 1, 0, 32, tile2, sizeof(tile2), &outR, &outC, err, sizeof err) == 0,
            err);
    require(outC == 32, "partial cols");

    GcSession session{};
    const char* dog = "Once upon a time there was a little dog.";
    require(glasscortex_open_session(dog, &session, nullptr, err, sizeof err) == 0, err);
    int p = 5;
    float kv[16]{};
    require(glasscortex_read_session_kv(&session, 0, 0, 0, 0, 1, p, kv, sizeof kv, &outR, &outC, err, sizeof err) == 0,
            err);
    require(glasscortex_read_session_kv(&session, 0, 0, 0, p + 2, p + 3, p, kv, sizeof kv, &outR, &outC, err,
                                        sizeof err) != 0,
            "t>p must fail");
    glasscortex_close_session(&session);
    glasscortex_shutdown();
    std::cout << "PASS catalog kv weights\n";
    return 0;
}

int main(int argc, char** argv) {
    try {
        for (int i = 1; i < argc; i++) {
            if (std::strcmp(argv[i], "--test-catalog") == 0) {
                std::string weights, tok;
                for (int j = 1; j < argc; j++) {
                    if (std::strcmp(argv[j], "--weights") == 0 && j + 1 < argc) weights = argv[j + 1];
                    if (std::strcmp(argv[j], "--tok") == 0 && j + 1 < argc) tok = argv[j + 1];
                }
                if (weights.empty()) weights = "../public/models/stories260K/stories260K.bin";
                if (tok.empty()) tok = "../public/models/stories260K/tok512.bin";
                return run_catalog_test(weights, tok);
            }
        }

        std::string root = argc > 1 ? argv[1] : ".";
        std::string refExe = argc > 2 ? argv[2] : (root + "/build-native/gc_tensor_reference.exe");
        auto model = readFile(root + "/public/models/stories260K/stories260K.bin");
        auto tok = readFile(root + "/public/models/stories260K/tok512.bin");
        char err[256]{};
        require(glasscortex_init(model.data(), model.size(), tok.data(), tok.size(), err, sizeof err) == 0, err);

        const char* dog = "Once upon a time there was a little dog.";
        const char* cat = "Once upon a time there was a little cat.";

        for (int pos : {0, 1, 11}) {
            GcPositionCapture port = portCapture(dog, pos);
            auto refBlob = runReferenceExe(refExe, root, dog, pos);
            RefCapture ref = loadRefBinary(refBlob);
            compareCaptures(port, ref.cap);
            validateDescriptors(port);
            glasscortex_free_position_capture(&port);
            free(ref.cap.data);
            std::cout << "PASS dog p=" << pos << " ref 92 tensors\n";
        }

        testLogitsVsRunPrompt(dog, 11);
        std::cout << "PASS logits agreement capture OFF path\n";

        GcSession a{}, b{};
        require(glasscortex_open_session(dog, &a, nullptr, err, sizeof err) == 0, err);
        require(glasscortex_open_session(cat, &b, nullptr, err, sizeof err) == 0, err);
        require(a.n_tokens != b.n_tokens || a.ids[10] != b.ids[10], "A/B should differ");
        glasscortex_close_session(&a);
        glasscortex_close_session(&b);
        std::cout << "PASS session isolation\n";

        glasscortex_shutdown();
        std::cout << "PASS capture_native all\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << "\n";
        return 1;
    }
}