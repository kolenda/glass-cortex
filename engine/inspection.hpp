#pragma once
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace glasscortex {
enum class Stage { query_rotated, key_rotated, value, attention_probability,
                   mlp_activation, block_output, logits };

// A position refers to an index in the input sequence, including BOS.
// Each capture is scoped to one run. A head index is local to the stage.
struct Target {
    Stage stage;
    int position;
    int layer = -1;
    int head = -1;
    bool operator==(const Target&) const = default;
};

class Capture {
    Target wanted_;
    std::optional<std::vector<float>> values_;
public:
    explicit Capture(Target wanted) : wanted_(wanted) {}

    bool wants(Target actual) const { return wanted_ == actual; }
    void record(Target actual, std::span<const float> row) {
        if (!wants(actual)) return;
        if (values_) throw std::logic_error("duplicate capture");
        if (row.empty()) throw std::invalid_argument("empty capture");
        // Scratch space may be overwritten by the very next operator.
        values_.emplace(row.begin(), row.end());
    }
    const std::vector<float>& values() const {
        if (!values_) throw std::logic_error("capture unavailable");
        return *values_;
    }
};

struct Difference {
    std::vector<double> delta;
    std::optional<double> cosine;
};

// Call only for aligned rows of the same kind and shape.
inline Difference compare(std::span<const float> a, std::span<const float> b) {
    if (a.empty() || a.size() != b.size())
        throw std::invalid_argument("expected non-empty rows of equal size");
    Difference result;
    result.delta.reserve(a.size());
    double aa = 0, ab = 0, bb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        double x = a[i], y = b[i];
        if (!std::isfinite(x) || !std::isfinite(y))
            throw std::invalid_argument("non-finite sample");
        result.delta.push_back(y - x);
        aa += x*x;
        bb += y*y;
        ab += x*y;
    }
    if (aa && bb) result.cosine = ab / (std::sqrt(aa)*std::sqrt(bb));
    return result;
}
} // namespace glasscortex
