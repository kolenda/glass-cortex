#include "../engine/inspection.hpp"
#include <iostream>
#include <limits>

void check(bool ok) {
    if (!ok) throw std::runtime_error("check failed");
}
template<class E, class F> void must_throw(F f) {
    try { f(); } catch (const E&) { return; }
    throw std::runtime_error("expected exception");
}
int main() {
    using namespace glasscortex;
    Target t{Stage::query_rotated, 12, 3, 5};
    Capture a(t), b(t);
    float scratch[]{3, 4};
    a.record({Stage::query_rotated, 12, 3, 6}, scratch);
    a.record({Stage::value, 12, 3, 5}, scratch);
    a.record({Stage::query_rotated, 11, 3, 5}, scratch);
    a.record({Stage::query_rotated, 12, 2, 5}, scratch);
    must_throw<std::logic_error>([&]{ a.values(); });
    a.record(t, scratch);
    scratch[0] = -3;
    b.record(t, scratch);
    check(a.values()[0] == 3);
    must_throw<std::logic_error>([&]{ a.record(t, scratch); });
    auto d = compare(a.values(), b.values());
    check(d.delta == std::vector<double>{-6, 0});
    check(std::abs(d.cosine.value() - .28) < 1e-12);
    check(compare(b.values(), a.values()).delta[0] == 6);
    check(compare(a.values(), a.values()).cosine == 1.);
    float zeros[]{0,0};
    check(!compare(scratch, zeros).cosine);
    must_throw<std::invalid_argument>([&]{ compare(scratch, std::span(zeros, 1)); });
    must_throw<std::invalid_argument>([&]{ compare({}, {}); });
    scratch[0] = std::numeric_limits<float>::infinity();
    must_throw<std::invalid_argument>([&]{ compare(scratch, zeros); });
    std::cout << "PASS capture, isolation, delta, cosine, invalid inputs\n";
}
