// Unit tests for the sampler. Logits are log(probability), so every expected
// value below can be worked out by hand.
#include "sampler.h"

#include <cmath>
#include <limits>

#include "check.h"

using namespace wisteria;

// Token ids 0..3 with probabilities .10 .50 .15 .25 -> order by p: 1, 3, 2, 0
static const std::vector<float> L = {std::log(.10f), std::log(.50f), std::log(.15f), std::log(.25f)};

static bool matches(const std::vector<TokenProb>& got, const std::vector<TokenProb>& want) {
    if (got.size() != want.size()) return false;
    for (size_t i = 0; i < got.size(); ++i)
        if (got[i].id != want[i].id || std::abs(got[i].p - want[i].p) > 1e-6) return false;
    return true;
}
static std::vector<TokenProb> dist(float temp, int k, float p, const std::vector<float>& l = L) {
    return Sampler({temp, k, p, 0}).distribution(l.data(), l.size());
}
static std::vector<int32_t> draw(SamplerConfig c, int n) {
    Sampler s(c);
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) out.push_back(s.sample(L.data(), L.size()));
    return out;
}

int main() {
    test_case("temperature 0 is argmax", [] {
        for (int32_t id : draw({0.0f, 0, 1.0f, 7}, 20)) CHECK(id == 1);
    });
    test_case("greedy breaks ties towards the lower id", [] {
        const float tie[] = {0.f, 2.f, 2.f};
        CHECK(Sampler({}).sample(tie, 3) == 1);
    });
    test_case("temperature 1 with no filters is plain softmax", [] {
        CHECK(matches(dist(1, 0, 1), {{1, .50}, {3, .25}, {2, .15}, {0, .10}}));
    });
    test_case("temperature 0.5 squares the probabilities", [] {
        const double z = .25 + .0625 + .0225 + .01;
        CHECK(matches(dist(.5f, 0, 1), {{1, .25 / z}, {3, .0625 / z}, {2, .0225 / z}, {0, .01 / z}}));
    });
    test_case("top-k keeps the k best and renormalizes", [] {
        CHECK(matches(dist(1, 2, 1), {{1, .5 / .75}, {3, .25 / .75}}));
    });
    test_case("top-k larger than the vocabulary keeps everything", [] { CHECK(dist(1, 99, 1).size() == 4); });
    test_case("top-p keeps the smallest prefix reaching p", [] {
        CHECK(matches(dist(1, 0, .6f), {{1, .5 / .75}, {3, .25 / .75}}));   // .50 is short, .75 is enough
        CHECK(dist(1, 0, .8f).size() == 3);
    });
    test_case("a tiny top-p still keeps the best token", [] { CHECK(matches(dist(1, 0, 1e-6f), {{1, 1.0}})); });
    test_case("top-p applies to the renormalized top-k distribution", [] {
        // After top-k=2 token 1 holds .667 >= .6, so it is alone in the nucleus.
        CHECK(matches(dist(1, 2, .6f), {{1, 1.0}}));
    });
    test_case("huge logits do not overflow", [] {
        CHECK(matches(dist(1, 0, 1, {1000.f, 1000.f}), {{0, .5}, {1, .5}}));
    });
    test_case("same seed repeats, different seed differs", [] {
        CHECK(draw({1, 0, 1, 42}, 100) == draw({1, 0, 1, 42}, 100));
        CHECK(draw({1, 0, 1, 42}, 100) != draw({1, 0, 1, 43}, 100));
    });
    test_case("draw frequencies follow the distribution", [] {
        const int n = 100000;
        double count[4] = {};
        for (int32_t id : draw({1, 0, 1, 1}, n)) {
            CHECK(id >= 0 && id < 4);
            if (id >= 0 && id < 4) count[id]++;
            else return;
        }
        const double want[] = {.10, .50, .15, .25};
        for (int i = 0; i < 4; ++i)   // 5 standard deviations
            CHECK(std::abs(count[i] / n - want[i]) < 5 * std::sqrt(want[i] * (1 - want[i]) / n));
    });
    // Repetition penalty: a positive logit is divided by it, a negative one multiplied.
    static const float R[] = {2.f, 1.5f, -1.f, -1.2f};
    static const std::vector<int32_t> seen = {0, 2, 0};
    static const auto penalized = [](float penalty, int last_n, std::vector<int32_t> exempt = {}) {
        Sampler s({1.f, 0, 1.f, 0, penalty, last_n});
        s.never_penalize(std::move(exempt));
        return s.distribution(R, 4, seen);
    };
    test_case("repetition penalty makes seen tokens less likely, each only once", [] {
        // {2/2, 1.5, -1*2, -1.2}; token 0 appears twice but is divided once.
        CHECK(matches(penalized(2.f, 64), dist(1, 0, 1, {1.f, 1.5f, -2.f, -1.2f})));
    });
    test_case("repetition penalty applies to greedy choice too", [] {
        CHECK(Sampler({0.f, 0, 1.f, 0, 2.f, 64}).sample(R, 4, seen) == 1);
        CHECK(Sampler({}).sample(R, 4, seen) == 0);
    });
    test_case("repetition penalty looks back only repeat_last tokens", [] {
        CHECK(matches(penalized(2.f, 1), dist(1, 0, 1, {1.f, 1.5f, -1.f, -1.2f})));
        CHECK(matches(penalized(2.f, 0), dist(1, 0, 1, {2.f, 1.5f, -1.f, -1.2f})));
    });
    test_case("exempt tokens and ids outside the vocabulary are left alone", [] {
        CHECK(matches(penalized(2.f, 64, {0}), dist(1, 0, 1, {2.f, 1.5f, -2.f, -1.2f})));
        const std::vector<int32_t> odd = {-1, 99};
        CHECK(Sampler({0.f, 0, 1.f, 0, 2.f, 64}).sample(R, 4, odd) == 0);
    });
    test_case("bad settings and NaN logits are rejected", [] {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        CHECK_THROWS(Sampler({-1.f, 0, 1.f, 0}));
        CHECK_THROWS(Sampler({nan, 0, 1.f, 0}));
        CHECK_THROWS(Sampler({1.f, -1, 1.f, 0}));
        CHECK_THROWS(Sampler({1.f, 0, 0.f, 0}));
        CHECK_THROWS(Sampler({1.f, 0, 1.5f, 0}));
        CHECK_THROWS(Sampler({1.f, 0, 1.f, 0, 0.5f}));
        CHECK_THROWS(Sampler({1.f, 0, 1.f, 0, nan}));
        CHECK_THROWS(Sampler({1.f, 0, 1.f, 0, 1.1f, -1}));
        const float bad[] = {0.f, nan};
        CHECK_THROWS(Sampler({}).sample(bad, 2));
        CHECK_THROWS(Sampler({1.f, 0, 1.f, 0}).sample(bad, 2));
        CHECK_THROWS(Sampler({}).sample(bad, 0));
    });
    return test_summary();
}
