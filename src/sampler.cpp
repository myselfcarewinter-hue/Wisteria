#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace wisteria {

Sampler::Sampler(const SamplerConfig& cfg) : cfg_(cfg), rng_(cfg.seed) {
    // Written so that NaN fails too: every comparison with NaN is false.
    if (!(std::isfinite(cfg.temperature) && cfg.temperature >= 0.0f))
        throw std::runtime_error("temperature must be a finite number >= 0");
    if (cfg.top_k < 0) throw std::runtime_error("top-k must be >= 0 (0 = off)");
    if (!(cfg.top_p > 0.0f && cfg.top_p <= 1.0f)) throw std::runtime_error("top-p must be in (0, 1]");
    if (!(std::isfinite(cfg.repeat_penalty) && cfg.repeat_penalty >= 1.0f))
        throw std::runtime_error("repeat penalty must be a finite number >= 1 (1 = off)");
    if (cfg.repeat_last < 0) throw std::runtime_error("repeat-last must be >= 0");
}

std::vector<TokenProb> Sampler::distribution(const float* logits, size_t n, std::span<const int32_t> history) const {
    if (n == 0) throw std::runtime_error("sampler: no logits");
    // NaN would also break the sort below: a comparator must be a strict weak
    // ordering, and with NaN in the data std::sort is undefined behaviour.
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(logits[i])) throw std::runtime_error("sampler: logits contain NaN or infinity");

    // Repetition penalty (Keskar et al. 2019). Dividing makes a positive logit smaller,
    // but a negative one LARGER, so negative logits are multiplied instead. Each token
    // is penalized once, however often it occurred.
    std::vector<float> changed;
    if (cfg_.repeat_penalty > 1.0f && !history.empty()) {
        const std::span<const int32_t> recent = history.last(std::min(history.size(), (size_t)cfg_.repeat_last));
        std::vector<int32_t> ids(recent.begin(), recent.end());
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        changed.assign(logits, logits + n);
        for (int32_t id : ids) {
            if (id < 0 || (size_t)id >= n) continue;
            if (std::find(exempt_.begin(), exempt_.end(), id) != exempt_.end()) continue;
            float& l = changed[(size_t)id];
            l = l > 0.0f ? l / cfg_.repeat_penalty : l * cfg_.repeat_penalty;
        }
        logits = changed.data();
    }

    auto better = [&](int32_t a, int32_t b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; };

    if (cfg_.temperature == 0.0f) {   // greedy: the limit of softmax as T -> 0
        size_t best = 0;
        for (size_t i = 1; i < n; ++i)
            if (logits[i] > logits[best]) best = i;
        return {{(int32_t)best, 1.0}};
    }

    std::vector<int32_t> order(n);
    std::iota(order.begin(), order.end(), 0);

    // Top-k. partial_sort is O(n log k), much cheaper than sorting all 49152.
    const size_t keep = cfg_.top_k > 0 ? std::min((size_t)cfg_.top_k, n) : n;
    std::partial_sort(order.begin(), order.begin() + (std::ptrdiff_t)keep, order.end(), better);
    order.resize(keep);

    // Softmax of logits / temperature, relative to the best logit so exp() <= 1.
    std::vector<TokenProb> out(keep);
    double sum = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        const double p = std::exp(((double)logits[order[i]] - logits[order[0]]) / cfg_.temperature);
        out[i] = {order[i], p};
        sum += p;
    }

    // Top-p: the shortest prefix whose share of the total reaches p.
    if (cfg_.top_p < 1.0f) {
        const double target = cfg_.top_p * sum;
        double cum = 0.0;
        size_t m = 0;
        while (m < keep && cum < target) cum += out[m++].p;
        out.resize(m);
        sum = cum;
    }
    for (TokenProb& t : out) t.p /= sum;
    return out;
}

int32_t Sampler::sample(const float* logits, size_t n, std::span<const int32_t> history) {
    const std::vector<TokenProb> dist = distribution(logits, n, history);
    if (dist.size() == 1) return dist[0].id;

    // Uniform in [0, 1) from the top 53 bits. We avoid std::uniform_real_
    // distribution because its output differs between standard libraries, while
    // mt19937_64 itself is fully specified: seeds then work everywhere.
    const double u = (double)(rng_() >> 11) * 0x1.0p-53;
    double cum = 0.0;
    for (const TokenProb& t : dist) {
        cum += t.p;
        if (u < cum) return t.id;
    }
    return dist.back().id;   // rounding left cum a hair below 1
}

}  // namespace wisteria
