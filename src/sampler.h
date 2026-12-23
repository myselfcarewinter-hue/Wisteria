// Wisteria - choosing the next token from the logits.
//
// Pipeline (same order as Hugging Face):
//   repetition penalty -> logits / temperature -> keep top_k -> softmax -> keep top_p nucleus
//   -> renormalize -> draw
#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace wisteria {

struct SamplerConfig {
    float temperature = 0.0f;  // 0 = greedy (always the best token); must be >= 0
    int top_k = 0;             // keep the k best tokens; 0 = off
    float top_p = 1.0f;        // keep the smallest set with total probability >= p; 1 = off
    uint64_t seed = 0;         // same seed + same logits = same tokens, on every platform
    float repeat_penalty = 1.0f;   // > 1 makes recently used tokens less likely; 1 = off
    int repeat_last = 64;          // how many tokens back "recently" reaches
};

struct TokenProb {
    int32_t id;
    double p;
};

class Sampler {
public:
    explicit Sampler(const SamplerConfig& cfg);   // throws on nonsensical settings

    // `history`: the text so far, newest token last. Only the repetition penalty looks at it.
    int32_t sample(const float* logits, size_t n, std::span<const int32_t> history = {});

    // Tokens the repetition penalty must not touch. Needed for end-of-turn: it occurs
    // after every answer, and penalizing it would make the model ramble on.
    void never_penalize(std::vector<int32_t> ids) { exempt_ = std::move(ids); }

    // The final distribution sample() draws from, most likely token first.
    // Ties are broken towards the lower token id.
    std::vector<TokenProb> distribution(const float* logits, size_t n, std::span<const int32_t> history = {}) const;

private:
    SamplerConfig cfg_;
    std::mt19937_64 rng_;
    std::vector<int32_t> exempt_;
};

}  // namespace wisteria
