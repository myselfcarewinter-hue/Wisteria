// Wisteria - Llama-architecture (and Qwen2) model: config, weights, forward pass.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "gguf.h"
#include "kv_cache.h"
#include "ops.h"
#include "sampler.h"

namespace wisteria {

struct LlamaConfig {
    uint32_t dim = 0;          // D: hidden size
    uint32_t n_layers = 0;     // L
    uint32_t n_heads = 0;      // Hq
    uint32_t n_kv_heads = 0;   // Hkv
    uint32_t head_dim = 0;     // d = D / Hq
    uint32_t ffn_dim = 0;      // F
    uint32_t vocab_size = 0;   // V
    uint32_t context_len = 0;
    float norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    // Qwen2 is Llama plus a bias on Q, K and V, and unpermuted Q/K weights.
    bool qkv_bias = false;
    ops::RopePairs rope_pairs = ops::RopePairs::Adjacent;

    static LlamaConfig from_gguf(const GgufFile& f);
    std::string summary() const;
};

// Non-owning pointers into the memory-mapped GGUF file. The matrices may be
// any type ops::matmul supports, each independently; norms and biases are F32.
struct LayerWeights {
    const float* attn_norm;   // [D]
    ops::Weight wq;          // [Hq*d,  D]   (out, in) row-major
    ops::Weight wk;          // [Hkv*d, D]
    ops::Weight wv;          // [Hkv*d, D]
    ops::Weight wo;          // [D, Hq*d]
    const float *bq = nullptr, *bk = nullptr, *bv = nullptr;   // biases of wq, wk, wv (Qwen2 only)
    const float* ffn_norm;    // [D]
    ops::Weight w_gate;      // [F, D]
    ops::Weight w_up;        // [F, D]
    ops::Weight w_down;      // [D, F]
};

class LlamaModel {
public:
    explicit LlamaModel(const std::string& gguf_path);

    const LlamaConfig& config() const { return cfg_; }
    const GgufFile& gguf() const { return file_; }

    // Run a whole sequence from position 0. Returns logits [T, V], row-major:
    // for each position, a score for every possible next token.
    std::vector<float> forward(const std::vector<int32_t>& tokens) const;

    // Run `tokens` as the continuation of what `cache` already holds, and
    // append their keys/values to it. Returns logits [T, V], or only the last
    // row [1, V] when all_logits is false: generation needs nothing else, and
    // the output head is a big matmul (V = 49152 rows).
    // If this throws, the cache still holds exactly what it held before.
    std::vector<float> forward_cached(const std::vector<int32_t>& tokens, KVCache& cache, bool all_logits) const;

    struct GenerateStats {
        size_t n_prompt = 0, n_generated = 0;
        double prefill_ms = 0;   // prompt -> logits for the first new token
        double decode_ms = 0;    // every model call after that
        size_t n_decode_calls = 0;
        size_t n_drafted = 0, n_accepted = 0;   // speculative decoding: guesses made, guesses that were right
        size_t cache_bytes = 0;
    };

    // Extend `tokens` by up to n_new sampled tokens; stops early when the
    // context is full. on_token (optional) sees each token as soon as it is
    // chosen and returns false to stop (e.g. at end-of-text).
    // use_cache = false re-runs the full sequence every step. It exists only to
    // measure what the cache buys and to check that it changes nothing.
    std::vector<int32_t> generate(std::vector<int32_t> tokens, int n_new, Sampler& sampler,
                                  const std::function<bool(int32_t)>& on_token = {}, GenerateStats* stats = nullptr,
                                  bool use_cache = true) const;

private:
    GgufFile file_;
    LlamaConfig cfg_;
    ops::Weight token_embd_;              // [V, D]
    const float* output_norm_ = nullptr;  // [D]
    ops::Weight output_;                  // [V, D]; == token_embd_ when tied
    std::vector<LayerWeights> layers_;
};

}  // namespace wisteria
