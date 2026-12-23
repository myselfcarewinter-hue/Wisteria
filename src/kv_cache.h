// Wisteria - key/value cache for incremental decoding.
//
// Why it works: with a causal mask, position s only ever looks at positions
// <= s. Its key and value therefore never change when later tokens arrive, so
// we compute them once and keep them. A new token then costs ONE row through
// every matmul instead of the whole sequence.
//
// What it costs: 2 (K and V) * L * n_kv_heads * head_dim floats per position.
// SmolLM2-135M: 2 * 30 * 3 * 64 * 4 bytes = 45 KiB per token, so 360 MiB for
// the full 8192 context - more than the Q8_0 weights! That is why grouped-query
// attention (3 kv heads instead of 9) matters, and why we size the cache to the
// request instead of always allocating the maximum.
#pragma once

#include <cstddef>
#include <vector>

namespace wisteria {

struct LlamaConfig;

class KVCache {
public:
    // Room for `capacity` positions of a model with this config.
    KVCache(const LlamaConfig& cfg, size_t capacity);

    size_t size() const { return size_; }          // positions stored so far
    size_t capacity() const { return capacity_; }
    size_t bytes() const { return (k_.size() + v_.size()) * sizeof(float); }

    // Forget every position >= n (n <= size()). O(1): nothing is erased, the
    // rows are simply overwritten later.
    void truncate(size_t n);

private:
    friend class LlamaModel;
    float* k(size_t layer) { return k_.data() + layer * capacity_ * kv_dim_; }   // [capacity, kv_dim]
    float* v(size_t layer) { return v_.data() + layer * capacity_ * kv_dim_; }

    size_t n_layers_, kv_dim_, capacity_;
    size_t size_ = 0;
    std::vector<float> k_, v_;
};

}  // namespace wisteria
