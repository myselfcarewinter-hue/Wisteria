#include "kv_cache.h"

#include <stdexcept>

#include "model.h"

namespace wisteria {

KVCache::KVCache(const LlamaConfig& cfg, size_t capacity)
    : n_layers_(cfg.n_layers), kv_dim_((size_t)cfg.n_kv_heads * cfg.head_dim), capacity_(capacity) {
    if (capacity == 0) throw std::runtime_error("KV cache capacity must be at least 1");
    if (capacity > cfg.context_len) throw std::runtime_error("KV cache larger than the model's context length");
    k_.resize(n_layers_ * capacity_ * kv_dim_);
    v_.resize(n_layers_ * capacity_ * kv_dim_);
}

void KVCache::truncate(size_t n) {
    if (n > size_) throw std::runtime_error("KV cache: cannot truncate to more positions than are stored");
    size_ = n;
}

}  // namespace wisteria
