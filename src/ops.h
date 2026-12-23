// Wisteria - the math kernels of a Llama forward pass.
//
// The hot inner loops (dot products) live in kernels.h, in scalar and SIMD
// versions. This file decides what to compute, in which order, on which thread.
//
// Memory layout convention: everything is ROW-MAJOR and contiguous.
//   activations X: [T rows][n cols]       -> X[t * n + i]
//   weights     W: [out rows][in cols]    -> W[o * in + i]
// GGUF lists a weight's dims as [in, out] (fastest axis first), which is the
// same bytes as a row-major (out, in) matrix - i.e. PyTorch's layout.
#pragma once

#include <cstddef>
#include <vector>

#include "gguf.h"

namespace wisteria::ops {

// Threads used by matmul and attention (default 1, max 64). Not thread-safe:
// call it at startup. With more than 1, only one thread at a time may run a
// model; with 1, any number of threads may (wisteria-perplexity does).
void set_num_threads(size_t n);

// Y[T, out] = X[T, in] @ W[out, in]^T
// ~95% of all inference FLOPs happen here. See ops.cpp for tiling and threads.
void matmul(float* Y, const float* X, const float* W, size_t T, size_t in, size_t out);

// A weight matrix of any supported type: F32, Q8_0, Q4_0, Q4_K or Q6_K. Non-owning.
struct Weight {
    GgmlType type = GgmlType::F32;
    const void* data = nullptr;
    size_t in = 0, out = 0;   // `out` rows of `in` weights
};

// Same product with a possibly quantized W. For quantized types each row of X
// is first rounded to int8, so the inner loop is pure integer arithmetic.
void matmul(float* Y, const float* X, const Weight& W, size_t T);

// Row `row` of W as floats (the token embedding lookup).
void get_row(float* y, const Weight& W, size_t row);

// Y[t] = X[t] / sqrt(mean(X[t]^2) + eps) * weight, for each of T rows of size n.
// Y may alias X (in-place is fine).
void rmsnorm(float* Y, const float* X, const float* weight, size_t T, size_t n, float eps);

// Rotary position embedding, applied in place to T rows of n_heads x head_dim.
// `pairs` says which two elements rotate together. For Llama, the GGUF converter
// reorders the Q/K weights for ADJACENT pairs (x[2i], x[2i+1]); see model.cpp for
// why that is equivalent. For Qwen2 it keeps the original (x[i], x[i + d/2]).
// `table` comes from rope_table and is the same for every layer, for Q and for K,
// so a forward pass computes the sines and cosines once instead of 2 * L times.
enum class RopePairs { Adjacent, Halves };
void rope(float* X, size_t T, size_t n_heads, size_t head_dim, const float* table, RopePairs pairs);

// [T, head_dim]: (cos, sin) of each pair's angle at positions pos0 .. pos0+T-1.
std::vector<float> rope_table(size_t T, size_t head_dim, size_t pos0, float theta);

// Causal grouped-query attention for T new positions, pos0 .. pos0+T-1.
//   Q   [T, n_heads * head_dim]            only the new positions
//   K,V [pos0 + T, n_kv_heads * head_dim]  every position so far (the KV cache)
//   out [T, n_heads * head_dim]
// Query head h reads kv head h / (n_heads / n_kv_heads). No copies of K/V.
// `scratch` must hold at least n_heads * (pos0 + T) floats.
void attention(float* out, const float* Q, const float* K, const float* V, size_t T, size_t pos0, size_t n_heads,
               size_t n_kv_heads, size_t head_dim, float* scratch);

// SwiGLU combine: gate[i] = silu(gate[i]) * up[i], for n values.
void swiglu(float* gate, const float* up, size_t n);

// Every one of T rows of X += b  (a bias)
void add_to_rows(float* X, const float* b, size_t T, size_t n);

// x[i] += y[i]  (the residual connection)
void add_inplace(float* x, const float* y, size_t n);

}  // namespace wisteria::ops
