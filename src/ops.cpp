#include "ops.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels.h"
#include "quant.h"
#include "thread_pool.h"

namespace wisteria::ops {

// ----------------------------------------------------------------------------
// Threads
// ----------------------------------------------------------------------------

static std::unique_ptr<ThreadPool>& pool() {
    static auto p = std::make_unique<ThreadPool>(1);
    return p;
}

void set_num_threads(size_t n) {
    if (n < 1 || n > 64) throw std::runtime_error("number of threads must be 1..64");
    if (n != pool()->size()) pool() = std::make_unique<ThreadPool>(n);
}

// Below this many multiply-adds a loop is over in about a microsecond, and
// involving other threads costs more than it saves.
constexpr size_t MIN_PARALLEL_WORK = 1 << 16;

template <typename F>
static void parallel_for(size_t n, size_t chunk, size_t work, const F& f) {
    if (work < MIN_PARALLEL_WORK) f(0, n);
    else pool()->parallel_for(n, chunk, f);
}

// ----------------------------------------------------------------------------
// Matmul
// ----------------------------------------------------------------------------
// Two decisions make this fast:
//
// 1. TILING. The obvious loop finishes one row of X before starting the next,
//    so with T rows it streams the whole weight matrix from RAM T times. We
//    instead take a tile of TILE weight rows (it fits in the L1 cache) and use
//    it for ALL T rows of X before moving on: the matrix is read once. For a
//    prompt (T > 1) this removes most of the memory traffic. For T = 1 it
//    changes nothing.
// 2. THREADS split the OUTPUT rows. Each writes its own part of Y: no locks.
//
// 3. BATCHES. For quantized weights and T >= MIN_BATCH, the batch kernels compute
//    8 outputs for 4 rows of X together (see kernels_x86.inc).
//
// Both kernels add up a dot product in the same order, so the result does not
// depend on T, the tiling or the number of threads - down to the last bit.

constexpr size_t TILE = 16;

template <typename Rows>   // rows(y, t, o, count): y[i] = dot(row t of X, row o + i of W)
static void matmul_tiled(float* Y, size_t T, size_t in, size_t out, const Rows& rows) {
    // About 8 chunks per thread: enough for fast cores to take more of them.
    const size_t per_chunk = out / (8 * pool()->size());
    const size_t chunk = std::max<size_t>(1, per_chunk / TILE) * TILE;
    parallel_for(out, chunk, T * out * in, [&](size_t begin, size_t end) {
        for (size_t tile = begin; tile < end; tile += TILE) {
            const size_t tile_end = std::min(tile + TILE, end);
            for (size_t t = 0; t < T; ++t) rows(Y + t * out + tile, t, tile, tile_end - tile);
        }
    });
}

void matmul(float* Y, const float* X, const float* W, size_t T, size_t in, size_t out) {
    const auto dot = kernels().dot_f32;
    matmul_tiled(Y, T, in, out, [=](float* y, size_t t, size_t o, size_t count) {
        for (size_t i = 0; i < count; ++i) y[i] = dot(X + t * in, W + (o + i) * in, in);
    });
}

[[noreturn]] static void unsupported(GgmlType t) {
    const GgmlTypeTraits* tr = ggml_type_traits(t);
    throw std::runtime_error(std::string("unsupported weight type ") + (tr ? tr->name : "?"));
}

constexpr size_t MIN_BATCH = 4;   // for fewer rows of X, packing the weights costs more than it saves

// One function for all quantized types; only the kernels differ.
template <typename Block>
static void matmul_quantized(float* Y, const float* X, const Weight& W, size_t T,
                             Kernels::Rows<Block> rows, Kernels::Batch<Block> batch) {
    const Block* w = static_cast<const Block*>(W.data);
    const size_t in = W.in, out = W.out, blocks = in / QK;
    const size_t row_len = in / (sizeof(Block) > 100 ? QK_K : QK);   // Blocks per weight row
    const auto quantize_act = kernels().quantize_act;                // each row of X is rounded once, for all outputs

    if (!batch || T < MIN_BATCH) {
        std::vector<BlockAct> xq(T * blocks);
        parallel_for(T, 1, T * in, [&](size_t begin, size_t end) {
            quantize_act(X + begin * in, xq.data() + begin * blocks, (end - begin) * in);
        });
        const BlockAct* x = xq.data();
        matmul_tiled(Y, T, in, out, [=](float* y, size_t t, size_t o, size_t count) {
            rows(y, w + o * row_len, count, x + t * blocks, in);
        });
        return;
    }

    const auto xq = std::make_unique_for_overwrite<BlockActU8[]>(T * blocks);
    parallel_for(T, 1, T * in, [&](size_t begin, size_t end) {
        std::vector<BlockAct> row(blocks);
        for (size_t t = begin; t < end; ++t) {
            quantize_act(X + t * in, row.data(), in);
            for (size_t b = 0; b < blocks; ++b) {
                BlockActU8& u = xq[t * blocks + b];
                u.d = row[b].d;
                u.dsum = row[b].dsum;
                for (size_t i = 0; i < QK; ++i) u.qs[i] = (uint8_t)row[b].qs[i] ^ 0x80;   // + 128
            }
        }
    });
    const size_t chunk = std::max<size_t>(1, out / (8 * pool()->size()) / PANEL_ROWS) * PANEL_ROWS;
    parallel_for(out, chunk, T * out * in, [&](size_t begin, size_t end) {
        thread_local std::vector<float> panel;
        if (panel.size() < panel_floats(in)) panel.resize(panel_floats(in));
        for (size_t o = begin; o < end; o += PANEL_ROWS)
            batch(Y + o, out, w + o * row_len, std::min(PANEL_ROWS, end - o), xq.get(), T, in, panel.data());
    });
}

void matmul(float* Y, const float* X, const Weight& W, size_t T) {
    const Kernels& k = kernels();
    switch (W.type) {
        case GgmlType::F32: matmul(Y, X, static_cast<const float*>(W.data), T, W.in, W.out); return;
        case GgmlType::Q8_0: matmul_quantized<BlockQ8_0>(Y, X, W, T, k.rows_q8_0, k.batch_q8_0); return;
        case GgmlType::Q4_0: matmul_quantized<BlockQ4_0>(Y, X, W, T, k.rows_q4_0, k.batch_q4_0); return;
        case GgmlType::Q4_K: matmul_quantized<BlockQ4_K>(Y, X, W, T, k.rows_q4_k, k.batch_q4_k); return;
        case GgmlType::Q6_K: matmul_quantized<BlockQ6_K>(Y, X, W, T, k.rows_q6_k, k.batch_q6_k); return;
        default: unsupported(W.type);
    }
}

void get_row(float* y, const Weight& W, size_t row) {
    switch (W.type) {
        case GgmlType::F32: std::copy_n(static_cast<const float*>(W.data) + row * W.in, W.in, y); return;
        case GgmlType::Q8_0:
            dequantize_q8_0(static_cast<const BlockQ8_0*>(W.data) + row * (W.in / QK), y, W.in);
            return;
        case GgmlType::Q4_0:
            dequantize_q4_0(static_cast<const BlockQ4_0*>(W.data) + row * (W.in / QK), y, W.in);
            return;
        case GgmlType::Q4_K:
            dequantize_q4_k(static_cast<const BlockQ4_K*>(W.data) + row * (W.in / QK_K), y, W.in);
            return;
        case GgmlType::Q6_K:
            dequantize_q6_k(static_cast<const BlockQ6_K*>(W.data) + row * (W.in / QK_K), y, W.in);
            return;
        default: unsupported(W.type);
    }
}

void rmsnorm(float* Y, const float* X, const float* weight, size_t T, size_t n, float eps) {
    for (size_t t = 0; t < T; ++t) {
        const float* x = X + t * n;
        float* y = Y + t * n;
        // Accumulate in double: a sum of 576+ squares in float loses digits,
        // and this costs nothing next to the matmuls.
        double ss = 0.0;
        for (size_t i = 0; i < n; ++i) ss += (double)x[i] * x[i];
        const float scale = (float)(1.0 / std::sqrt(ss / (double)n + eps));
        for (size_t i = 0; i < n; ++i) y[i] = x[i] * scale * weight[i];
    }
}

std::vector<float> rope_table(size_t T, size_t head_dim, size_t pos0, float theta) {
    const size_t half = head_dim / 2;
    std::vector<float> cs(T * head_dim);
    for (size_t i = 0; i < half; ++i) {
        // Pair i rotates at frequency theta^(-2i/d). Angles are computed in
        // double like the reference: pos * freq reaches ~8000 radians at long
        // context, where float would lose the fractional part.
        const double freq = std::pow((double)theta, -2.0 * (double)i / (double)head_dim);
        for (size_t t = 0; t < T; ++t) {
            const double angle = (double)(pos0 + t) * freq;
            cs[t * head_dim + 2 * i] = (float)std::cos(angle);
            cs[t * head_dim + 2 * i + 1] = (float)std::sin(angle);
        }
    }
    return cs;
}

void rope(float* X, size_t T, size_t n_heads, size_t head_dim, const float* table, RopePairs pairs) {
    const size_t half = head_dim / 2;
    for (size_t t = 0; t < T; ++t) {
        const float* cs = table + t * head_dim;
        for (size_t h = 0; h < n_heads; ++h) {
            float* x = X + (t * n_heads + h) * head_dim;
            if (pairs == RopePairs::Halves) {
                for (size_t i = 0; i < half; ++i) {
                    const float x0 = x[i], x1 = x[i + half], co = cs[2 * i], si = cs[2 * i + 1];
                    x[i] = x0 * co - x1 * si;
                    x[i + half] = x0 * si + x1 * co;
                }
                continue;
            }
            for (size_t i = 0; i < head_dim; i += 2) {
                const float x0 = x[i], x1 = x[i + 1];
                x[i] = x0 * cs[i] - x1 * cs[i + 1];
                x[i + 1] = x0 * cs[i + 1] + x1 * cs[i];
            }
        }
    }
}

void attention(float* out, const float* Q, const float* K, const float* V, size_t T, size_t pos0, size_t n_heads,
               size_t n_kv_heads, size_t head_dim, float* scratch) {
    const size_t group = n_heads / n_kv_heads;
    const size_t q_stride = n_heads * head_dim, kv_stride = n_kv_heads * head_dim;
    const float scale = 1.0f / std::sqrt((float)head_dim);

    const size_t max_keys = pos0 + T;
    const Kernels& kern = kernels();

    // Heads are independent, so they are the unit of parallel work.
    parallel_for(n_heads, 1, n_heads * T * max_keys * head_dim, [&](size_t h_begin, size_t h_end) {
        for (size_t h = h_begin; h < h_end; ++h) {
            const size_t kvh = h / group;   // GQA: several query heads share one kv head
            float* scores = scratch + h * max_keys;
            for (size_t t = 0; t < T; ++t) {
                const float* q = Q + t * q_stride + h * head_dim;
                const size_t n_keys = pos0 + t + 1;   // this position and everything before it

                // Scores against keys up to our own position only. Instead of
                // filling the future with -inf and masking (as the NumPy version
                // does), we simply never compute it: causal masking for free.
                for (size_t s = 0; s < n_keys; ++s)
                    scores[s] = kern.dot_f32(q, K + s * kv_stride + kvh * head_dim, head_dim) * scale;
                kern.softmax(scores, n_keys);

                // Weighted sum of values.
                float* o = out + t * q_stride + h * head_dim;
                std::fill_n(o, head_dim, 0.0f);
                for (size_t s = 0; s < n_keys; ++s)
                    kern.axpy(o, scores[s], V + s * kv_stride + kvh * head_dim, head_dim);
            }
        }
    });
}

void swiglu(float* gate, const float* up, size_t n) {
    // One exp() costs roughly as much as 16 multiply-adds. Chunks are a
    // multiple of 16 floats (64 bytes) so threads rarely share a cache line.
    parallel_for(n, 512, n * 16, [&](size_t b, size_t e) { kernels().swiglu(gate + b, up + b, e - b); });
}

void add_to_rows(float* X, const float* b, size_t T, size_t n) {
    for (size_t t = 0; t < T; ++t) add_inplace(X + t * n, b, n);
}

void add_inplace(float* x, const float* y, size_t n) {
    for (size_t i = 0; i < n; ++i) x[i] += y[i];
}

}  // namespace wisteria::ops
