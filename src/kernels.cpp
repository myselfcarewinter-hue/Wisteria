#include "kernels.h"

#include <cmath>
#include <stdexcept>

namespace wisteria {

static float dot_f32_scalar(const float* a, const float* b, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}
static void axpy_scalar(float* y, float a, const float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) y[i] += a * x[i];
}

static void swiglu_scalar(float* gate, const float* up, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const float g = gate[i];
        gate[i] = g / (1.0f + std::exp(-g)) * up[i];
    }
}
static void softmax_scalar(float* x, size_t n) {
    float mx = x[0];
    for (size_t i = 1; i < n; ++i) mx = x[i] > mx ? x[i] : mx;   // subtracting the max avoids overflow
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) { x[i] = std::exp(x[i] - mx); sum += x[i]; }
    const float inv = 1.0f / sum;
    for (size_t i = 0; i < n; ++i) x[i] *= inv;
}

template <typename Block> constexpr size_t WEIGHTS = QK;
template <> constexpr size_t WEIGHTS<BlockQ4_K> = QK_K;
template <> constexpr size_t WEIGHTS<BlockQ6_K> = QK_K;

template <auto dot, typename Block>
static void rows_scalar(float* Y, const Block* w, size_t rows, const BlockAct* x, size_t n) {
    for (size_t o = 0; o < rows; ++o) Y[o] = dot(w + o * (n / WEIGHTS<Block>), x, n);
}

static constexpr Kernels KERNELS_SCALAR{"scalar", dot_f32_scalar, axpy_scalar, rows_scalar<dot_q8_0>,
                                        rows_scalar<dot_q4_0>, rows_scalar<dot_q4_k>, rows_scalar<dot_q6_k>,
                                        quantize_act, swiglu_scalar, softmax_scalar, nullptr, nullptr, nullptr, nullptr};
extern const Kernels KERNELS_AVX2;
extern const Kernels KERNELS_AVXVNNI;

std::vector<const Kernels*> available_kernels() {
    std::vector<const Kernels*> v{&KERNELS_SCALAR};
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) {
        v.push_back(&KERNELS_AVX2);
        if (__builtin_cpu_supports("avxvnni")) v.push_back(&KERNELS_AVXVNNI);
    }
#endif
    return v;
}

static const Kernels*& current() {
    static const Kernels* k = available_kernels().back();
    return k;
}

const Kernels& kernels() { return *current(); }

void select_kernels(const std::string& name) {
    std::string have;
    for (const Kernels* k : available_kernels()) {
        if (name == k->name) { current() = k; return; }
        have += std::string(" ") + k->name;
    }
    throw std::runtime_error("kernel '" + name + "' is not available on this CPU (have:" + have + ")");
}

}  // namespace wisteria
