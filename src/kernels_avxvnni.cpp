// Compiled with extra -m flags: see CMakeLists.txt.
#include "kernels.h"

#if defined(__x86_64__)
#include <immintrin.h>

namespace wisteria {
namespace {

// 32 products of unsigned u and signed s, summed in groups of 4 -> 8 x int32.
inline __m256i dot_i8_groups(__m256i u, __m256i s) {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);   // four products summed per lane, in one go
}

inline __m256i add_dot_i8(__m256i acc, __m256i u, __m256i s) { return _mm256_dpbusd_avx_epi32(acc, u, s); }
constexpr bool SATURATES = false;   // sums go straight to 32 bits

#include "kernels_x86.inc"

}  // namespace

extern const Kernels KERNELS_AVXVNNI;
const Kernels KERNELS_AVXVNNI{"avxvnni", dot_f32, axpy, rows<Q8_0>, rows<Q4_0>, rows<Q4_K>,
                       rows<Q6_K>, quantize_act_simd, swiglu_simd, softmax_simd,
                       batch<Q8_0>, batch<Q4_0>, batch<Q4_K>, batch<Q6_K>};

}  // namespace wisteria
#endif
