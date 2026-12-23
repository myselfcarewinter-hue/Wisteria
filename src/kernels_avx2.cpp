// Compiled with extra -m flags: see CMakeLists.txt.
#include "kernels.h"

#if defined(__x86_64__)
#include <immintrin.h>

namespace wisteria {
namespace {

// 32 products of unsigned u and signed s, summed in groups of 4 -> 8 x int32.
inline __m256i dot_i8_groups(__m256i u, __m256i s) {
    // u8*i8 pairs -> 16 bit, then pairs -> 32 bit. The 16-bit step saturates at
    // 32767; our worst case is 2 * 128 * 127 = 32512, so it never does.
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
}

inline __m256i add_dot_i8(__m256i acc, __m256i u, __m256i s) { return _mm256_add_epi32(acc, dot_i8_groups(u, s)); }
constexpr bool SATURATES = true;   // with u up to 255, the 16-bit sums above would overflow

#include "kernels_x86.inc"

}  // namespace

extern const Kernels KERNELS_AVX2;
const Kernels KERNELS_AVX2{"avx2", dot_f32, axpy, rows<Q8_0>, rows<Q4_0>, rows<Q4_K>,
                       rows<Q6_K>, quantize_act_simd, swiglu_simd, softmax_simd,
                       batch<Q8_0>, batch<Q4_0>, batch<Q4_K>, batch<Q6_K>};

}  // namespace wisteria
#endif
