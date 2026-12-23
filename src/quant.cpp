#include "quant.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <vector>

namespace wisteria {

// ----------------------------------------------------------------------------
// Half precision:  1 sign | 5 exponent (bias 15) | 10 mantissa
// ----------------------------------------------------------------------------

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1F, man = h & 0x3FF;
    if (exp == 0) {   // zero or subnormal: value = man * 2^-24, exact in float
        const float v = (float)man * 0x1.0p-24f;
        return std::bit_cast<float>(std::bit_cast<uint32_t>(v) | sign);
    }
    if (exp == 31) return std::bit_cast<float>(sign | 0x7F800000u | (man << 13));   // inf / NaN
    return std::bit_cast<float>(sign | ((exp + 112) << 23) | (man << 13));          // re-bias 15 -> 127
}

uint16_t fp32_to_fp16(float f) {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint16_t sign = (uint16_t)((bits >> 16) & 0x8000);
    const uint32_t a = bits & 0x7FFFFFFF;                       // |f|
    if (a > 0x7F800000) return sign | 0x7E00;                   // NaN
    if (a >= 0x477FF000) return sign | 0x7C00;                  // >= 65520 rounds to infinity
    if (a < 0x38800000) {                                       // < 2^-14: subnormal result
        // Floats near 0.5 are spaced exactly 2^-24 apart, the fp16 subnormal
        // step, so this addition makes the FPU do the rounding for us.
        const float r = std::bit_cast<float>(a) + 0.5f;
        return sign | (uint16_t)(std::bit_cast<uint32_t>(r) - std::bit_cast<uint32_t>(0.5f));
    }
    const uint32_t v = a - (112u << 23);                        // re-bias 127 -> 15
    return sign | (uint16_t)((v + 0xFFF + ((v >> 13) & 1)) >> 13);   // drop 13 bits, ties to even
}

// The dot products convert one scale per 32 weights. A 256 KiB lookup table
// makes that a single load. (Milestone 5 can use the F16C instruction.)
static const std::vector<float> FP16_TABLE = [] {
    std::vector<float> t(65536);
    for (uint32_t h = 0; h < 65536; ++h) t[h] = fp16_to_fp32((uint16_t)h);
    return t;
}();

// ----------------------------------------------------------------------------
// Quantize
// ----------------------------------------------------------------------------

// Not std::round: MinGW's returns 1 for 0.49999997, because it computes
// ceil(x) - x, which rounds to exactly 0.5. Here v - t is always exact.
static inline int round_half_away(float v) {
    const int t = (int)v;   // truncates towards zero
    const float cut = v - (float)t;
    return t + (cut >= 0.5f) - (cut <= -0.5f);
}

// Symmetric int8: map [-amax, amax] to [-127, 127]. Returns the scale.
static float quantize_block_i8(const float* x, int8_t* qs) {
    float amax = 0.0f;
    for (size_t i = 0; i < QK; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    for (size_t i = 0; i < QK; ++i) qs[i] = (int8_t)round_half_away(x[i] * id);
    return d;
}

void quantize_q8_0(const float* x, BlockQ8_0* y, size_t n) {
    for (size_t b = 0; b < n / QK; ++b) y[b].d = fp32_to_fp16(quantize_block_i8(x + b * QK, y[b].qs));
}

void quantize_act(const float* x, BlockAct* y, size_t n) {
    for (size_t b = 0; b < n / QK; ++b) {
        y[b].d = quantize_block_i8(x + b * QK, y[b].qs);
        int32_t sum = 0;
        for (int8_t q : y[b].qs) sum += q;
        y[b].dsum = y[b].d * (float)sum;
    }
}

void quantize_q4_0(const float* x, BlockQ4_0* y, size_t n) {
    for (size_t b = 0; b < n / QK; ++b, x += QK) {
        // Four bits hold -8..7, which is lopsided. The trick: choose the SIGN of
        // d so that the largest-magnitude weight lands exactly on -8. The most
        // important weight is then represented (almost) exactly.
        float mx = x[0];
        for (size_t i = 1; i < QK; ++i)
            if (std::fabs(x[i]) > std::fabs(mx)) mx = x[i];
        const float d = mx / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = fp32_to_fp16(d);
        // +8 shifts to 0..15, +0.5 and truncation round to nearest. A weight at
        // the opposite extreme would become 16, hence the clamp.
        // Must be float with a separately rounded product, like ggml: in double
        // or with a fused multiply-add, values sitting on a rounding boundary
        // go the other way. This file is built with -ffp-contract=off for that.
        auto q = [&](float v) { return (uint8_t)std::min(15, (int)(v * id + 8.5f)); };
        for (size_t j = 0; j < QK / 2; ++j) y[b].qs[j] = (uint8_t)(q(x[j]) | (q(x[j + QK / 2]) << 4));
    }
}

// ----------------------------------------------------------------------------
// Dequantize
// ----------------------------------------------------------------------------

void dequantize_q8_0(const BlockQ8_0* x, float* y, size_t n) {
    for (size_t b = 0; b < n / QK; ++b) {
        const float d = FP16_TABLE[x[b].d];
        for (size_t i = 0; i < QK; ++i) y[b * QK + i] = d * x[b].qs[i];
    }
}

void dequantize_q4_0(const BlockQ4_0* x, float* y, size_t n) {
    for (size_t b = 0; b < n / QK; ++b) {
        const float d = FP16_TABLE[x[b].d];
        for (size_t j = 0; j < QK / 2; ++j) {
            y[b * QK + j] = d * (float)((x[b].qs[j] & 0x0F) - 8);
            y[b * QK + j + QK / 2] = d * (float)((x[b].qs[j] >> 4) - 8);
        }
    }
}

// ----------------------------------------------------------------------------
// Dot products:  sum_blocks  d_w * d_x * sum_i( qw[i] * qx[i] )
// ----------------------------------------------------------------------------
// The inner sum is all integers: at most 32 * 127 * 127 = 516128 per block, so
// int32 is safe. Only two float multiplications per 32 weights.

float dot_q8_0(const BlockQ8_0* w, const BlockAct* x, size_t n) {
    float acc = 0.0f;
    for (size_t b = 0; b < n / QK; ++b) {
        int32_t s = 0;
        for (size_t i = 0; i < QK; ++i) s += (int32_t)w[b].qs[i] * x[b].qs[i];
        acc += FP16_TABLE[w[b].d] * x[b].d * (float)s;
    }
    return acc;
}

float dot_q4_0(const BlockQ4_0* w, const BlockAct* x, size_t n) {
    float acc = 0.0f;
    for (size_t b = 0; b < n / QK; ++b) {
        int32_t s = 0;
        for (size_t j = 0; j < QK / 2; ++j) {
            s += ((w[b].qs[j] & 0x0F) - 8) * x[b].qs[j];
            s += ((w[b].qs[j] >> 4) - 8) * x[b].qs[j + QK / 2];
        }
        acc += FP16_TABLE[w[b].d] * x[b].d * (float)s;
    }
    return acc;
}

// ----------------------------------------------------------------------------
// K formats
// ----------------------------------------------------------------------------

// Super-block -> plain integers. Scale and min of block b (32 weights), q >= 0.
static void unpack_q4_k(const BlockQ4_K& B, int scale[8], int min[8], int8_t q[QK_K]) {
    // 6-bit numbers squeezed into 12 bytes: the first four of each kind lie in
    // the low 6 bits of bytes 0-7; the last four are split between the top 2
    // bits of those bytes and the nibbles of bytes 8-11.
    const uint8_t* s = B.scales;
    for (int i = 0; i < 4; ++i) {
        scale[i] = s[i] & 63;
        min[i] = s[4 + i] & 63;
        scale[4 + i] = (s[8 + i] & 15) | ((s[i] >> 2) & 48);
        min[4 + i] = (s[8 + i] >> 4) | ((s[4 + i] >> 2) & 48);
    }
    for (size_t i = 0; i < QK_K / 2; ++i) {
        const size_t j = i / 32 * 64 + i % 32;
        q[j] = (int8_t)(B.qs[i] & 15);
        q[j + 32] = (int8_t)(B.qs[i] >> 4);
    }
}
static void unpack_q6_k(const BlockQ6_K& B, int8_t q[QK_K]) {
    for (size_t half = 0; half < 2; ++half)
        for (size_t i = 0; i < 128; ++i) {
            const uint8_t lo = B.ql[64 * half + i % 64], hi = B.qh[32 * half + i % 32];
            q[128 * half + i] = (int8_t)(((i < 64 ? lo & 15 : lo >> 4) | (((hi >> (i / 32 * 2)) & 3) << 4)) - 32);
        }
}

void dequantize_q4_k(const BlockQ4_K* x, float* y, size_t n) {
    int scale[8], min[8];
    int8_t q[QK_K];
    for (size_t k = 0; k < n / QK_K; ++k, y += QK_K) {
        unpack_q4_k(x[k], scale, min, q);
        for (size_t i = 0; i < QK_K; ++i) {
            const float a = FP16_TABLE[x[k].d] * (float)scale[i / QK], m = FP16_TABLE[x[k].dmin] * (float)min[i / QK];
            y[i] = a * (float)q[i] - m;
        }
    }
}
void dequantize_q6_k(const BlockQ6_K* x, float* y, size_t n) {
    int8_t q[QK_K];
    for (size_t k = 0; k < n / QK_K; ++k, y += QK_K) {
        unpack_q6_k(x[k], q);
        for (size_t i = 0; i < QK_K; ++i) y[i] = FP16_TABLE[x[k].d] * (float)x[k].scales[i / 16] * (float)q[i];
    }
}
float dot_q4_k(const BlockQ4_K* w, const BlockAct* x, size_t n) {
    float acc = 0.0f;
    int scale[8], min[8];
    int8_t q[QK_K];
    for (size_t k = 0; k < n / QK_K; ++k, x += 8) {
        unpack_q4_k(w[k], scale, min, q);
        for (size_t b = 0; b < 8; ++b) {
            int32_t s = 0;
            for (size_t i = 0; i < QK; ++i) s += (int32_t)q[b * QK + i] * x[b].qs[i];
            acc += FP16_TABLE[w[k].d] * (float)scale[b] * x[b].d * (float)s;
            acc -= FP16_TABLE[w[k].dmin] * (float)min[b] * x[b].dsum;
        }
    }
    return acc;
}
float dot_q6_k(const BlockQ6_K* w, const BlockAct* x, size_t n) {
    float acc = 0.0f;
    int8_t q[QK_K];
    for (size_t k = 0; k < n / QK_K; ++k, x += 8) {
        unpack_q6_k(w[k], q);
        for (size_t g = 0; g < 16; ++g) {
            int32_t s = 0;
            for (size_t i = 0; i < 16; ++i) s += (int32_t)q[g * 16 + i] * x[g / 2].qs[g % 2 * 16 + i];
            acc += FP16_TABLE[w[k].d] * (float)w[k].scales[g] * x[g / 2].d * (float)s;
        }
    }
    return acc;
}

}  // namespace wisteria
