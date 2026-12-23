// Wisteria - block quantization (Q8_0, Q4_0, and reading Q4_K / Q6_K), bit-compatible with ggml.
//
// Idea: weights in a small neighbourhood have similar magnitude. Cut each row
// into blocks of 32, store one scale `d` per block, and store each weight as a
// small integer:   w  ~=  d * q
//
//   F32    32 * 4   = 128 bytes per block   32   bits per weight
//   Q8_0   2 + 32   =  34 bytes              8.5
//   Q4_0   2 + 16   =  18 bytes              4.5
//
// Why this is FASTER and not just smaller: inference is limited by how quickly
// weights stream from RAM, so 3.8x fewer bytes means less waiting. And integer
// dot products pack more elements into each SIMD register.
#pragma once

#include <cstddef>
#include <cstdint>

namespace wisteria {

constexpr size_t QK = 32;   // weights per block

struct BlockQ8_0 {
    uint16_t d;       // scale, as IEEE half precision
    int8_t qs[QK];    // -127 .. 127
};
static_assert(sizeof(BlockQ8_0) == 34);

struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[QK / 2];   // two 4-bit values per byte, stored with +8 offset:
                          // low nibble = weight j, high nibble = weight j + 16
};
static_assert(sizeof(BlockQ4_0) == 18);

// The "K" formats group 256 weights into a super-block and quantize the block
// scales too, which buys better quality per bit. "Q4_K_M" models (what Ollama
// ships) store most matrices as Q4_K and the most sensitive ones as Q6_K.
constexpr size_t QK_K = 256;

struct BlockQ4_K {        // 4.5 bits per weight;  w ~= d * scale[b] * q - dmin * min[b],  q in 0..15
    uint16_t d, dmin;     // fp16
    uint8_t scales[12];   // 8 scales and 8 mins of 6 bits each, one per block of 32
    uint8_t qs[QK_K / 2]; // for each 64 weights: 32 low nibbles, then 32 high ones
};
static_assert(sizeof(BlockQ4_K) == 144);

struct BlockQ6_K {        // 6.56 bits per weight;  w ~= d * scale[g] * (q - 32),  q in 0..63
    uint8_t ql[QK_K / 2]; // low 4 bits
    uint8_t qh[QK_K / 4]; // high 2 bits
    int8_t scales[16];    // one per group of 16 weights
    uint16_t d;           // fp16
};
static_assert(sizeof(BlockQ6_K) == 210);

// Activations are quantized to int8 on the fly, once per matmul row. They
// never touch the disk, so the scale can stay a plain float.
struct BlockAct {
    float d;
    float dsum;       // d * (sum of qs): what a weight format with a "min" needs
    int8_t qs[QK];
};
// The same with 128 added to every q, for the batch kernels: the x86 int8
// instructions want one UNSIGNED operand.
struct BlockActU8 {
    float d, dsum;
    uint8_t qs[QK];
};

float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);   // rounds to nearest, ties to even

// n must be a multiple of QK (QK_K for the K formats) in all of these.
void quantize_q8_0(const float* x, BlockQ8_0* y, size_t n);
void quantize_q4_0(const float* x, BlockQ4_0* y, size_t n);
void quantize_act(const float* x, BlockAct* y, size_t n);
void dequantize_q8_0(const BlockQ8_0* x, float* y, size_t n);
void dequantize_q4_0(const BlockQ4_0* x, float* y, size_t n);
void dequantize_q4_k(const BlockQ4_K* x, float* y, size_t n);
void dequantize_q6_k(const BlockQ6_K* x, float* y, size_t n);

// Dot product of a quantized weight row with a quantized activation row.
float dot_q8_0(const BlockQ8_0* w, const BlockAct* x, size_t n);
float dot_q4_0(const BlockQ4_0* w, const BlockAct* x, size_t n);
float dot_q4_k(const BlockQ4_K* w, const BlockAct* x, size_t n);
float dot_q6_k(const BlockQ6_K* w, const BlockAct* x, size_t n);

}  // namespace wisteria
