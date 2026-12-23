// Wisteria - the innermost loops, in several versions chosen at RUN time.
//
//   scalar    plain C++ (the baseline; works on any CPU)
//   avx2      256-bit vectors: 8 floats or 32 int8 per instruction, with FMA
//   avxvnni   avx2 plus VPDPBUSD, which does multiply-and-add of int8 in ONE
//             instruction where AVX2 needs three
//
// Each SIMD version lives in its own .cpp file compiled with its own -m flags.
// The rest of the program is built for plain x86-64, so one binary runs
// everywhere and simply picks the best version the CPU supports. (Building
// everything with -march=native would crash on older machines.)
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "quant.h"

namespace wisteria {

constexpr size_t PANEL_ROWS = 8;
constexpr size_t panel_floats(size_t n) { return n / QK * 13 * 8 + 16; }   // see kernels_x86.inc

struct Kernels {
    const char* name;
    float (*dot_f32)(const float* a, const float* b, size_t n);
    void (*axpy)(float* y, float a, const float* x, size_t n);   // y += a * x
    // One activation row times several weight rows:  Y[o] = dot(row o of w, x)
    template <typename Block>
    using Rows = void (*)(float* Y, const Block* w, size_t rows, const BlockAct* x, size_t n);
    Rows<BlockQ8_0> rows_q8_0;
    Rows<BlockQ4_0> rows_q4_0;
    Rows<BlockQ4_K> rows_q4_k;
    Rows<BlockQ6_K> rows_q6_k;
    void (*quantize_act)(const float* x, BlockAct* y, size_t n);
    void (*swiglu)(float* gate, const float* up, size_t n);   // gate = silu(gate) * up
    void (*softmax)(float* x, size_t n);

    // BATCH kernels: PANEL_ROWS weight rows times T activation rows at once,
    //   Y[t * ldy + o] = dot(row o of w, row t of x)     o < rows <= PANEL_ROWS
    // with exactly the same bits as the rows functions above, only faster when T
    // is large. `panel` is scratch space of panel_floats(n). Null in "scalar".
    template <typename Block>
    using Batch = void (*)(float* Y, size_t ldy, const Block* w, size_t rows, const BlockActU8* x, size_t T, size_t n,
                           float* panel);
    Batch<BlockQ8_0> batch_q8_0;
    Batch<BlockQ4_0> batch_q4_0;
    Batch<BlockQ4_K> batch_q4_k;
    Batch<BlockQ6_K> batch_q6_k;
};

// The version in use. Defaults to the fastest one this CPU supports.
const Kernels& kernels();

// Every version this CPU can run, slowest first ("scalar" is always there).
std::vector<const Kernels*> available_kernels();

// Switch version by name; throws if unknown or not supported by this CPU.
// Not thread-safe: call it at startup.
void select_kernels(const std::string& name);

}  // namespace wisteria
