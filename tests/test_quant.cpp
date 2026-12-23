// Unit tests for block quantization. (Bit-compatibility with ggml is checked
// separately, against gguf-py, in test_quantized_model.py.)
#include "quant.h"

#include <cmath>
#include <random>
#include <vector>

#include "check.h"
#include "ops.h"

using namespace wisteria;
using Vec = std::vector<float>;

static Vec random_vec(size_t n, uint64_t seed, float scale = 1.0f) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    Vec v(n);
    for (float& x : v) x = dist(rng);
    return v;
}
static float abs_max(const float* x, size_t n) {
    float m = 0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::abs(x[i]));
    return m;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s kquant_golden.bin\n", argv[0]); return 2; }
    test_case("Q4_K and Q6_K decode exactly like gguf-py", [&] {
        constexpr size_t N = 4;
        std::vector<BlockQ4_K> q4(N);
        std::vector<BlockQ6_K> q6(N);
        Vec want4(N * QK_K), want6(N * QK_K), got(N * QK_K);
        FILE* f = std::fopen(argv[1], "rb");
        CHECK(f != nullptr);
        if (!f) return;
        CHECK(std::fread(q4.data(), 144, N, f) == N && std::fread(want4.data(), 4, N * QK_K, f) == N * QK_K);
        CHECK(std::fread(q6.data(), 210, N, f) == N && std::fread(want6.data(), 4, N * QK_K, f) == N * QK_K);
        std::fclose(f);
        dequantize_q4_k(q4.data(), got.data(), N * QK_K);
        CHECK(got == want4);
        dequantize_q6_k(q6.data(), got.data(), N * QK_K);
        CHECK(got == want6);
    });
    test_case("fp16: every finite value survives a round trip", [] {
        int bad = 0;
        for (uint32_t h = 0; h < 65536; ++h)
            if ((h & 0x7C00) != 0x7C00 && fp32_to_fp16(fp16_to_fp32((uint16_t)h)) != h) ++bad;
        CHECK(bad == 0);
    });
    test_case("fp16: known values", [] {
        CHECK(fp16_to_fp32(0x3C00) == 1.0f);
        CHECK(fp16_to_fp32(0xC000) == -2.0f);
        CHECK(fp16_to_fp32(0x7BFF) == 65504.0f);
        CHECK(fp16_to_fp32(0x0001) == std::ldexp(1.0f, -24));   // smallest subnormal
        CHECK(std::isinf(fp16_to_fp32(0x7C00)));
        CHECK(std::isnan(fp16_to_fp32(0x7E00)));
        CHECK(std::isnan(fp16_to_fp32(fp32_to_fp16(NAN))));
    });
    test_case("fp16: ties round to even", [] {
        CHECK(fp32_to_fp16(1.0f + std::ldexp(1.0f, -11)) == 0x3C00);       // halfway, down to even
        CHECK(fp32_to_fp16(1.0f + 3 * std::ldexp(1.0f, -11)) == 0x3C02);   // halfway, up to even
        CHECK(fp32_to_fp16(std::ldexp(1.0f, -25)) == 0);                   // halfway to the smallest subnormal
        CHECK(fp32_to_fp16(std::ldexp(3.0f, -25)) == 2);
        CHECK(fp32_to_fp16(65519.0f) == 0x7BFF);
        CHECK(fp32_to_fp16(65520.0f) == 0x7C00);                           // overflow to infinity
    });
    test_case("Q8_0 error is at most half a step", [] {
        const size_t n = 320;
        const Vec x = random_vec(n, 1);
        std::vector<BlockQ8_0> q(n / QK);
        Vec y(n);
        quantize_q8_0(x.data(), q.data(), n);
        dequantize_q8_0(q.data(), y.data(), n);
        for (size_t b = 0; b < n / QK; ++b) {
            const float step = abs_max(&x[b * QK], QK) / 127;
            for (size_t i = b * QK; i < (b + 1) * QK; ++i)   // 1.1: the scale itself is rounded to fp16
                CHECK(std::abs(x[i] - y[i]) <= 0.5f * step * 1.1f);
        }
    });
    test_case("Q4_0 error is at most one step, and the extreme value is kept", [] {
        const size_t n = 320;
        const Vec x = random_vec(n, 2);
        std::vector<BlockQ4_0> q(n / QK);
        Vec y(n);
        quantize_q4_0(x.data(), q.data(), n);
        dequantize_q4_0(q.data(), y.data(), n);
        for (size_t b = 0; b < n / QK; ++b) {
            const float mx = abs_max(&x[b * QK], QK), step = mx / 8;
            for (size_t i = b * QK; i < (b + 1) * QK; ++i) {
                CHECK(std::abs(x[i] - y[i]) <= step * 1.01f);
                if (std::abs(x[i]) == mx) CHECK(std::abs(x[i] - y[i]) <= mx * 1e-3f);
            }
        }
    });
    test_case("an all-zero block stays zero (no division by 0)", [] {
        const Vec x(QK, 0.0f);
        Vec y(QK, 1.0f);
        BlockQ8_0 q8; quantize_q8_0(x.data(), &q8, QK); dequantize_q8_0(&q8, y.data(), QK);
        CHECK(abs_max(y.data(), QK) == 0.0f);
        y.assign(QK, 1.0f);
        BlockQ4_0 q4; quantize_q4_0(x.data(), &q4, QK); dequantize_q4_0(&q4, y.data(), QK);
        CHECK(abs_max(y.data(), QK) == 0.0f);
        BlockAct a; quantize_act(x.data(), &a, QK);
        CHECK(a.d == 0.0f && a.qs[0] == 0 && a.qs[31] == 0);
    });
    test_case("integer dot products equal the dequantized dot product", [] {
        const size_t n = 576;
        const Vec w = random_vec(n, 3, 0.05f), x = random_vec(n, 4, 2.0f);
        std::vector<BlockAct> a(n / QK);
        std::vector<BlockQ8_0> q8(n / QK);
        std::vector<BlockQ4_0> q4(n / QK);
        quantize_act(x.data(), a.data(), n);
        quantize_q8_0(w.data(), q8.data(), n);
        quantize_q4_0(w.data(), q4.data(), n);
        Vec w8(n), w4(n);
        dequantize_q8_0(q8.data(), w8.data(), n);
        dequantize_q4_0(q4.data(), w4.data(), n);
        double exact = 0, want8 = 0, want4 = 0;
        for (size_t i = 0; i < n; ++i) {
            const double xi = (double)a[i / QK].d * a[i / QK].qs[i % QK];
            exact += (double)w[i] * x[i];
            want8 += w8[i] * xi;
            want4 += w4[i] * xi;
        }
        CHECK(std::abs(want8) > 1e-3);
        CHECK(std::abs(dot_q8_0(q8.data(), a.data(), n) - want8) < 1e-4);
        CHECK(std::abs(dot_q4_0(q4.data(), a.data(), n) - want4) < 1e-4);
        CHECK(std::abs(want8 - exact) < 0.05);
    });
    test_case("extreme int8 values do not overflow the accumulator", [] {
        const size_t n = 1536;
        const Vec ones(n, 1.0f);
        std::vector<BlockAct> a(n / QK);
        std::vector<BlockQ8_0> q8(n / QK);
        std::vector<BlockQ4_0> q4(n / QK);
        quantize_act(ones.data(), a.data(), n);
        quantize_q8_0(ones.data(), q8.data(), n);
        quantize_q4_0(ones.data(), q4.data(), n);
        CHECK(std::abs(dot_q8_0(q8.data(), a.data(), n) - 1536.0f) < 1.0f);
        CHECK(std::abs(dot_q4_0(q4.data(), a.data(), n) - 1536.0f) < 1.0f);
    });
    test_case("matmul and get_row dispatch on the weight type", [] {
        const size_t in = 64, out = 5, T = 3;
        const Vec w = random_vec(in * out, 5), x = random_vec(in * T, 6);
        std::vector<BlockQ8_0> q8(in * out / QK);
        std::vector<BlockQ4_0> q4(in * out / QK);
        quantize_q8_0(w.data(), q8.data(), in * out);
        quantize_q4_0(w.data(), q4.data(), in * out);
        Vec want(T * out), got(T * out), row(in);
        ops::matmul(want.data(), x.data(), w.data(), T, in, out);
        const struct { ops::Weight W; float tol; } cases[] = {
            {{GgmlType::F32, w.data(), in, out}, 0.0f},
            {{GgmlType::Q8_0, q8.data(), in, out}, 0.2f},
            {{GgmlType::Q4_0, q4.data(), in, out}, 4.0f}};
        for (const auto& c : cases) {
            ops::matmul(got.data(), x.data(), c.W, T);
            for (size_t i = 0; i < want.size(); ++i) CHECK(std::abs(got[i] - want[i]) <= c.tol);
            ops::get_row(row.data(), c.W, 3);
            for (size_t i = 0; i < in; ++i) CHECK(std::abs(row[i] - w[3 * in + i]) <= c.tol * 0.15f);
        }
        CHECK_THROWS(ops::matmul(got.data(), x.data(), ops::Weight{GgmlType::Q5_K, q4.data(), in, out}, T));
    });
    return test_summary();
}
