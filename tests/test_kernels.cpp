// Every SIMD kernel must agree with the scalar one, and threads must not change
// a single bit of the result.
#include "kernels.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "check.h"
#include "ops.h"
#include "thread_pool.h"

using namespace wisteria;
using Vec = std::vector<float>;

static Vec random_vec(size_t n, uint64_t seed, float scale = 1.0f) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    Vec v(n);
    for (float& x : v) x = dist(rng);
    return v;
}
static bool same_bits(const Vec& a, const Vec& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
// Any bytes are valid Q4_K / Q6_K weights, as long as the fp16 scales are sane.
template <typename Block>
static std::vector<Block> random_kblocks(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<Block> v(n / QK_K);
    auto* bytes = reinterpret_cast<unsigned char*>(v.data());
    for (size_t i = 0; i < v.size() * sizeof(Block); ++i) bytes[i] = (unsigned char)rng();
    for (Block& b : v) {
        b.d = fp32_to_fp16(1e-3f * (float)(1 + rng() % 9));
        if constexpr (requires { b.dmin; }) b.dmin = fp32_to_fp16(1e-3f * (float)(1 + rng() % 9));
    }
    return v;
}
template <typename Block>
static float dot(void (*rows)(float*, const Block*, size_t, const BlockAct*, size_t), const Block* w, const BlockAct* x,
                 size_t n) {
    float y;
    rows(&y, w, 1, x, n);
    return y;
}
static double abs_dot(const float* a, const float* b, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += std::abs((double)a[i] * b[i]);
    return s;
}

int main() {
    const auto all = available_kernels();
    std::printf("kernels on this CPU:");
    for (auto* k : all) std::printf(" %s", k->name);
    std::printf("   default: %s\n", kernels().name);

    test_case("scalar is always available, and the default is the fastest", [&] {
        CHECK(!all.empty() && std::string(all.front()->name) == "scalar");
        CHECK(!all.empty() && all.back() == &kernels());
        CHECK_THROWS(select_kernels("sse9000"));
    });
    if (all.empty()) return test_summary();
    const Kernels& ref = *all.front();

    for (const Kernels* k : all) {
        const std::string name = k->name;
        test_case((name + ": dot_f32 and axpy, every length 0..100, unaligned").c_str(), [&] {
            const Vec a = random_vec(101, 1), b = random_vec(101, 2);
            for (size_t n = 0; n <= 100; ++n) {
                double want = 0;
                for (size_t i = 0; i < n; ++i) want += (double)a[i + 1] * b[i + 1];
                CHECK(std::abs(k->dot_f32(&a[1], &b[1], n) - want) <= 1e-5 * (abs_dot(&a[1], &b[1], n) + 1e-6));
                Vec y = b;
                k->axpy(&y[1], 0.37f, &a[1], n);
                for (size_t i = 0; i <= 100; ++i) {
                    const bool touched = i >= 1 && i < n + 1;
                    CHECK(std::abs(y[i] - (touched ? b[i] + 0.37f * a[i] : b[i])) <= (touched ? 1e-6f : 0.0f));
                }
            }
        });
        test_case((name + ": quantize_act is bit-identical to scalar").c_str(), [&] {
            Vec x = random_vec(64 * QK, 3, 5.0f);
            std::fill_n(x.begin(), QK, 0.0f);                                         // all-zero block
            for (size_t i = 0; i < QK; ++i) x[QK + i] = i ? (float)i - 16.5f : 127.0f;  // exact ties, scale 1
            for (size_t i = 0; i < QK; ++i)                                           // just below a tie
                x[2 * QK + i] = i ? std::nextafter((float)i - 16.5f, 0.0f) : -127.0f;
            std::vector<BlockAct> a(64), b(64);
            ref.quantize_act(x.data(), a.data(), x.size());
            k->quantize_act(x.data(), b.data(), x.size());
            CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(BlockAct)) == 0);
            CHECK(a[1].qs[1] == -16 && a[1].qs[31] == 15 && a[2].qs[31] == 14);   // half away from zero
        });
        test_case((name + ": quantized dot products match scalar").c_str(), [&] {
            for (size_t n : {32, 64, 576, 1536}) {
                for (uint64_t seed = 0; seed < 20; ++seed) {
                    const Vec w = random_vec(n, 10 + seed), x = random_vec(n, 50 + seed);
                    std::vector<BlockAct> a(n / QK);
                    std::vector<BlockQ8_0> q8(n / QK);
                    std::vector<BlockQ4_0> q4(n / QK);
                    ref.quantize_act(x.data(), a.data(), n);
                    quantize_q8_0(w.data(), q8.data(), n);
                    quantize_q4_0(w.data(), q4.data(), n);
                    const double tol = 1e-5 * abs_dot(w.data(), x.data(), n);
                    CHECK(std::abs(dot(k->rows_q8_0, q8.data(), a.data(), n) - dot(ref.rows_q8_0, q8.data(), a.data(), n)) <= tol);
                    CHECK(std::abs(dot(k->rows_q4_0, q4.data(), a.data(), n) - dot(ref.rows_q4_0, q4.data(), a.data(), n)) <= tol);
                }
            }
        });
        test_case((name + ": Q4_K and Q6_K dot products match float math").c_str(), [&] {
            for (size_t n : {256, 1024, 3584}) for (uint64_t seed = 0; seed < 20; ++seed) {
                const Vec x = random_vec(n, 70 + seed);
                std::vector<BlockAct> a(n / QK);
                ref.quantize_act(x.data(), a.data(), n);
                Vec xr(n), w(n);   // what the integers stand for
                for (size_t i = 0; i < n; ++i) xr[i] = a[i / QK].d * a[i / QK].qs[i % QK];
                auto exact = [&] { double s = 0; for (size_t i = 0; i < n; ++i) s += (double)w[i] * xr[i]; return s; };
                const auto q4 = random_kblocks<BlockQ4_K>(n, seed);
                dequantize_q4_k(q4.data(), w.data(), n);
                CHECK(std::abs(dot(k->rows_q4_k, q4.data(), a.data(), n) - exact()) <= 2e-5 * abs_dot(w.data(), xr.data(), n));
                const auto q6 = random_kblocks<BlockQ6_K>(n, seed);
                dequantize_q6_k(q6.data(), w.data(), n);
                CHECK(std::abs(dot(k->rows_q6_k, q6.data(), a.data(), n) - exact()) <= 2e-5 * abs_dot(w.data(), xr.data(), n));
            }
        });
        if (k != &ref) test_case((name + ": has batch kernels, and extremes do not saturate in them").c_str(), [&] {
            for (int xq : {127, -127}) {   // the largest sums of the 4- and 6-bit formats, row against batch
                BlockQ4_0 a[8] = {}; BlockQ4_K b[1] = {}; BlockQ6_K c[1] = {};   // zero bytes: q = -8, 0 and -32
                for (auto& w : a) w.d = fp32_to_fp16(1.0f);
                b[0].d = c[0].d = fp32_to_fp16(1.0f);
                std::memset(b[0].qs, 0xFF, sizeof b[0].qs);                      // q = 15
                std::memset(b[0].scales, 0x01, 4);
                std::memset(b[0].scales + 8, 0x01, 4);
                std::memset(c[0].scales, 1, 16);
                BlockAct x[8];
                for (auto& v : x) { v.d = 1.0f; v.dsum = (float)(32 * xq); std::memset(v.qs, xq, QK); }
                CHECK(dot(k->rows_q4_0, a, x, 256) == (float)(256 * -8 * xq));
                CHECK(dot(k->rows_q4_k, b, x, 256) == (float)(256 * 15 * xq));
                CHECK(dot(k->rows_q6_k, c, x, 256) == (float)(256 * -32 * xq));
            }
            CHECK(k->batch_q8_0 && k->batch_q4_0 && k->batch_q4_k && k->batch_q6_k);
            if (!k->batch_q8_0) return;
            for (int wq : {127, -127, -128}) for (int xq : {127, -127}) {
                std::vector<BlockQ8_0> w(8 * 2);
                std::vector<BlockActU8> x(5 * 2);
                for (auto& b : w) { b.d = fp32_to_fp16(1.0f); std::memset(b.qs, wq, QK); }
                for (auto& b : x) { b.d = 1.0f; b.dsum = (float)(32 * xq); std::memset(b.qs, xq + 128, QK); }
                Vec y(5 * 8), panel(panel_floats(2 * QK));
                k->batch_q8_0(y.data(), 8, w.data(), 8, x.data(), 5, 2 * QK, panel.data());
                for (float v : y) CHECK(v == (float)(64 * wq * xq));
            }
        });
        test_case((name + ": swiglu matches exact math, every length, -100..100").c_str(), [&] {
            for (size_t n : {0, 1, 7, 8, 9, 31, 1536}) {
                Vec g(n + 1, 7.0f), up = random_vec(n + 1, 8);
                for (size_t i = 0; i < n; ++i) g[i] = -100.0f + 200.0f * (float)((i * 37) % 101) / 100.0f;
                const Vec in = g;
                k->swiglu(g.data(), up.data(), n);
                for (size_t i = 0; i < n; ++i) {
                    const double want = in[i] / (1.0 + std::exp(-(double)in[i])) * up[i];
                    CHECK(std::abs(g[i] - want) <= 2e-6 * std::abs(want) + 1e-30);
                }
                CHECK(g[n] == 7.0f);   // nothing written past the end
            }
        });
        test_case((name + ": softmax matches exact math, every length").c_str(), [&] {
            for (size_t n = 1; n <= 40; ++n) {
                Vec x = random_vec(n + 1, n, 10.0f);
                x[n] = 7.0f;
                if (n > 3) { x[2] = 900.0f; x[3] = -900.0f; }   // would overflow a naive exp
                double mx = x[0], sum = 0;
                for (size_t i = 0; i < n; ++i) mx = std::max(mx, (double)x[i]);
                for (size_t i = 0; i < n; ++i) sum += std::exp(x[i] - mx);
                const Vec in = x;
                k->softmax(x.data(), n);
                for (size_t i = 0; i < n; ++i) CHECK(std::abs(x[i] - std::exp(in[i] - mx) / sum) <= 1e-6);
                CHECK(x[n] == 7.0f);
            }
        });
        test_case((name + ": int8 extremes do not saturate").c_str(), [&] {
            // +-127 everywhere is the worst case for the 16-bit intermediate sums.
            // -128 never comes from our quantizer, but a model file could hold it.
            for (int wq : {127, -127, -128}) for (int xq : {127, -127}) {
                BlockQ8_0 w[2]; BlockAct a[2];
                for (int b = 0; b < 2; ++b) {
                    w[b].d = fp32_to_fp16(1.0f); a[b].d = 1.0f;
                    for (size_t i = 0; i < QK; ++i) { w[b].qs[i] = (int8_t)wq; a[b].qs[i] = (int8_t)xq; }
                }
                CHECK(dot(k->rows_q8_0, w, a, 2 * QK) == (float)(64 * wq * xq));
            }
        });
        test_case((name + ": threads and batching leave matmul bit-identical").c_str(), [&] {
            select_kernels(name);
            // 203 = 25 groups of 8 rows + 3 left over; 9 (or 24) blocks of 32 per row.
            for (size_t T : {1, 2, 3, 4, 5, 7, 13}) for (size_t in : {288, 768}) {
            const size_t out = 203;
            const Vec w = random_vec(in * out, 5), x = random_vec(in * T, 6);
            std::vector<BlockQ8_0> q8(in * out / QK);
            std::vector<BlockQ4_0> q4(in * out / QK);
            quantize_q8_0(w.data(), q8.data(), in * out);
            quantize_q4_0(w.data(), q4.data(), in * out);
            std::vector<ops::Weight> weights{{GgmlType::F32, w.data(), in, out},
                                             {GgmlType::Q8_0, q8.data(), in, out},
                                             {GgmlType::Q4_0, q4.data(), in, out}};
            std::vector<BlockQ4_K> q4k;
            std::vector<BlockQ6_K> q6k;
            if (in % QK_K == 0) {
                q4k = random_kblocks<BlockQ4_K>(in * out, 1);
                q6k = random_kblocks<BlockQ6_K>(in * out, 2);
                weights.push_back({GgmlType::Q4_K, q4k.data(), in, out});
                weights.push_back({GgmlType::Q6_K, q6k.data(), in, out});
            }
            for (const ops::Weight& W : weights) {
                Vec one(T * out), many(T * out), rows(T * out);
                ops::set_num_threads(1);
                ops::matmul(one.data(), x.data(), W, T);
                for (size_t t = 0; t < T; ++t) ops::matmul(&rows[t * out], &x[t * in], W, 1);
                ops::set_num_threads(5);
                ops::matmul(many.data(), x.data(), W, T);
                CHECK(same_bits(one, rows));
                CHECK(same_bits(one, many));
                CHECK(one[0] != 0.0f);
            }
            }
            ops::set_num_threads(1);
            select_kernels(all.back()->name);
        });
    }

    test_case("thread pool: every item runs exactly once, over many jobs", [] {
        for (size_t threads : {1, 2, 5, 8}) {
            ThreadPool pool(threads);
            CHECK(pool.size() == threads);
            std::vector<int> hits(1000);
            bool ok = true;
            for (int job = 0; job < 3000; ++job) {
                const size_t n = (size_t)(job * 7) % 1001;
                pool.parallel_for(n, 1 + (size_t)job % 13, [&](size_t b, size_t e) {
                    for (size_t i = b; i < e; ++i) ++hits[i];
                });
                for (size_t i = 0; i < hits.size(); ++i) { ok &= hits[i] == (i < n); hits[i] = 0; }
            }
            CHECK(ok);
        }
    });
    test_case("thread pool: stays correct when other programs hog every core", [] {
        // Workers now arrive late or after the job is over; results must not change.
        std::atomic<bool> stop{false};
        std::vector<std::thread> hogs;
        for (int i = 0; i < 12; ++i) hogs.emplace_back([&] { while (!stop) {} });
        {
            ThreadPool pool(8);
            std::vector<int> hits(300);
            bool ok = true;
            const auto t0 = std::chrono::steady_clock::now();
            for (int job = 0; job < 20000 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3); ++job) {
                const size_t n = 2 + (size_t)job % 299;
                pool.parallel_for(n, 1, [&](size_t b, size_t e) { for (; b < e; ++b) ++hits[b]; });
                for (size_t i = 0; i < hits.size(); ++i) { ok &= hits[i] == (i < n); hits[i] = 0; }
            }
            CHECK(ok);
        }
        stop = true;
        for (auto& t : hogs) t.join();
    });
    test_case("thread pool: wakes up after sleeping, and shuts down while idle", [] {
        ThreadPool pool(4);
        for (int i = 0; i < 5; ++i) {
            std::atomic<size_t> sum{0};
            pool.parallel_for(100, 1, [&](size_t b, size_t e) { for (; b < e; ++b) sum += b; });
            CHECK(sum == 4950);
            std::this_thread::sleep_for(std::chrono::milliseconds(30));   // longer than the spin phase
        }
    });
    test_case("thread count is validated", [] {
        CHECK_THROWS(ops::set_num_threads(0));
        CHECK_THROWS(ops::set_num_threads(1000));
    });
    return test_summary();
}
