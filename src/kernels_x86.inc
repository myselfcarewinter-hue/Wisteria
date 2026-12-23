// AVX2 kernels, included by kernels_avx2.cpp and kernels_avxvnni.cpp. The two
// differ only in how they multiply int8 (dot_i8_groups, add_dot_i8, SATURATES),
// which each file defines before including this.
//
// Do not CALL inline functions from C++ standard headers here: this code is
// compiled with -mavx2, and the linker might then pick an AVX2 copy of a shared
// inline function for the whole program, which would crash on older CPUs.

static inline float hsum(__m256 v) {   // sum of the 8 lanes
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
}

static float dot_f32(const float* a, const float* b, size_t n) {
    // An FMA takes 4 cycles but two can START every cycle. With one running
    // sum, each FMA would wait for the last; several independent sums keep
    // the unit busy.
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float acc = hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

static void axpy(float* y, float a, const float* x, size_t n) {
    const __m256 va = _mm256_set1_ps(a);
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; ++i) y[i] += a * x[i];
}

// ----------------------------------------------------------------------------
// Quantized weight formats
// ----------------------------------------------------------------------------
// The kernels below are written once and work for every format. A format says:
//   load(row, b)     the 32 integers of block b, as int8
//   scales(row, b)   the scales of blocks b .. b+count-1, one per lane
//   HALVES           each block has two scales, one per 16 weights (a, a2)
//   MINS             each block also has a constant to subtract (m)
//   UNSIGNED         the integers are never negative

struct Scales { __m256 a, a2, m; };

template <typename B>
struct SimpleFormat {   // Q8_0, Q4_0: one fp16 scale in front of every 32 weights
    using Block = B;
    static constexpr size_t WEIGHTS = QK;
    static constexpr bool HALVES = false, MINS = false, UNSIGNED = false;
    static Scales scales(const Block* row, size_t b, size_t count) {
        const Block* w = row + b;
        __m128i h;
        if (count == 8) {
            h = _mm_setr_epi16((short)w[0].d, (short)w[1].d, (short)w[2].d, (short)w[3].d, (short)w[4].d, (short)w[5].d,
                               (short)w[6].d, (short)w[7].d);
        } else {   // (built in a register: going through memory would stall on store-to-load forwarding)
            auto d = [&](size_t i) { return i < count ? (short)w[i].d : (short)0; };
            h = _mm_setr_epi16(d(0), d(1), d(2), d(3), d(4), d(5), d(6), 0);
        }
        return {_mm256_cvtph_ps(h), _mm256_setzero_ps(), _mm256_setzero_ps()};
    }
};
struct Q8_0 : SimpleFormat<BlockQ8_0> {
    static __m256i load(const Block* row, size_t b) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[b].qs));
    }
};
struct Q4_0 : SimpleFormat<BlockQ4_0> {
    static __m256i load(const Block* row, size_t b) {
        // 16 bytes -> 32 nibbles: low nibbles are weights 0..15, high ones 16..31.
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs)), mask = _mm_set1_epi8(0x0F);
        const __m128i lo = _mm_and_si128(raw, mask), hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
        return _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(8));
    }
};
struct Q4_K {
    using Block = BlockQ4_K;
    static constexpr size_t WEIGHTS = QK_K;
    static constexpr bool HALVES = false, MINS = true, UNSIGNED = true;
    static __m256i load(const Block* row, size_t b) {
        const Block& w = row[b / 8];
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.qs + b % 8 / 2 * 32));
        return _mm256_and_si256(b % 2 ? _mm256_srli_epi16(raw, 4) : raw, _mm256_set1_epi8(0x0F));
    }
    static Scales scales(const Block* row, size_t b, size_t) {
        // Same unpacking as unpack_q4_k in quant.cpp, four 6-bit numbers at a time.
        const Block& w = row[b / 8];
        uint32_t s[3];
        __builtin_memcpy(s, w.scales, 12);
        const uint32_t low6 = 0x3F3F3F3F, low4 = 0x0F0F0F0F, high2 = 0x30303030;
        const __m128i sc = _mm_setr_epi32((int)(s[0] & low6), (int)((s[2] & low4) | ((s[0] >> 2) & high2)), 0, 0);
        const __m128i mn = _mm_setr_epi32((int)(s[1] & low6), (int)(((s[2] >> 4) & low4) | ((s[1] >> 2) & high2)), 0, 0);
        return {_mm256_mul_ps(_mm256_set1_ps(_cvtsh_ss(w.d)), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(sc))),
                _mm256_setzero_ps(),
                _mm256_mul_ps(_mm256_set1_ps(_cvtsh_ss(w.dmin)), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mn)))};
    }
};
struct Q6_K {
    using Block = BlockQ6_K;
    static constexpr size_t WEIGHTS = QK_K;
    static constexpr bool HALVES = true, MINS = false, UNSIGNED = false;
    static __m256i load(const Block* row, size_t b) {
        const Block& w = row[b / 8];
        const size_t half = b % 8 / 4, k = b % 4;
        const __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.ql + 64 * half + 32 * (k % 2)));
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.qh + 32 * half));
        const __m256i lo = _mm256_and_si256(k < 2 ? ql : _mm256_srli_epi16(ql, 4), _mm256_set1_epi8(0x0F));
        const __m256i two = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128((int)(2 * k))), _mm256_set1_epi8(3));
        return _mm256_sub_epi8(_mm256_or_si256(lo, _mm256_slli_epi16(two, 4)), _mm256_set1_epi8(32));
    }
    static Scales scales(const Block* row, size_t b, size_t) {
        const Block& w = row[b / 8];
        const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.scales));
        const __m128i even = _mm_shuffle_epi8(s, _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1));
        const __m128i odd = _mm_shuffle_epi8(s, _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1));
        const __m256 d = _mm256_set1_ps(_cvtsh_ss(w.d));
        return {_mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(even))),
                _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(odd))), _mm256_setzero_ps()};
    }
};

// ----------------------------------------------------------------------------
// One weight row times one activation row
// ----------------------------------------------------------------------------
// ORDER OF ADDITION. Float sums depend on their order, and we want a batch to
// give the same bits as single rows. Both kernels therefore follow one rule:
// block b is added to running sum number b % 8, and the 8 sums are combined by
// hsum() at the end. Everything inside a block is exact integer arithmetic.

// Adds neighbouring int32 sums: (a0+a1, a2+a3, b0+b1, b2+b3) in each 128-bit half.
template <typename F>
static inline __m256i add_pairs(__m256i a, __m256i b) {
    // HADD does exactly this, but costs 3 steps, 2 of them on the one execution
    // port that can shuffle. If the sums fit in 16 bits, narrowing and MADD give
    // the same integers in 2 steps with 1 shuffle. The largest sum we add has 8
    // products: 8 * 32 * 127 = 32512 for Q6_K fits, 8 * 128 * 127 for Q8_0 does not.
    if (__is_same(F, Q8_0)) return _mm256_hadd_epi32(a, b);
    return _mm256_madd_epi16(_mm256_packs_epi32(a, b), _mm256_set1_epi16(1));
}

template <typename F>
static inline float dot_row(const typename F::Block* w, const BlockAct* x, const float* d, const float* dsum, size_t n) {
    const size_t blocks = n / QK;
    __m256 acc = _mm256_setzero_ps();
    for (size_t b = 0; b < blocks; b += 8, x += 8) {
        const size_t count = blocks - b < 8 ? blocks - b : 8;
        __m256i v[8];
#pragma GCC unroll 8
        for (size_t i = 0; i < 8; ++i) {
            if (i >= count) { v[i] = _mm256_setzero_si256(); continue; }
            const __m256i qw = F::load(w, b + i), qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
            // The instructions want unsigned x signed, so move the sign over:
            // w * x == |w| * (x * sign(w)).
            v[i] = F::UNSIGNED ? dot_i8_groups(qw, qx)
                               : dot_i8_groups(_mm256_sign_epi8(qw, qw), _mm256_sign_epi8(qx, qw));
        }
        // 8 vectors of 8 partial sums -> one vector with the sum of the first 16
        // products of each block, one with the last 16.
        const __m256i p = add_pairs<F>(add_pairs<F>(v[0], v[1]), add_pairs<F>(v[2], v[3]));
        const __m256i q = count <= 4 ? _mm256_setzero_si256()   // a short last group, e.g. 576 = 18 blocks
                                     : add_pairs<F>(add_pairs<F>(v[4], v[5]), add_pairs<F>(v[6], v[7]));
        const __m256i first = _mm256_permute2x128_si256(p, q, 0x20), last = _mm256_permute2x128_si256(p, q, 0x31);

        const __m256 xd = _mm256_load_ps(d + b);
        const Scales s = F::scales(w, b, count);
        if (F::HALVES) {
            acc = _mm256_fmadd_ps(_mm256_mul_ps(s.a, xd), _mm256_cvtepi32_ps(first), acc);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(s.a2, xd), _mm256_cvtepi32_ps(last), acc);
        } else {
            acc = _mm256_fmadd_ps(_mm256_mul_ps(s.a, xd), _mm256_cvtepi32_ps(_mm256_add_epi32(first, last)), acc);
        }
        if (F::MINS) acc = _mm256_fnmadd_ps(s.m, _mm256_load_ps(dsum + b), acc);
    }
    return hsum(acc);
}

template <typename F>
static void rows(float* Y, const typename F::Block* w, size_t count, const BlockAct* x, size_t n) {
    // The scales of x are needed 8 at a time and are the same for every weight
    // row, so collect them once. Padded with zeros to a multiple of 8.
    const size_t blocks = n / QK, padded = (blocks + 7) / 8 * 8;
    float* d = static_cast<float*>(__builtin_alloca_with_align(2 * padded * sizeof(float), 256));
    float* dsum = d + padded;
    for (size_t b = 0; b < padded; ++b) {
        d[b] = b < blocks ? x[b].d : 0.0f;
        dsum[b] = b < blocks ? x[b].dsum : 0.0f;
    }
    for (size_t o = 0; o < count; ++o) Y[o] = dot_row<F>(w + o * (n / F::WEIGHTS), x, d, dsum, n);
}

// ----------------------------------------------------------------------------
// Eight weight rows times many activation rows (prompt processing)
// ----------------------------------------------------------------------------
// The kernel above spends most instructions around the multiplication: loading
// and unpacking w, fixing signs, adding up lanes, scaling. With many activation
// rows we can do that work once.
//
// 1. PACK 8 weight rows into a "panel": interleaved in groups of 4 bytes, so one
//    vector holds 4 weights of EACH of the 8 rows.
// 2. MULTIPLY: copy 4 activations into every lane; one instruction then does 4
//    multiply-adds for each of the 8 outputs. After 8 of them a block of 32 is
//    done for all 8 rows, and ONE multiply-add scales all 8 results. Nothing is
//    left to add up across lanes.
//
// Every format unpacks to the same panel, so one multiply kernel serves all.
//
// Signs: activations arrive as x + 128 (unsigned), so each sum is too large by
// 128 * sum(w). That does not depend on x: the panel stores its negative, and
// we start counting from there.
//
// Panel, per block of 32 columns, in vectors of 8: 8 x weights, correction,
// scale, then (HALVES) correction and scale of the second half, or (MINS) min.

template <typename F>
constexpr size_t PANEL_VECS = 10 + (F::HALVES ? 2 : 0) + (F::MINS ? 1 : 0);

template <typename F>   // may x + 128 be used directly? (not if 16-bit sums could overflow)
constexpr bool OFFSET_X = !(SATURATES && __is_same(F, Q8_0));

static inline void transpose8(__m256 r[8]) {
    const __m256 a0 = _mm256_unpacklo_ps(r[0], r[1]), a1 = _mm256_unpackhi_ps(r[0], r[1]);
    const __m256 a2 = _mm256_unpacklo_ps(r[2], r[3]), a3 = _mm256_unpackhi_ps(r[2], r[3]);
    const __m256 a4 = _mm256_unpacklo_ps(r[4], r[5]), a5 = _mm256_unpackhi_ps(r[4], r[5]);
    const __m256 a6 = _mm256_unpacklo_ps(r[6], r[7]), a7 = _mm256_unpackhi_ps(r[6], r[7]);
    const __m256 b0 = _mm256_shuffle_ps(a0, a2, 0x44), b1 = _mm256_shuffle_ps(a0, a2, 0xEE);
    const __m256 b2 = _mm256_shuffle_ps(a1, a3, 0x44), b3 = _mm256_shuffle_ps(a1, a3, 0xEE);
    const __m256 b4 = _mm256_shuffle_ps(a4, a6, 0x44), b5 = _mm256_shuffle_ps(a4, a6, 0xEE);
    const __m256 b6 = _mm256_shuffle_ps(a5, a7, 0x44), b7 = _mm256_shuffle_ps(a5, a7, 0xEE);
    r[0] = _mm256_permute2f128_ps(b0, b4, 0x20); r[4] = _mm256_permute2f128_ps(b0, b4, 0x31);
    r[1] = _mm256_permute2f128_ps(b1, b5, 0x20); r[5] = _mm256_permute2f128_ps(b1, b5, 0x31);
    r[2] = _mm256_permute2f128_ps(b2, b6, 0x20); r[6] = _mm256_permute2f128_ps(b2, b6, 0x31);
    r[3] = _mm256_permute2f128_ps(b3, b7, 0x20); r[7] = _mm256_permute2f128_ps(b3, b7, 0x31);
}

template <typename F>
static void pack_panel(float* panel, const typename F::Block* w, size_t rows, size_t n) {
    const size_t blocks = n / QK, row_len = n / F::WEIGHTS;
    constexpr size_t V = PANEL_VECS<F> * 8;
    __m256 r[8];
    for (size_t b = 0; b < blocks; ++b) {   // weights
        for (size_t o = 0; o < 8; ++o)
            r[o] = o < rows ? _mm256_castsi256_ps(F::load(w + o * row_len, b)) : _mm256_setzero_ps();
        transpose8(r);
        float* p = panel + b * V;
        __m256i sum[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
        for (size_t g = 0; g < 8; ++g) {
            const __m256i v = _mm256_castps_si256(r[g]);
            _mm256_store_si256(reinterpret_cast<__m256i*>(p + g * 8), v);
            __m256i& s = sum[F::HALVES ? g / 4 : 0];
            s = add_dot_i8(s, _mm256_set1_epi8(1), v);
        }
        for (size_t h = 0; h < (F::HALVES ? 2 : 1); ++h) {
            const __m256i c = OFFSET_X<F> ? _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(sum[h], 7))
                                          : _mm256_setzero_si256();
            _mm256_store_si256(reinterpret_cast<__m256i*>(p + (8 + 2 * h) * 8), c);
        }
    }
    for (size_t b = 0; b < blocks; b += 8) {   // scales: 8 blocks of 8 rows, transposed
        const size_t count = blocks - b < 8 ? blocks - b : 8;
        Scales s[8];
        for (size_t o = 0; o < 8; ++o)
            s[o] = o < rows ? F::scales(w + o * row_len, b, count)
                            : Scales{_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        auto put = [&](size_t vec) {
            transpose8(r);
            for (size_t i = 0; i < count; ++i) _mm256_store_ps(panel + (b + i) * V + vec * 8, r[i]);
        };
        for (size_t o = 0; o < 8; ++o) r[o] = s[o].a;
        put(9);
        if (F::HALVES) { for (size_t o = 0; o < 8; ++o) r[o] = s[o].a2; put(11); }
        if (F::MINS) { for (size_t o = 0; o < 8; ++o) r[o] = s[o].m; put(10); }
    }
}

template <typename F>
static inline __m256i add_products(__m256i acc, const uint8_t* x4, __m256i w) {
    int32_t four;
    __builtin_memcpy(&four, x4, 4);
    const __m256i x = _mm256_set1_epi32(four);
    if (OFFSET_X<F>) return add_dot_i8(acc, x, w);
    const __m256i sx = _mm256_xor_si256(x, _mm256_set1_epi8((char)0x80));   // back to signed
    return add_dot_i8(acc, _mm256_sign_epi8(w, w), _mm256_sign_epi8(sx, w));
}

template <typename F, size_t R>   // R activation rows
static void multiply_panel(float* Y, size_t ldy, size_t rows, const float* panel, const BlockActU8* x, size_t blocks) {
    __m256 acc[8][R];
    for (auto& lane : acc) for (__m256& a : lane) a = _mm256_setzero_ps();
    for (size_t b = 0; b < blocks; ++b) {
        const float* p = panel + b * PANEL_VECS<F> * 8;
        __m256* lane = acc[b % 8];
        constexpr size_t PARTS = F::HALVES ? 2 : 1, GROUPS = 8 / PARTS;
#pragma GCC unroll 2
        for (size_t part = 0; part < PARTS; ++part) {
            const __m256i start = _mm256_load_si256(reinterpret_cast<const __m256i*>(p + (8 + 2 * part) * 8));
            __m256i s[R];
#pragma GCC unroll 8
            for (size_t r = 0; r < R; ++r) s[r] = start;
#pragma GCC unroll 8
            for (size_t g = part * GROUPS; g < (part + 1) * GROUPS; ++g) {
                const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(p + g * 8));
#pragma GCC unroll 8
                for (size_t r = 0; r < R; ++r) s[r] = add_products<F>(s[r], x[r * blocks + b].qs + 4 * g, w);
            }
            const __m256 scale = _mm256_load_ps(p + (9 + 2 * part) * 8);
#pragma GCC unroll 8
            for (size_t r = 0; r < R; ++r)
                lane[r] = _mm256_fmadd_ps(_mm256_mul_ps(scale, _mm256_set1_ps(x[r * blocks + b].d)),
                                          _mm256_cvtepi32_ps(s[r]), lane[r]);
        }
        if (F::MINS) {
            const __m256 m = _mm256_load_ps(p + 10 * 8);
#pragma GCC unroll 8
            for (size_t r = 0; r < R; ++r) lane[r] = _mm256_fnmadd_ps(m, _mm256_set1_ps(x[r * blocks + b].dsum), lane[r]);
        }
    }
    for (size_t r = 0; r < R; ++r) {   // the same tree of additions as hsum()
        auto pair = [&](size_t i) { return _mm256_add_ps(acc[i][r], acc[i + 4][r]); };
        const __m256 y = _mm256_add_ps(_mm256_add_ps(pair(0), pair(2)), _mm256_add_ps(pair(1), pair(3)));
        if (rows == 8) {
            _mm256_storeu_ps(Y + r * ldy, y);
        } else {
            alignas(32) float t[8];
            _mm256_store_ps(t, y);
            for (size_t o = 0; o < rows; ++o) Y[r * ldy + o] = t[o];
        }
    }
}

template <typename F>
static void batch(float* Y, size_t ldy, const typename F::Block* w, size_t rows, const BlockActU8* x, size_t T,
                  size_t n, float* panel) {
    panel += (64 - reinterpret_cast<uintptr_t>(panel) % 64) % 64 / 4;   // align to a cache line
    pack_panel<F>(panel, w, rows, n);
    const size_t blocks = n / QK;
    size_t t = 0;
    for (; t + 4 <= T; t += 4) multiply_panel<F, 4>(Y + t * ldy, ldy, rows, panel, x + t * blocks, blocks);
    for (; t < T; ++t) multiply_panel<F, 1>(Y + t * ldy, ldy, rows, panel, x + t * blocks, blocks);
}

// Must give the same bits as the scalar version, including its rounding: half
// AWAY from zero. The CPU only offers half-to-even, so: truncate, then step one
// further out if the part cut off was at least 0.5.
static void quantize_act_simd(const float* x, BlockAct* y, size_t n) {
    const __m256 sign = _mm256_set1_ps(-0.0f), half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.0f);
    for (size_t b = 0; b < n / QK; ++b, x += QK) {
        __m256 m = _mm256_setzero_ps();
        for (size_t i = 0; i < QK; i += 8) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i)));
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, m);
        float amax = 0.0f;
        for (float v : lanes) amax = v > amax ? v : amax;

        const float d = amax / 127.0f;
        const __m256 id = _mm256_set1_ps(d != 0.0f ? 1.0f / d : 0.0f);
        __m256i q[4];
        for (size_t i = 0; i < 4; ++i) {
            const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + 8 * i), id);
            const __m256 t = _mm256_round_ps(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            const __m256 cut = _mm256_andnot_ps(sign, _mm256_sub_ps(v, t));
            const __m256 step = _mm256_and_ps(_mm256_cmp_ps(cut, half, _CMP_GE_OQ), one);
            q[i] = _mm256_cvttps_epi32(_mm256_add_ps(t, _mm256_or_ps(step, _mm256_and_ps(v, sign))));
        }
        // 4 x 8 int32 -> 32 int8. The pack instructions work inside each 128-bit
        // half, which shuffles the groups; the final permute restores the order.
        const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
        const __m256i qs = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y[b].qs), qs);
        const __m256i s8 = dot_i8_groups(_mm256_set1_epi8(1), qs);
        const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
        const __m128i s2 = _mm_hadd_epi32(s4, s4);
        y[b].d = d;
        y[b].dsum = d * (float)_mm_cvtsi128_si32(_mm_hadd_epi32(s2, s2));
    }
}

// exp() of 8 floats, accurate to about 1e-7 relative.
//
//   e^x = 2^k * e^r   with k = round(x / ln 2), so |r| <= 0.35
//
// 2^k is built directly from the exponent bits of a float; e^r is close enough
// to a short polynomial (coefficients from the Cephes library). ln 2 is split
// into a short exact part and a small correction so r keeps all its digits.
static inline __m256 exp8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));   // keep k in range
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.0f, 1.0f})
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    const __m256i pow2 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2));
}

// Leftover elements go through the same vector code in a padded buffer, so an
// element's result never depends on where in the array it sits.
static inline void copy_tail(float* dst, const float* src, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = src[i];
}

static inline __m256 swiglu8(__m256 g, __m256 up) {
    const __m256 e = exp8(_mm256_xor_ps(g, _mm256_set1_ps(-0.0f)));   // e^-g
    return _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.0f), e)), up);
}

static void swiglu_simd(float* gate, const float* up, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(gate + i, swiglu8(_mm256_loadu_ps(gate + i), _mm256_loadu_ps(up + i)));
    if (i < n) {
        float g[8] = {}, u[8] = {};
        copy_tail(g, gate + i, n - i);
        copy_tail(u, up + i, n - i);
        _mm256_storeu_ps(g, swiglu8(_mm256_loadu_ps(g), _mm256_loadu_ps(u)));
        copy_tail(gate + i, g, n - i);
    }
}

static void softmax_simd(float* x, size_t n) {
    float mx = x[0];
    for (size_t i = 1; i < n; ++i) mx = x[i] > mx ? x[i] : mx;
    const __m256 vmax = _mm256_set1_ps(mx);
    __m256 sum = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 e = exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmax));
        _mm256_storeu_ps(x + i, e);
        sum = _mm256_add_ps(sum, e);
    }
    if (i < n) {
        float t[8];
        for (float& v : t) v = mx - 1000.0f;   // padding: e^-1000, clamped to 1e-38, adds nothing
        copy_tail(t, x + i, n - i);
        const __m256 e = exp8(_mm256_sub_ps(_mm256_loadu_ps(t), vmax));
        _mm256_storeu_ps(t, e);
        copy_tail(x + i, t, n - i);
        sum = _mm256_add_ps(sum, e);
    }
    const float inv = 1.0f / hsum(sum);
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
    for (; i < n; ++i) x[i] *= inv;
}
