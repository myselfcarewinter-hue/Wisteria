// The KV cache must be invisible: however a sequence is split into calls, the
// logits must be the SAME BITS as one full forward pass. (Exact equality is
// possible because the scalar kernels treat every row independently. If a later
// SIMD kernel handles rows in blocks, this may need a tolerance.)
//
// Run: build/test-kv-cache models/smollm2-135m-f32.gguf
#include "kv_cache.h"

#include <cstring>

#include "check.h"
#include "model.h"

using namespace wisteria;
using Vec = std::vector<float>;
using Ids = std::vector<int32_t>;

static bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s model-f32.gguf\n", argv[0]); return 2; }
    ops::set_num_threads(4);   // threads must be invisible too
    const LlamaModel model(argv[1]);
    const LlamaConfig& cfg = model.config();
    const size_t V = cfg.vocab_size;
    const Ids ids = {504, 3575, 282, 4649, 314, 260, 1343, 28, 284, 357, 506, 253};
    const Vec full = model.forward(ids);

    auto feed = [&](KVCache& c, size_t from, size_t to, bool all = true) {
        return model.forward_cached(Ids(ids.begin() + (long)from, ids.begin() + (long)to), c, all);
    };
    auto matches_full = [&](const Vec& got, size_t from, size_t to) {
        return got.size() == (to - from) * V && same_bits(got.data(), full.data() + from * V, got.size());
    };

    test_case("one token at a time equals the full pass", [&] {
        KVCache c(cfg, ids.size());
        for (size_t t = 0; t < ids.size(); ++t) {
            CHECK(matches_full(feed(c, t, t + 1), t, t + 1));
            CHECK(c.size() == t + 1);
        }
    });
    test_case("uneven chunks equal the full pass", [&] {
        KVCache c(cfg, 64);   // capacity larger than needed must not matter
        CHECK(matches_full(feed(c, 0, 5), 0, 5));
        CHECK(matches_full(feed(c, 5, 6), 5, 6));
        CHECK(matches_full(feed(c, 6, 12), 6, 12));
    });
    test_case("last-only logits equal the last row", [&] {
        KVCache c(cfg, ids.size());
        CHECK(matches_full(feed(c, 0, 12, false), 11, 12));
    });
    test_case("truncate rewinds, and new tokens overwrite the old ones", [&] {
        KVCache c(cfg, ids.size());
        feed(c, 0, 4, false);
        model.forward_cached({1, 2, 3}, c, false);   // a wrong turn
        c.truncate(4);
        CHECK(c.size() == 4);
        CHECK(matches_full(feed(c, 4, 12), 4, 12));
        CHECK_THROWS(c.truncate(13));
    });
    test_case("rejected calls leave the cache usable", [&] {
        KVCache c(cfg, 6);
        feed(c, 0, 5, false);
        CHECK_THROWS(feed(c, 5, 7));                               // 7 > capacity 6
        CHECK_THROWS(model.forward_cached({(int32_t)V}, c, false));  // no such token
        CHECK_THROWS(model.forward_cached({}, c, false));
        CHECK(c.size() == 5);
        CHECK(matches_full(feed(c, 5, 6), 5, 6));
    });
    test_case("a cache built for another model is rejected", [&] {
        LlamaConfig other = cfg;
        other.n_layers -= 1;
        KVCache c(other, 8);
        CHECK_THROWS(model.forward_cached({1}, c, false));
        CHECK_THROWS(KVCache(cfg, 0));
        CHECK_THROWS(KVCache(cfg, (size_t)cfg.context_len + 1));
    });
    test_case("memory is 2 * L * kv_dim floats per position", [&] {
        CHECK(KVCache(cfg, 10).bytes() == 10ull * 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * sizeof(float));
    });
    return test_summary();
}
