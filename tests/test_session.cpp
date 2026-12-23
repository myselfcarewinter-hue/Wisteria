// A conversation in several turns must equal one long run over the same tokens.
#include "session.h"

#include "check.h"
#include "ops.h"
#include "unicode.h"

using namespace wisteria;
using Ids = std::vector<int32_t>;

static Ids operator+(Ids a, const Ids& b) { a.insert(a.end(), b.begin(), b.end()); return a; }
static Ids tail(const Ids& all, size_t from) { return Ids(all.begin() + (long)from, all.end()); }

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s model.gguf\n", argv[0]); return 2; }
    ops::set_num_threads(4);
    const LlamaModel model(argv[1]);
    const Ids a = {504, 3575, 282, 4649, 314}, b = {198, 788, 3575, 282};
    Sampler greedy({});
    auto fresh = [&](const Ids& prompt, int n) { return tail(model.generate(prompt, n, greedy), prompt.size()); };

    test_case("the first turn equals a one-shot run", [&] {
        Session s(model, 64);
        CHECK(s.generate(a, 6, greedy) == fresh(a, 6));
        CHECK(s.size() == a.size() + 6);
    });
    test_case("the second turn sees everything before it, including the last sampled token", [&] {
        Session s(model, 64);
        const Ids r1 = s.generate(a, 6, greedy);
        CHECK(r1.size() == 6);
        LlamaModel::GenerateStats st;
        CHECK(s.generate(b, 6, greedy, {}, &st) == fresh(a + r1 + b, 6));
        CHECK(st.n_prompt == b.size() + 1);   // only the new tokens and the pending one were processed
    });
    test_case("an empty turn continues the text", [&] {
        Session s(model, 64);
        const Ids r1 = s.generate(a, 4, greedy);
        CHECK(r1 + s.generate({}, 4, greedy) == fresh(a, 8));
    });
    test_case("a token refused by on_token is returned but not kept", [&] {
        Session s(model, 64);
        int n = 0;
        const Ids r1 = s.generate(a, 6, greedy, [&](int32_t) { return ++n < 3; });
        CHECK(r1.size() == 3);
        CHECK(s.size() == a.size() + 2);
        CHECK(s.generate(b, 5, greedy) == fresh(a + Ids(r1.begin(), r1.begin() + 2) + b, 5));
    });
    test_case("a prompt longer than one internal batch gives the same bits, and a bad one changes nothing", [&] {
        Ids lng;
        for (int i = 0; i < 600; ++i) lng.push_back((i * 7919 + 100) % 40000);
        const std::vector<float> all = model.forward(lng);
        const float* last = all.data() + (lng.size() - 1) * model.config().vocab_size;
        Session s(model, 700);
        CHECK(s.generate(lng, 1, greedy) == Ids{(int32_t)greedy.sample(last, model.config().vocab_size)});
        const size_t size = s.size();
        lng.resize(60);
        Session t(model, 700);
        const Ids r1 = t.generate(a, 2, greedy);
        Ids bad(400, 5);
        bad[399] = -1;   // in the second batch
        CHECK_THROWS(t.generate(bad, 1, greedy));
        CHECK(size == 601 && t.size() == a.size() + 2);
        CHECK(t.generate(b, 2, greedy) == fresh(a + r1 + b, 2));
    });
    test_case("reset starts over", [&] {
        Session s(model, 64);
        s.generate(b, 5, greedy);
        s.reset();
        CHECK(s.size() == 0);
        CHECK(s.generate(a, 6, greedy) == fresh(a, 6));
    });
    test_case("a full session stops, and too much input is refused without damage", [&] {
        Session s(model, 8);
        CHECK(s.generate(a, 100, greedy) == fresh(a, 4));   // the 4th new token no longer fits in the cache
        for (const Ids& more : {Ids{1}, Ids{}}) {   // exactly full: must say so in words the user understands
            std::string error;
            try { s.generate(more, 1, greedy); } catch (const std::exception& e) { error = e.what(); }
            CHECK(error.find("no longer fits in the context") != std::string::npos);
        }
        Session t(model, 12);
        const Ids r1 = t.generate(a, 2, greedy);
        CHECK_THROWS(t.generate(a + a, 1, greedy));
        CHECK(t.generate(b, 2, greedy) == fresh(a + r1 + b, 2));
    });
    test_case("streaming holds back half a UTF-8 character", [] {
        const std::string emoji = "\xF0\x9F\x98\x80";   // 4 bytes
        for (size_t n = 0; n < 4; ++n) CHECK(unicode::utf8_complete_prefix("ab" + emoji.substr(0, n)) == 2);
        CHECK(unicode::utf8_complete_prefix("ab" + emoji) == 6);
        CHECK(unicode::utf8_complete_prefix("") == 0);
        CHECK(unicode::utf8_complete_prefix("\x80\x80\x80\x80") == 4);   // junk is passed on, never kept forever
    });
    test_case("nothing to continue from is an error", [&] {
        Session s(model, 8);
        CHECK_THROWS(s.generate({}, 3, greedy));
    });
    return test_summary();
}
