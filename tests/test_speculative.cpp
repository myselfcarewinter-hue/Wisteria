// Speculative decoding may only change the speed, never the text. Every case
// compares with a plain run: same tokens, same end state.
#include <algorithm>

#include "check.h"
#include "drafter.h"
#include "ops.h"
#include "session.h"

using namespace wisteria;
using Ids = std::vector<int32_t>;

// Guesses from a list prepared by the test: right, wrong or illegal on purpose.
struct ScriptedDrafter : Drafter {
    explicit ScriptedDrafter(Ids text) : text_(std::move(text)) {}
    Ids draft(const Ids& history, size_t max) override {
        const size_t from = std::min(history.size(), text_.size()), to = std::min(from + max, text_.size());
        return Ids(text_.begin() + (long)from, text_.begin() + (long)to);
    }
    Ids text_;
};

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: %s model.gguf draft-model.gguf\n", argv[0]); return 2; }
    ops::set_num_threads(4);
    const LlamaModel model(argv[1]);
    const Ids a = {504, 3575, 282, 4649, 314}, b = {198, 788, 3575, 282};
    const SamplerConfig greedy{}, lively{0.8f, 40, 0.95f, 7}, no_repeat{0.8f, 0, 1.f, 3, 1.3f, 32};

    struct Result {
        Ids first, second;
        size_t size;
        LlamaModel::GenerateStats st;
        bool operator==(const Result& o) const { return first == o.first && second == o.second && size == o.size; }
    };
    // Two turns, so that a wrong cache after the first shows up in the second.
    auto two_turns = [&](Drafter* d, SamplerConfig cfg, int n = 40, size_t capacity = 200, int refuse_at = -1) {
        Session s(model, capacity);
        s.set_drafter(d);
        Sampler sampler(cfg);
        Result r;
        int count = 0;
        r.first = s.generate(a, n, sampler, [&](int32_t) { return ++count != refuse_at; }, &r.st);
        if (s.size() + b.size() < capacity) r.second = s.generate(b, 10, sampler);
        r.size = s.size();
        return r;
    };
    Ids right = a;   // what the model will really say
    { const Ids r = two_turns(nullptr, greedy).first; right.insert(right.end(), r.begin(), r.end()); }

    test_case("right guesses: same text, far fewer model calls", [&] {
        ScriptedDrafter d(right);
        const Result plain = two_turns(nullptr, greedy), fast = two_turns(&d, greedy);
        CHECK(fast == plain);
        CHECK(plain.st.n_decode_calls == 39 && plain.st.n_drafted == 0);
        CHECK(fast.st.n_decode_calls < 12);
        CHECK(fast.st.n_accepted == fast.st.n_drafted && fast.st.n_accepted > 25);
        CHECK(fast.st.n_generated == 40);
    });
    test_case("wrong guesses: same text", [&] {
        ScriptedDrafter d(Ids(100, 5));
        const Result fast = two_turns(&d, greedy);
        CHECK(fast == two_turns(nullptr, greedy));
        CHECK(fast.st.n_drafted > 0 && fast.st.n_accepted == 0);
    });
    test_case("partly right guesses: same text", [&] {
        Ids mixed = right;
        for (size_t i = 7; i < mixed.size(); i += 6) mixed[i] = 5;
        ScriptedDrafter d(mixed);
        const Result fast = two_turns(&d, greedy);
        CHECK(fast == two_turns(nullptr, greedy));
        CHECK(fast.st.n_accepted > 0 && fast.st.n_accepted < fast.st.n_drafted);
    });
    test_case("guesses outside the vocabulary are ignored", [&] {
        ScriptedDrafter d(Ids(100, 1 << 30)), e(Ids(100, -1));
        CHECK(two_turns(&d, greedy) == two_turns(nullptr, greedy));
        CHECK(two_turns(&e, greedy) == two_turns(nullptr, greedy));
    });
    LookupDrafter lookup;
    ModelDrafter small(argv[2], 200);
    for (Drafter* d : {(Drafter*)&lookup, (Drafter*)&small}) {
        const std::string name = d == &lookup ? "lookup" : "small model";
        test_case((name + ": same text with greedy, random and penalized sampling").c_str(), [&] {
            for (const SamplerConfig& c : {greedy, lively, no_repeat}) {
                const Result fast = two_turns(d, c);
                CHECK(fast == two_turns(nullptr, c));
            }
            CHECK(two_turns(d, greedy).st.n_accepted > 0);
        });
        test_case((name + ": same text when the length limit or the context cuts it off").c_str(), [&] {
            for (int n : {1, 2, 3, 9}) CHECK(two_turns(d, greedy, n) == two_turns(nullptr, greedy, n));
            for (size_t cap : {6, 7, 12, 21}) CHECK(two_turns(d, greedy, 40, cap) == two_turns(nullptr, greedy, 40, cap));
        });
    }
    test_case("stopping in the middle of a batch keeps exactly the accepted tokens", [&] {
        ScriptedDrafter d(right);
        for (int at = 1; at < 16; ++at) CHECK(two_turns(&d, greedy, 40, 200, at) == two_turns(nullptr, greedy, 40, 200, at));
    });
    test_case("guessed() marks the tokens that came from the drafter", [&] {
        ScriptedDrafter d(right);
        Session s(model, 100);
        s.set_drafter(&d);
        Sampler sampler(greedy);
        size_t n = 0;
        LlamaModel::GenerateStats st;
        s.generate(a, 30, sampler, [&](int32_t) { n += s.guessed(); return true; }, &st);
        CHECK(n == st.n_accepted && n > 15);
    });
    test_case("lookup copies what followed the same words last time", [&] {
        CHECK(lookup.draft({1, 2, 3, 4, 5, 9, 2, 3}, 2) == (Ids{4, 5}));
        CHECK(lookup.draft({1, 2, 3, 4, 5, 9, 2, 3}, 9) == (Ids{4, 5, 9, 2, 3}));
        CHECK(lookup.draft({7, 2, 3, 4, 8, 2, 3, 5, 7, 2, 3}, 1) == Ids{4});   // the longer match (7,2,3) wins
        CHECK(lookup.draft({7, 2, 3, 4, 8, 2, 3, 5, 6, 2, 3}, 1) == Ids{5});   // equal length: the later one
        CHECK(lookup.draft({1, 2, 3}, 4).empty());
        CHECK(lookup.draft({3}, 4).empty());
        CHECK(lookup.draft({}, 4).empty());
    });
    return test_summary();
}
