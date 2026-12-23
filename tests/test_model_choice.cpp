// Which model should run on this computer?
#include "check.h"
#include "model_choice.h"

using namespace wisteria;

static constexpr uint64_t GB = 1ull << 30, BILLION = 1'000'000'000;

static ModelInfo model(const char* name, double billions, double gb, const char* problem = "") {
    ModelInfo m;
    m.name = name;
    m.weights = (uint64_t)(billions * BILLION);
    m.bytes = (uint64_t)(gb * GB);
    m.cache_bytes = GB / 4;
    m.problem = problem;
    return m;
}
static std::string chosen(std::vector<ModelInfo> all, double memory_gb) {
    const int i = choose_model(all, (uint64_t)(memory_gb * GB), BILLION);
    return i < 0 ? "" : all[(size_t)i].name;
}

int main() {
    const std::vector<ModelInfo> all = {model("toy", .135, .1), model("1.5b", 1.5, .9), model("7b", 7.6, 4.4), model("70b", 70, 40),
                                        model("llama3.1", 8, 4.6, "not supported")};
    test_case("the largest model that fits", [&] {
        CHECK(chosen(all, 15.7) == "7b");
        CHECK(chosen(all, 7.3) == "7b");     // sold as 8 GB; graphics take a part
        CHECK(chosen(all, 6) == "1.5b");
        CHECK(chosen(all, 3.7) == "1.5b");   // sold as 4 GB
        CHECK(chosen(all, 2) == "");
    });
    test_case("but not one that would take minutes per sentence", [&] { CHECK(chosen(all, 128) == "7b"); });
    test_case("a slow model is better than none", [&] { CHECK(chosen({model("70b", 70, 40)}, 128) == "70b"); });
    test_case("never a toy or an unsupported one", [&] {
        CHECK(chosen({all[0], all[4]}, 64) == "");
        CHECK(chosen({}, 64) == "");
    });
    test_case("every model that is not used gets a reason", [&] {
        std::vector<ModelInfo> v = all;
        CHECK(choose_model(v, 2 * GB, BILLION) == -1);
        for (const ModelInfo& m : v) CHECK(!m.problem.empty());
        CHECK(v[2].problem.find("memory") != std::string::npos);
        CHECK(v[4].problem == "not supported");
    });
    return test_summary();
}
