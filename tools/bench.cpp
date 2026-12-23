// wisteria-bench: speed, measured the way llama-bench does.
//
//   wisteria-bench model.gguf [--pp 128] [--tg 64] [--reps 3] [--threads 4] [--kernel NAME]
//
//   pp  prompt processing: `pp` tokens in one batch, into an empty cache
//   tg  text generation: `tg` tokens one at a time, into an empty cache
//
// Token ids are arbitrary (speed does not depend on them) and nothing is
// sampled. One warm-up run is discarded. Prints: pp tok/s, tg tok/s (medians).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>

#include "cli.h"
#include "kernels.h"
#include "model.h"
#include "ollama.h"
#include "platform.h"

using namespace wisteria;

template <typename F>
static double tokens_per_second(size_t n_tokens, int reps, const F& run) {
    std::vector<double> speed;
    for (int r = 0; r <= reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        run();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (r > 0) speed.push_back((double)n_tokens / s);   // r == 0 is the warm-up
    }
    std::sort(speed.begin(), speed.end());
    return (speed[(speed.size() - 1) / 2] + speed[speed.size() / 2]) / 2;
}

int main(int argc, char** argv) {
    platform::disable_power_throttling();
    const std::vector<std::string> args = platform::utf8_args(argc, argv);
    try {
        if (args.size() < 2 || args.size() % 2 != 0)
            throw std::runtime_error("usage: wisteria-bench model.gguf [--pp N] [--tg N] [--reps N] [--threads N] [--kernel NAME]");
        size_t pp = 128, tg = 64, threads = 1;
        int reps = 3;
        for (size_t i = 2; i < args.size(); i += 2) {
            const std::string &a = args[i], &v = args[i + 1];
            if (a == "--pp") pp = cli::parse_num<size_t>(a, v);
            else if (a == "--tg") tg = cli::parse_num<size_t>(a, v);
            else if (a == "--reps") reps = cli::parse_num<int>(a, v);
            else if (a == "--threads") threads = cli::parse_num<size_t>(a, v);
            else if (a == "--kernel") select_kernels(v);
            else throw std::runtime_error("unknown argument: " + a);
        }
        if (pp < 1 || tg < 1 || reps < 1) throw std::runtime_error("--pp, --tg and --reps must be at least 1");
        ops::set_num_threads(threads);

        const LlamaModel model(resolve_model(args[1]));
        KVCache cache(model.config(), std::max(pp, tg));
        std::vector<int32_t> prompt(pp);
        for (size_t i = 0; i < pp; ++i) prompt[i] = (int32_t)((i * 7919 + 100) % model.config().vocab_size);

        const double pp_speed = tokens_per_second(pp, reps, [&] {
            cache.truncate(0);
            model.forward_cached(prompt, cache, false);
        });
        const double tg_speed = tokens_per_second(tg, reps, [&] {
            cache.truncate(0);
            for (size_t i = 0; i < tg; ++i) model.forward_cached({prompt[i % pp]}, cache, false);
        });
        std::printf("%.2f %.2f\n", pp_speed, tg_speed);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
