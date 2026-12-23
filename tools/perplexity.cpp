// wisteria-perplexity: how well does a model predict a text?
//
//   wisteria-perplexity model.gguf text.txt [--ctx 256] [--chunks N] [--threads N] [--nll out.bin]
//
// perplexity = exp( average of -log p(actual next token) ). A perplexity of 20
// means the model is as unsure as if it chose uniformly among 20 tokens.
// Lower is better, and it is the standard way to measure quantization damage.
//
// Same convention as llama.cpp: cut the text into chunks of `ctx` tokens and
// score only the second half of each, so every prediction has real context.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "cli.h"
#include "model.h"
#include "ollama.h"
#include "platform.h"
#include "tokenizer.h"

using namespace wisteria;

// -log softmax(logits)[target], via log-sum-exp so nothing overflows.
static double nll_of(const float* logits, size_t n, int32_t target) {
    float mx = logits[0];
    for (size_t i = 1; i < n; ++i) mx = std::max(mx, logits[i]);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += std::exp((double)logits[i] - mx);
    return std::log(sum) + mx - logits[target];
}

int main(int argc, char** argv) {
    platform::enable_utf8_console();
    platform::disable_power_throttling();
    const std::vector<std::string> args = platform::utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s model.gguf text.txt [--ctx N] [--chunks N] [--threads N] [--nll out.bin]\n",
                     args[0].c_str());
        return 2;
    }
    try {
        size_t ctx = 256, max_chunks = SIZE_MAX, n_threads = 1;
        std::string nll_path;
        for (size_t i = 3; i < args.size(); i += 2) {
            if (i + 1 >= args.size()) throw std::runtime_error("missing value for " + args[i]);
            if (args[i] == "--ctx") ctx = cli::parse_num<size_t>(args[i], args[i + 1]);
            else if (args[i] == "--chunks") max_chunks = cli::parse_num<size_t>(args[i], args[i + 1]);
            else if (args[i] == "--threads") n_threads = cli::parse_num<size_t>(args[i], args[i + 1]);
            else if (args[i] == "--nll") nll_path = args[i + 1];
            else throw std::runtime_error("unknown argument: " + args[i]);
        }
        if (n_threads < 1 || n_threads > 64) throw std::runtime_error("--threads must be 1..64");

        const LlamaModel model(resolve_model(args[1]));
        const Tokenizer tok(model.gguf());
        if (ctx < 4 || ctx > model.config().context_len) throw std::runtime_error("--ctx out of range");

        std::ifstream f(std::filesystem::path(std::u8string(args[2].begin(), args[2].end())), std::ios::binary);
        if (!f) throw std::runtime_error("cannot read " + args[2]);
        const std::string text((std::istreambuf_iterator<char>(f)), {});
        const std::vector<int32_t> ids = tok.encode(text, false);
        const size_t n_chunks = std::min(max_chunks, ids.size() / ctx);
        if (n_chunks == 0)
            throw std::runtime_error("text too short: " + std::to_string(ids.size()) + " tokens, need at least " +
                                     std::to_string(ctx));

        const size_t V = model.config().vocab_size, first = ctx / 2, per_chunk = ctx - 1 - first;
        std::vector<double> nll(n_chunks * per_chunk);

        // Chunks are independent and the model is read-only, so threads just
        // take the next chunk until none are left; each has its own KV cache.
        std::atomic<size_t> next{0};
        std::mutex error_mutex;
        std::string error;
        auto worker = [&] {
            try {
                KVCache cache(model.config(), ctx);
                for (size_t c; (c = next++) < n_chunks;) {
                    std::vector<int32_t> chunk(ids.begin() + (std::ptrdiff_t)(c * ctx),
                                               ids.begin() + (std::ptrdiff_t)((c + 1) * ctx));
                    if (tok.add_bos()) chunk[0] = tok.bos_id();
                    const auto mid = chunk.begin() + (std::ptrdiff_t)first;
                    cache.truncate(0);
                    model.forward_cached({chunk.begin(), mid}, cache, false);   // context only: skip its logits
                    const std::vector<float> logits = model.forward_cached({mid, chunk.end() - 1}, cache, true);
                    for (size_t j = 0; j < per_chunk; ++j)
                        nll[c * per_chunk + j] = nll_of(logits.data() + j * V, V, chunk[first + j + 1]);
                }
            } catch (const std::exception& e) {
                const std::lock_guard<std::mutex> lock(error_mutex);
                error = e.what();
                next = n_chunks;   // tell the others to stop
            }
        };
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> pool;
        for (size_t i = 0; i < std::min(n_threads, n_chunks); ++i) pool.emplace_back(worker);
        for (std::thread& t : pool) t.join();
        if (!error.empty()) throw std::runtime_error(error);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        double sum = 0.0;
        for (double x : nll) sum += x;
        std::fprintf(stderr, "%zu chunks of %zu tokens, %zu scored, %.1f s\n", n_chunks, ctx, nll.size(), s);
        std::printf("perplexity %.4f\n", std::exp(sum / (double)nll.size()));

        if (!nll_path.empty()) {
            std::ofstream o(std::filesystem::path(std::u8string(nll_path.begin(), nll_path.end())), std::ios::binary);
            o.write(reinterpret_cast<const char*>(nll.data()), (std::streamsize)(nll.size() * sizeof(double)));
            if (!o) throw std::runtime_error("cannot write " + nll_path);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
