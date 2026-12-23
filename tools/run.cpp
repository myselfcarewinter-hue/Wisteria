// wisteria-run: generate text with a GGUF model. See USAGE below, or --help.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "chat.h"
#include "cli.h"
#include "drafter.h"
#include "kernels.h"
#include "model.h"
#include "ollama.h"
#include "platform.h"
#include "session.h"
#include "tokenizer.h"
#include "unicode.h"

using namespace wisteria;
using Clock = std::chrono::steady_clock;

static const char* const USAGE = R"(usage: wisteria-run model.gguf (--prompt TEXT | --interactive | --chat | --tokens 1,2,3) [options]

model.gguf can also be a model Ollama has downloaded, such as ollama:qwen2.5-coder:7b

what to do
  --prompt TEXT       continue TEXT, printing as it is generated
  --interactive       type text line by line; the model continues it and remembers
                      everything so far (commands: /reset /stats /quit)
  --chat              like --interactive, but the model answers you. For chat models
                      ("instruct") that use the ChatML format, such as Qwen2.5
  --tokens 1,2,3      token ids instead of text; prints ids
  --generate N        number of new tokens (default 0; per turn: 64 interactive, 1024 chat)
  --logits FILE       write the float32 logits [tokens, vocab] of the input to FILE

sampling
  --temp T            0 = always the most likely token (default); 0.8 is lively
  --top-k K           only consider the K best tokens (0 = off)
  --top-p P           only consider the best tokens that add up to probability P
  --seed S            same seed, same text
  --repeat-penalty R  above 1, tokens used recently become less likely (1 = off; try 1.1)
  --repeat-last N     how many tokens back that looks (default 64)

speed (never changes the output)
  --threads N         default: half the hardware threads, at most 8
  --kernel NAME       scalar, avx2 or avxvnni (default: best for this CPU)
  --draft lookup      guess ahead by looking for the same words earlier in the text
  --draft MODEL       guess ahead with a smaller model of the same family
  --no-cache          recompute everything for each token, for comparison
  --ctx N             interactive and chat: how many tokens it can remember (default 2048)
)";

static std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> ids;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        ids.push_back(cli::parse_num<int32_t>("--tokens", s.substr(i, j - i)));
        i = j + 1;
    }
    return ids;
}

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Prints token text as it arrives, holding back incomplete UTF-8 characters.
class Streamer {
public:
    explicit Streamer(const Tokenizer& tok) : tok_(tok) {}
    bool operator()(int32_t id) {   // returns false at end of text
        if (tok_.is_end(id)) return false;
        held_ += tok_.token_bytes(id);
        write(unicode::utf8_complete_prefix(held_));
        return true;
    }
    void finish() { write(held_.size()); std::printf("\n"); std::fflush(stdout); }

private:
    void write(size_t n) {
        std::fwrite(held_.data(), 1, n, stdout);
        std::fflush(stdout);
        held_.erase(0, n);
    }
    const Tokenizer& tok_;
    std::string held_;
};

// Prefill and decode are different workloads, so report them apart.
static void print_stats(const LlamaModel::GenerateStats& st) {
    std::fprintf(stderr, "prefill: %zu tokens in %.1f ms (%.2f tok/s)\n", st.n_prompt, st.prefill_ms,
                 (double)st.n_prompt * 1000.0 / st.prefill_ms);
    if (st.n_decode_calls > 0)   // the first new token came out of the prefill
        std::fprintf(stderr, "decode:  %zu tokens in %.1f ms (%.2f tok/s)\n", st.n_generated - 1, st.decode_ms,
                     (double)(st.n_generated - 1) * 1000.0 / st.decode_ms);
    if (st.n_drafted > 0)
        std::fprintf(stderr, "guesses: %zu of %zu right, %zu model calls\n", st.n_accepted, st.n_drafted,
                     st.n_decode_calls);
}

static void print_text(std::string_view text) {
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::fflush(stdout);
}

// Reads lines and hands them to `turn` until /quit or end of input.
static void repl(Session& session, const LlamaModel::GenerateStats& st, const char* what,
                 const std::function<void()>& reset, const std::function<void(const std::string&)>& turn) {
    std::fprintf(stderr, "Type text and press Enter; the model %s it. Commands: /reset /stats /quit\n", what);
    std::string line;
    while (std::fprintf(stderr, "> "), platform::read_line(line)) {
        if (line == "/quit") break;
        if (line == "/reset") { reset(); std::fprintf(stderr, "(conversation forgotten)\n"); continue; }
        if (line == "/stats") {
            if (st.n_prompt) print_stats(st);
            std::fprintf(stderr, "context: %zu of %zu tokens used\n", session.size(), session.capacity());
            continue;
        }
        if (!line.empty() && line[0] == '/') {
            std::fprintf(stderr, "unknown command; there are /reset, /stats and /quit\n");
            continue;
        }
        try {
            turn(line);
        } catch (const std::exception& e) {   // e.g. context full: explain and go on
            std::fprintf(stderr, "error: %s. Use /reset to start over.\n", e.what());
        }
    }
}

static void run_chat(const LlamaModel& model, const Tokenizer& tok, Sampler& sampler, int n_new, size_t ctx,
                     Drafter* drafter) {
    Chat chat(model, tok, ctx);
    chat.session().set_drafter(drafter);
    LlamaModel::GenerateStats st;
    repl(chat.session(), st, "answers", [&] { chat.reset(); }, [&](const std::string& line) {
        if (line.empty()) return;
        chat.ask(line, n_new, sampler, [](std::string_view text, bool) { print_text(text); return true; }, &st);
        print_text("\n");
    });
}

static void run_interactive(const LlamaModel& model, const Tokenizer& tok, Sampler& sampler, int n_new, size_t ctx,
                            Drafter* drafter) {
    Session session(model, std::min<size_t>(ctx, model.config().context_len));
    session.set_drafter(drafter);
    LlamaModel::GenerateStats st;
    repl(session, st, "continues", [&] { session.reset(); }, [&](const std::string& line) {
        if (line.empty() && session.size() == 0) return;
        // Later lines start on a new line of the text. An empty line just means
        // "go on". Typed text never turns into control tokens (parse_special off).
        Streamer out(tok);
        session.generate(tok.encode(session.size() > 0 && !line.empty() ? "\n" + line : line, false), n_new, sampler,
                         std::ref(out), &st);
        out.finish();
    });
}

int main(int argc, char** argv) {
    platform::enable_utf8_console();
    platform::disable_power_throttling();
    const std::vector<std::string> args = platform::utf8_args(argc, argv);
    for (const std::string& a : args)
        if (a == "--help" || a == "-h") { std::fputs(USAGE, stdout); return 0; }
    if (args.size() < 3) { std::fputs(USAGE, stderr); return 2; }
    std::string model_path, logits_path, prompt, draft;
    std::vector<int32_t> tokens;
    bool have_prompt = false, interactive = false, chat = false;
    int n_generate = 0;
    size_t ctx = 2048;
    SamplerConfig sc;
    bool have_seed = false, use_cache = true;

    try {
        model_path = resolve_model(args[1]);
        // Half the hardware threads is about the number of physical cores.
        // Changing it (--threads) affects speed only, never the output.
        ops::set_num_threads(std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u));
        for (size_t i = 2; i < args.size(); ++i) {
            const std::string& a = args[i];
            if (a == "--no-cache") { use_cache = false; continue; }
            if (a == "--interactive") { interactive = true; continue; }
            if (a == "--chat") { interactive = chat = true; continue; }
            if (i + 1 >= args.size()) throw std::runtime_error("unknown argument or missing value: " + a);
            const std::string& val = args[++i];
            if (a == "--tokens") tokens = parse_ids(val);
            else if (a == "--prompt") { prompt = val; have_prompt = true; }
            else if (a == "--logits") logits_path = val;
            else if (a == "--generate") n_generate = cli::parse_num<int>(a, val);
            else if (a == "--ctx") ctx = cli::parse_num<size_t>(a, val);
            else if (a == "--threads") ops::set_num_threads(cli::parse_num<size_t>(a, val));
            else if (a == "--kernel") select_kernels(val);
            else if (a == "--temp") sc.temperature = cli::parse_num<float>(a, val);
            else if (a == "--top-k") sc.top_k = cli::parse_num<int>(a, val);
            else if (a == "--top-p") sc.top_p = cli::parse_num<float>(a, val);
            else if (a == "--repeat-penalty") sc.repeat_penalty = cli::parse_num<float>(a, val);
            else if (a == "--repeat-last") sc.repeat_last = cli::parse_num<int>(a, val);
            else if (a == "--draft") draft = val;
            else if (a == "--seed") { sc.seed = cli::parse_num<uint64_t>(a, val); have_seed = true; }
            else throw std::runtime_error("unknown argument: " + a);
        }
        if (!draft.empty() && !use_cache) throw std::runtime_error("--draft needs the KV cache: remove --no-cache");
        if (!have_seed) sc.seed = std::random_device{}();
        Sampler sampler(sc);   // validates the settings before the slow part

        auto t0 = Clock::now();
        LlamaModel model(model_path);
        Tokenizer tok(model.gguf());
        std::fprintf(stderr, "loaded %s in %.1f ms\n  %s\n", model_path.c_str(), ms_since(t0),
                     model.config().summary().c_str());

        sampler.never_penalize(tok.end_ids());
        std::unique_ptr<Drafter> drafter;
        // The draft model has a KV cache too, so give it no more room than needed.
        const auto load_drafter = [&](size_t capacity) { if (!draft.empty()) drafter = make_drafter(draft, tok, capacity); };

        if (interactive) {
            load_drafter(ctx);
            const int n = n_generate > 0 ? n_generate : chat ? 1024 : 64;
            (chat ? run_chat : run_interactive)(model, tok, sampler, n, ctx, drafter.get());
            return 0;
        }

        if (have_prompt) {
            tokens = tok.encode(prompt);
            std::fprintf(stderr, "prompt: %zu tokens\n", tokens.size());
        }
        if (tokens.empty()) throw std::runtime_error("no input tokens (use --prompt, --interactive or --tokens)");

        if (!logits_path.empty()) {
            t0 = Clock::now();
            std::vector<float> logits = model.forward(tokens);
            std::fprintf(stderr, "forward over %zu tokens: %.1f ms\n", tokens.size(), ms_since(t0));
            FILE* f = std::fopen(logits_path.c_str(), "wb");
            if (!f) throw std::runtime_error("cannot write " + logits_path);
            std::fwrite(logits.data(), sizeof(float), logits.size(), f);
            std::fclose(f);
        }

        if (n_generate > 0) {
            LlamaModel::GenerateStats st;
            load_drafter(tokens.size() + (size_t)n_generate);
            const auto generate = [&](const std::function<bool(int32_t)>& on_token) {
                if (!drafter) return model.generate(tokens, n_generate, sampler, on_token, &st, use_cache);
                Session session(model, std::min<size_t>(model.config().context_len, tokens.size() + (size_t)n_generate - 1));
                session.set_drafter(drafter.get());
                std::vector<int32_t> all = tokens;
                const std::vector<int32_t> fresh = session.generate(tokens, n_generate, sampler, on_token, &st);
                all.insert(all.end(), fresh.begin(), fresh.end());
                return all;
            };
            if (have_prompt) {
                std::printf("%s", prompt.c_str());
                Streamer out(tok);
                generate(std::ref(out));
                out.finish();
            } else {
                auto until_eos = [&](int32_t id) { return !tok.is_end(id); };
                const std::vector<int32_t> out = generate(until_eos);
                for (size_t i = 0; i < out.size(); ++i) std::printf("%s%d", i ? "," : "", out[i]);
                std::printf("\n");
                std::fflush(stdout);
            }
            print_stats(st);
            if (use_cache) std::fprintf(stderr, "KV cache: %.1f MiB\n", (double)st.cache_bytes / (1024.0 * 1024.0));
            else std::fprintf(stderr, "KV cache: off\n");
            if (sc.temperature > 0) std::fprintf(stderr, "seed: %llu\n", (unsigned long long)sc.seed);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
