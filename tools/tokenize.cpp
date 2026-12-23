// wisteria-tokenize: run the BPE tokenizer from a GGUF file.
//
//   wisteria-tokenize model.gguf "Hello world"
//       shows the pre-tokenizer words, then each token id with its text
//   wisteria-tokenize model.gguf --batch in.bin [--no-special]
//       in.bin = repeated [u32 little-endian length][UTF-8 bytes];
//       prints one line per record: "<ids comma-separated>\t<roundtrip 0/1>"
//       and the encoding throughput on stderr (used by the tests)
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "gguf.h"
#include "platform.h"
#include "tokenizer.h"

using namespace wisteria;

// Show control characters visibly: "\n" instead of a raw line break.
static std::string visible(std::string_view s) {
    std::string out;
    for (char c : s) {
        if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else if (c == '\r') out += "\\r";
        else out += c;
    }
    return out;
}

static int run_batch(const Tokenizer& tok, const std::string& path, bool special) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::string blob((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    std::vector<std::string_view> records;
    for (size_t p = 0; p < blob.size();) {
        if (blob.size() - p < 4) throw std::runtime_error("truncated batch file");
        uint32_t n;
        std::memcpy(&n, blob.data() + p, 4);
        p += 4;
        if (n > blob.size() - p) throw std::runtime_error("truncated batch record");
        records.emplace_back(blob.data() + p, n);
        p += n;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<int32_t>> all;
    all.reserve(records.size());
    size_t n_tokens = 0;
    for (std::string_view r : records) {
        all.push_back(tok.encode(r, special));
        n_tokens += all.back().size();
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    for (size_t i = 0; i < records.size(); ++i) {
        const auto& ids = all[i];
        for (size_t j = 0; j < ids.size(); ++j) std::printf("%s%d", j ? "," : "", ids[j]);
        std::printf("\t%d\n", tok.decode(ids) == records[i] ? 1 : 0);
    }
    std::fprintf(stderr, "encoded %zu records, %.2f MB -> %zu tokens in %.3f s (%.1f MB/s, %.2f bytes/token)\n",
                 records.size(), blob.size() / 1e6, n_tokens, sec, blob.size() / 1e6 / sec,
                 n_tokens ? (double)blob.size() / n_tokens : 0.0);
    return 0;
}

int main(int argc, char** argv) {
    platform::enable_utf8_console();
    std::vector<std::string> args = platform::utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s model.gguf \"text\" | --batch in.bin [--no-special]\n", args[0].c_str());
        return 2;
    }
    try {
        GgufFile f(args[1]);
        Tokenizer tok(f);
        bool special = true;
        for (const auto& a : args) if (a == "--no-special") special = false;

        if (args[2] == "--batch" && args.size() > 3) return run_batch(tok, args[3], special);

        const std::string& text = args[2];
        std::printf("pre-tokenizer words:");
        for (std::string_view w : tok.pre_tokenize(text)) std::printf(" [%s]", visible(w).c_str());
        std::vector<int32_t> ids = tok.encode(text, special);
        std::printf("\n\n%zu tokens:\n", ids.size());
        for (int32_t id : ids)
            std::printf("  %6d  %-14s  \"%s\"\n", id, std::string(tok.token_text(id)).c_str(),
                        visible(tok.token_bytes(id)).c_str());
        std::printf("\nround trip: %s\n", tok.decode(ids) == text ? "exact" : "MISMATCH");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
