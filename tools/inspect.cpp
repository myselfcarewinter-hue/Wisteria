// wisteria-inspect: print what is inside a GGUF file.
//
//   wisteria-inspect model.gguf          human-readable summary
//   wisteria-inspect model.gguf --dump   machine-readable (used by tests)
#include <chrono>
#include <cstdio>
#include <map>
#include <string>

#include "gguf.h"

using namespace wisteria;

// FNV-1a: a tiny, well-known hash. We hash the first and last 4 KiB of each
// tensor so the test can confirm our data POINTERS are right, without
// hashing 540 MB in Python.
static uint64_t fnv1a(const uint8_t* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 0x100000001b3ull; }
    return h;
}
static uint64_t tensor_checksum(const TensorInfo& t) {
    size_t n = (size_t)t.n_bytes, k = n < 4096 ? n : 4096;
    return fnv1a(t.data + n - k, k, fnv1a(t.data, k));
}

static std::string dims_str(const std::vector<uint64_t>& d) {
    std::string s = "[";
    for (size_t i = 0; i < d.size(); ++i) s += (i ? ", " : "") + std::to_string(d[i]);
    return s + "]";
}

static void dump(const GgufFile& f) {
    std::printf("version\t%u\nalignment\t%llu\ndata_offset\t%llu\n", f.version(),
                (unsigned long long)f.alignment(), (unsigned long long)f.data_offset());
    for (const auto& [key, v] : f.metadata()) {
        std::printf("kv\t%.*s\t%s\t", (int)key.size(), key.data(), gguf_type_name(v.type));
        if (v.type == GgufType::ARRAY)
            std::printf("%s\t%zu\n", gguf_type_name(v.arr_type), v.arr.size());
        else if (v.type == GgufType::STRING)
            std::printf("%zu\n", v.str.size());   // length avoids tab/newline issues
        else if (v.type == GgufType::FLOAT32 || v.type == GgufType::FLOAT64)
            std::printf("%.9g\n", v.f64);
        else
            std::printf("%s\n", v.to_string().c_str());
    }
    for (const TensorInfo& t : f.tensors()) {
        std::printf("tensor\t%.*s\t%s\t", (int)t.name.size(), t.name.data(), ggml_type_traits(t.type)->name);
        for (size_t i = 0; i < t.dims.size(); ++i) std::printf("%s%llu", i ? "," : "", (unsigned long long)t.dims[i]);
        std::printf("\t%llu\t%llu\t%016llx\n", (unsigned long long)t.offset, (unsigned long long)t.n_bytes,
                    (unsigned long long)tensor_checksum(t));
    }
}

static void summary(const GgufFile& f, double load_ms) {
    std::printf("GGUF v%u, %.1f MB, alignment %llu, data section at byte %llu\n", f.version(),
                f.file_size() / 1e6, (unsigned long long)f.alignment(), (unsigned long long)f.data_offset());
    std::printf("parsed in %.2f ms (header only - weights stay on disk until touched)\n\n", load_ms);

    std::printf("== metadata (%zu keys)\n", f.metadata().size());
    for (const auto& [key, v] : f.metadata())
        std::printf("  %-42.*s %s\n", (int)key.size(), key.data(), v.to_string().c_str());

    // Hyperparameters live under "<arch>.*" keys, e.g. "llama.block_count".
    if (const GgufValue* a = f.find("general.architecture")) {
        std::string arch(a->as_string());
        auto u = [&](const char* k) { return (unsigned long long)f.get_uint(arch + k, 0); };
        std::printf("\n== model (%s)\n", arch.c_str());
        std::printf("  layers %llu | dim %llu | ffn %llu | heads %llu q / %llu kv | ctx %llu\n",
                    u(".block_count"), u(".embedding_length"), u(".feed_forward_length"),
                    u(".attention.head_count"), u(".attention.head_count_kv"), u(".context_length"));
        std::printf("  rope theta %.0f | rms eps %g\n", f.get_float(arch + ".rope.freq_base", 10000.0),
                    f.get_float(arch + ".attention.layer_norm_rms_epsilon", 0.0));
    }

    std::printf("\n== tensors (%zu)\n", f.tensors().size());
    std::map<std::string, std::pair<uint64_t, uint64_t>> by_type;   // type -> (elements, bytes)
    uint64_t total_elems = 0, total_bytes = 0;
    size_t shown = 0;
    for (const TensorInfo& t : f.tensors()) {
        const char* tn = ggml_type_traits(t.type)->name;
        // Show global tensors and layer 0; the other layers repeat the pattern.
        std::string_view name = t.name;
        bool show = name.substr(0, 4) != "blk." || name.substr(0, 6) == "blk.0.";
        if (show) {
            std::printf("  %-28.*s %-5s %-16s %8.2f MB  @%llu\n", (int)name.size(), name.data(), tn,
                        dims_str(t.dims).c_str(), t.n_bytes / 1e6, (unsigned long long)t.offset);
            ++shown;
        }
        by_type[tn].first += t.n_elements;
        by_type[tn].second += t.n_bytes;
        total_elems += t.n_elements;
        total_bytes += t.n_bytes;
    }
    if (shown < f.tensors().size()) std::printf("  ... (%zu more tensors in blk.1 .. blk.N)\n", f.tensors().size() - shown);

    std::printf("\n== totals\n");
    for (const auto& [tn, eb] : by_type)
        std::printf("  %-5s %8.2fM params  %8.2f MB  (%.2f bits/weight)\n", tn.c_str(), eb.first / 1e6,
                    eb.second / 1e6, 8.0 * eb.second / eb.first);
    std::printf("  all   %8.2fM params  %8.2f MB\n", total_elems / 1e6, total_bytes / 1e6);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.gguf [--dump]\n", argv[0]);
        return 2;
    }
    try {
        auto t0 = std::chrono::steady_clock::now();
        GgufFile f(argv[1]);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (argc > 2 && std::string(argv[2]) == "--dump") dump(f);
        else summary(f, ms);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
