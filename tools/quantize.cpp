// wisteria-quantize: convert an F32 GGUF model to Q8_0 or Q4_0.
//
//   wisteria-quantize in-f32.gguf out.gguf (q8_0 | q4_0) [--embd q8_0|q4_0]
//
// Matrices are quantized; the tiny 1-D norm weights stay F32. With q4_0 the
// token embedding defaults to q8_0, as llama-quantize does for tied models:
// it doubles as the output head, where errors go straight into the logits.
#include <chrono>
#include <cstdio>
#include <stdexcept>

#include "gguf_writer.h"
#include "platform.h"
#include "quant.h"

using namespace wisteria;

static GgmlType parse_type(const std::string& s) {
    if (s == "q8_0") return GgmlType::Q8_0;
    if (s == "q4_0") return GgmlType::Q4_0;
    throw std::runtime_error("unknown type '" + s + "' (use q8_0 or q4_0)");
}

static std::vector<uint8_t> convert(const TensorInfo& t, GgmlType type) {
    if (type == GgmlType::F32) return {t.data, t.data + t.n_bytes};
    const float* x = reinterpret_cast<const float*>(t.data);
    const GgmlTypeTraits* tr = ggml_type_traits(type);
    std::vector<uint8_t> out(t.n_elements / tr->block_size * tr->type_size);
    if (type == GgmlType::Q8_0) quantize_q8_0(x, reinterpret_cast<BlockQ8_0*>(out.data()), t.n_elements);
    else quantize_q4_0(x, reinterpret_cast<BlockQ4_0*>(out.data()), t.n_elements);
    return out;
}

int main(int argc, char** argv) {
    platform::enable_utf8_console();
    const std::vector<std::string> args = platform::utf8_args(argc, argv);
    if (args.size() != 4 && !(args.size() == 6 && args[4] == "--embd")) {
        std::fprintf(stderr, "usage: %s in-f32.gguf out.gguf (q8_0|q4_0) [--embd q8_0|q4_0]\n", args[0].c_str());
        return 2;
    }
    try {
        const auto t0 = std::chrono::steady_clock::now();
        const GgmlType type = parse_type(args[3]);
        const GgmlType embd = args.size() == 6 ? parse_type(args[5]) : GgmlType::Q8_0;
        const GgufFile in(args[1]);

        auto metadata = in.metadata();
        for (auto& [key, value] : metadata)
            if (key == "general.file_type") value.u64 = type == GgmlType::Q8_0 ? 7 : 2;   // LLAMA_FTYPE_MOSTLY_*

        std::vector<TensorOut> tensors;
        for (const TensorInfo& t : in.tensors()) {
            if (t.type != GgmlType::F32)
                throw std::runtime_error("input must be F32, but " + std::string(t.name) + " is " +
                                         ggml_type_traits(t.type)->name + " (quantizing twice adds error)");
            GgmlType out = GgmlType::F32;
            if (t.dims.size() == 2 && t.dims[0] % QK == 0) out = t.name == "token_embd.weight" ? embd : type;
            tensors.push_back({t.name, t.dims, out, [&t, out] { return convert(t, out); }});
        }
        write_gguf(args[2], metadata, tensors, in.alignment());

        const GgufFile check(args[2]);   // re-parse what we wrote
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "%s: %.1f MB -> %.1f MB (%.2fx smaller) in %.1f s\n", args[3].c_str(),
                     (double)in.file_size() / 1e6, (double)check.file_size() / 1e6,
                     (double)in.file_size() / (double)check.file_size(), s);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
