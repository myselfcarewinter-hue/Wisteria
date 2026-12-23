#include "model_choice.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>

#include "model.h"
#include "ollama.h"
#include "tokenizer.h"

namespace wisteria {

static constexpr uint64_t SLOW = 8ull << 30;   // above this, a laptop needs seconds per word

static std::string gigabytes(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f GB", (double)bytes / (1 << 30));
    return buf;
}

ModelInfo inspect_model(const std::string& name, const std::string& path, size_t ctx) {
    ModelInfo m;
    m.name = name;
    m.path = path;
    try {
        const LlamaModel model(path);   // cheap: the weights are mapped, not read
        const LlamaConfig& c = model.config();
        for (const TensorInfo& t : model.gguf().tensors()) m.weights += t.n_elements;
        m.bytes = model.gguf().file_size();
        m.cache_bytes = 2ull * c.n_layers * c.n_kv_heads * c.head_dim * sizeof(float) * std::min<uint64_t>(ctx, c.context_len);
        if (Tokenizer(model.gguf()).im_end_id() < 0) m.problem = "Wisteria does not know its chat format (it needs ChatML)";
    } catch (const std::exception& e) {
        m.problem = std::string("Wisteria cannot run this kind of model: ") + e.what();
    }
    return m;
}

std::vector<ModelInfo> find_models(const std::vector<std::string>& folders, size_t ctx) {
    std::vector<ModelInfo> all;
    for (const std::string& name : ollama_models()) {
        try {
            all.push_back(inspect_model(name, resolve_model("ollama:" + name), ctx));
        } catch (const std::exception& e) {
            all.push_back({name, "", 0, 0, 0, e.what()});
        }
    }
    namespace fs = std::filesystem;
    std::vector<fs::path> files;
    for (const std::string& folder : folders) {
        std::error_code ec;   // a folder that is not there is not an error
        for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->path().extension() != ".gguf") continue;
            const fs::path file = fs::weakly_canonical(it->path(), ec);
            if (std::find(files.begin(), files.end(), file) == files.end()) files.push_back(file);
        }
    }
    std::sort(files.begin(), files.end());
    for (const fs::path& f : files) {
        try {
            all.push_back(inspect_model(f.stem().string(), f.string(), ctx));
        } catch (const std::exception&) { /* a name that this Windows code page cannot write */ }
    }
    return all;
}

bool check_memory(ModelInfo& m, uint64_t memory) {
    if (m.problem.empty() && m.memory_needed() > memory)
        m.problem = "needs about " + gigabytes(m.memory_needed()) + " of memory; this computer has " + gigabytes(memory);
    return m.problem.empty();
}

int choose_model(std::vector<ModelInfo>& models, uint64_t memory, uint64_t min_weights) {
    // The largest that is not slow. If all are slow, the smallest of them.
    const auto better = [](const ModelInfo& a, const ModelInfo& b) {
        const bool slow_a = a.bytes > SLOW, slow_b = b.bytes > SLOW;
        if (slow_a != slow_b) return slow_b;
        return slow_a ? a.bytes < b.bytes : a.weights > b.weights;
    };
    int best = -1;
    for (size_t i = 0; i < models.size(); ++i) {
        ModelInfo& m = models[i];
        if (m.problem.empty() && m.weights < min_weights) m.problem = "too small to write useful answers";
        if (check_memory(m, memory) && (best < 0 || better(m, models[(size_t)best]))) best = (int)i;
    }
    return best;
}

}  // namespace wisteria
