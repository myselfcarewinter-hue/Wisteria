// Wisteria - which of the models on this computer should answer?
//
// "It loads" is not enough. A model must be of a kind we can run, fit into memory, and be
// large enough to write a useful answer. The rest get a reason that a person can read.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace wisteria {

struct ModelInfo {
    std::string name;            // "qwen2.5-coder:7b", or the file name
    std::string path;
    uint64_t weights = 0;
    uint64_t bytes = 0;          // the file
    uint64_t cache_bytes = 0;    // the KV cache for one full conversation
    std::string problem;         // why it cannot be used; empty if it can

    // The weights are read again for every token, so all of them must stay in memory,
    // next to the cache, Windows and a browser (2 GB for those).
    uint64_t memory_needed() const { return bytes + cache_bytes + (2ull << 30); }
};

// Open the file and see whether a chat with `ctx` tokens could run. Never throws.
ModelInfo inspect_model(const std::string& name, const std::string& path, size_t ctx);

// All models of Ollama, and all .gguf files in these folders.
std::vector<ModelInfo> find_models(const std::vector<std::string>& folders, size_t ctx);

// Sets `problem` if the model does not fit. Returns whether it can be used.
bool check_memory(ModelInfo& m, uint64_t memory);

// The best one to use, or -1. Those that cannot be used get their `problem` set.
int choose_model(std::vector<ModelInfo>& models, uint64_t memory, uint64_t min_weights);

}  // namespace wisteria
