// Wisteria - GGUF v3 writer.
#pragma once

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "gguf.h"

namespace wisteria {

struct TensorOut {
    std::string_view name;
    std::vector<uint64_t> dims;   // ggml order, like TensorInfo
    GgmlType type;
    // Produces the tensor's bytes. Called once, in order, while writing, so
    // only one converted tensor is in memory at a time.
    std::function<std::vector<uint8_t>()> make_data;
};

// Writes to "<path>.tmp" and renames at the end: a failed run never leaves a
// half-written model behind, and never damages an existing file.
void write_gguf(const std::string& path, const std::vector<std::pair<std::string_view, GgufValue>>& metadata,
                const std::vector<TensorOut>& tensors, uint64_t alignment);

}  // namespace wisteria
