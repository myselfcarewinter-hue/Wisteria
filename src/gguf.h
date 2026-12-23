// Wisteria - GGUF file parser.
//
// GGUF layout (all integers little-endian):
//
//   +-------------------------------------------------------------+
//   | magic "GGUF" (4 bytes) | version u32 | n_tensors u64 | n_kv u64
//   +-------------------------------------------------------------+
//   | n_kv  x  metadata entry:                                     |
//   |     key: string     (u64 length + bytes, NOT null-terminated)|
//   |     type: u32       (GgufType)                               |
//   |     value           (layout depends on type; arrays nest)    |
//   +-------------------------------------------------------------+
//   | n_tensors x tensor info:                                     |
//   |     name: string | n_dims u32 | dims u64[n_dims]             |
//   |     type u32 (GgmlType) | offset u64 (relative to data start)|
//   +-------------------------------------------------------------+
//   | padding up to a multiple of `general.alignment` (default 32) |
//   +-------------------------------------------------------------+
//   | tensor data ...                                              |
//   +-------------------------------------------------------------+
//
// Zero-copy design: strings are std::string_view and tensor data is a raw
// pointer, all pointing INTO the memory-mapped file. Nothing is copied, so
// a GgufFile must outlive every view it hands out.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "mmap_file.h"

namespace wisteria {

// Metadata value types.
enum class GgufType : uint32_t {
    UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3, UINT32 = 4, INT32 = 5,
    FLOAT32 = 6, BOOL = 7, STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11,
    FLOAT64 = 12,
};
const char* gguf_type_name(GgufType t);

// Tensor element types (the subset of ggml types we can size).
enum class GgmlType : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15, BF16 = 30,
};

// Quantized types store elements in fixed-size BLOCKS. E.g. Q8_0 packs 32
// weights as one fp16 scale + 32 int8 values = 34 bytes. To size a tensor we
// only need (elements per block, bytes per block).
struct GgmlTypeTraits {
    const char* name;
    uint32_t block_size;   // elements per block (1 for plain float types)
    uint32_t type_size;    // bytes per block
};
const GgmlTypeTraits* ggml_type_traits(GgmlType t);   // nullptr if unknown

struct GgufValue {
    GgufType type = GgufType::UINT8;
    union {
        uint64_t u64 = 0;    // UINT8..UINT64, BOOL
        int64_t i64;         // INT8..INT64
        double f64;          // FLOAT32, FLOAT64
    };
    std::string_view str;            // STRING
    GgufType arr_type = GgufType::UINT8;
    std::vector<GgufValue> arr;      // ARRAY

    bool is_integer() const;
    uint64_t as_uint() const;        // throws if not a non-negative integer
    int64_t as_int() const;
    double as_float() const;         // accepts integers too
    std::string_view as_string() const;
    std::string to_string(size_t max_array_items = 4) const;   // for printing
};

struct TensorInfo {
    std::string_view name;
    std::vector<uint64_t> dims;   // ggml order: dims[0] is the FASTEST-varying axis.
                                  // A PyTorch weight of shape (out, in) appears
                                  // here as [in, out].
    GgmlType type;
    uint64_t offset;              // from start of the data section
    uint64_t n_elements;
    uint64_t n_bytes;
    const uint8_t* data;          // points into the mapped file
};

class GgufFile {
public:
    explicit GgufFile(const std::string& path);   // throws std::runtime_error

    uint32_t version() const { return version_; }
    uint64_t alignment() const { return alignment_; }
    uint64_t data_offset() const { return data_offset_; }
    size_t file_size() const { return file_.size(); }

    // Metadata, in file order.
    const std::vector<std::pair<std::string_view, GgufValue>>& metadata() const { return kv_; }
    const GgufValue* find(std::string_view key) const;   // nullptr if absent
    const GgufValue& get(std::string_view key) const;    // throws if absent
    uint64_t get_uint(std::string_view key, uint64_t fallback) const;
    double get_float(std::string_view key, double fallback) const;
    std::string_view get_string(std::string_view key) const;

    // Tensors, in file order.
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const TensorInfo* find_tensor(std::string_view name) const;
    const TensorInfo& tensor(std::string_view name) const;   // throws if absent

private:
    MappedFile file_;
    uint32_t version_ = 0;
    uint64_t alignment_ = 32;
    uint64_t data_offset_ = 0;
    std::vector<std::pair<std::string_view, GgufValue>> kv_;
    std::unordered_map<std::string_view, size_t> kv_index_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string_view, size_t> tensor_index_;
};

}  // namespace wisteria
