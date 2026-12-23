#include "gguf_writer.h"

#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace wisteria {

namespace {

template <typename T>
void put(std::string& out, T v) {   // host is little-endian (asserted in gguf.cpp)
    out.append(reinterpret_cast<const char*>(&v), sizeof(T));
}

void put_string(std::string& out, std::string_view s) {
    put<uint64_t>(out, s.size());
    out.append(s);
}

void put_value(std::string& out, const GgufValue& v) {
    switch (v.type) {
        case GgufType::UINT8: case GgufType::BOOL: put(out, (uint8_t)v.u64); break;
        case GgufType::UINT16:  put(out, (uint16_t)v.u64); break;
        case GgufType::UINT32:  put(out, (uint32_t)v.u64); break;
        case GgufType::UINT64:  put(out, v.u64); break;
        case GgufType::INT8:    put(out, (int8_t)v.i64); break;
        case GgufType::INT16:   put(out, (int16_t)v.i64); break;
        case GgufType::INT32:   put(out, (int32_t)v.i64); break;
        case GgufType::INT64:   put(out, v.i64); break;
        case GgufType::FLOAT32: put(out, (float)v.f64); break;   // float -> double -> float is exact
        case GgufType::FLOAT64: put(out, v.f64); break;
        case GgufType::STRING:  put_string(out, v.str); break;
        case GgufType::ARRAY:
            put(out, (uint32_t)v.arr_type);
            put<uint64_t>(out, v.arr.size());
            for (const GgufValue& e : v.arr) put_value(out, e);
            break;
    }
}

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) & ~(a - 1); }

}  // namespace

void write_gguf(const std::string& path, const std::vector<std::pair<std::string_view, GgufValue>>& metadata,
                const std::vector<TensorOut>& tensors, uint64_t alignment) {
    std::string head = "GGUF";
    put<uint32_t>(head, 3);
    put<uint64_t>(head, tensors.size());
    put<uint64_t>(head, metadata.size());
    for (const auto& [key, value] : metadata) {
        put_string(head, key);
        put(head, (uint32_t)value.type);
        put_value(head, value);
    }
    std::vector<uint64_t> sizes;
    uint64_t offset = 0;
    for (const TensorOut& t : tensors) {
        put_string(head, t.name);
        put(head, (uint32_t)t.dims.size());
        uint64_t n = 1;
        for (uint64_t d : t.dims) { put(head, d); n *= d; }
        put(head, (uint32_t)t.type);
        put(head, offset);
        const GgmlTypeTraits* tr = ggml_type_traits(t.type);
        sizes.push_back(n / tr->block_size * tr->type_size);
        offset = align_up(offset + sizes.back(), alignment);
    }
    head.resize(align_up(head.size(), alignment), '\0');

    namespace fs = std::filesystem;
    // Our strings are UTF-8 on every platform; tell the filesystem so.
    const fs::path final_path(std::u8string(path.begin(), path.end()));
    fs::path tmp = final_path;
    tmp += ".tmp";
    try {
        std::ofstream f(tmp, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write " + path);
        f.write(head.data(), (std::streamsize)head.size());
        for (size_t i = 0; i < tensors.size(); ++i) {
            std::vector<uint8_t> data = tensors[i].make_data();
            if (data.size() != sizes[i]) throw std::runtime_error("wrong data size for " + std::string(tensors[i].name));
            data.resize(align_up(data.size(), alignment), 0);
            f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)data.size());
        }
        f.close();
        if (!f) throw std::runtime_error("write failed (disk full?): " + path);
        fs::rename(tmp, final_path);
    } catch (...) {
        std::error_code ignored;
        fs::remove(tmp, ignored);
        throw;
    }
}

}  // namespace wisteria
