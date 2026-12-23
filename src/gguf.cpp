#include "gguf.h"

#include <bit>
#include <cstring>
#include <stdexcept>

namespace wisteria {

static_assert(std::endian::native == std::endian::little,
              "GGUF is little-endian; this parser assumes a little-endian host");

// ----------------------------------------------------------------------------
// Type tables
// ----------------------------------------------------------------------------

const char* gguf_type_name(GgufType t) {
    switch (t) {
        case GgufType::UINT8: return "u8";     case GgufType::INT8: return "i8";
        case GgufType::UINT16: return "u16";   case GgufType::INT16: return "i16";
        case GgufType::UINT32: return "u32";   case GgufType::INT32: return "i32";
        case GgufType::FLOAT32: return "f32";  case GgufType::BOOL: return "bool";
        case GgufType::STRING: return "str";   case GgufType::ARRAY: return "arr";
        case GgufType::UINT64: return "u64";   case GgufType::INT64: return "i64";
        case GgufType::FLOAT64: return "f64";
    }
    return "?";
}

const GgmlTypeTraits* ggml_type_traits(GgmlType t) {
    // Block layouts from ggml-common.h. For example:
    //   Q8_0: { fp16 d; int8 qs[32]; }               -> 32 elems, 34 bytes
    //   Q4_0: { fp16 d; uint8 qs[16]; } (2 per byte) -> 32 elems, 18 bytes
    //   K-quants use 256-element "super-blocks".
    static const GgmlTypeTraits F32{"F32", 1, 4},     F16{"F16", 1, 2},
        BF16{"BF16", 1, 2},   Q4_0{"Q4_0", 32, 18}, Q4_1{"Q4_1", 32, 20},
        Q5_0{"Q5_0", 32, 22}, Q5_1{"Q5_1", 32, 24}, Q8_0{"Q8_0", 32, 34},
        Q8_1{"Q8_1", 32, 36}, Q2_K{"Q2_K", 256, 84}, Q3_K{"Q3_K", 256, 110},
        Q4_K{"Q4_K", 256, 144}, Q5_K{"Q5_K", 256, 176}, Q6_K{"Q6_K", 256, 210},
        Q8_K{"Q8_K", 256, 292};
    switch (t) {
        case GgmlType::F32: return &F32;   case GgmlType::F16: return &F16;
        case GgmlType::BF16: return &BF16; case GgmlType::Q4_0: return &Q4_0;
        case GgmlType::Q4_1: return &Q4_1; case GgmlType::Q5_0: return &Q5_0;
        case GgmlType::Q5_1: return &Q5_1; case GgmlType::Q8_0: return &Q8_0;
        case GgmlType::Q8_1: return &Q8_1; case GgmlType::Q2_K: return &Q2_K;
        case GgmlType::Q3_K: return &Q3_K; case GgmlType::Q4_K: return &Q4_K;
        case GgmlType::Q5_K: return &Q5_K; case GgmlType::Q6_K: return &Q6_K;
        case GgmlType::Q8_K: return &Q8_K;
    }
    return nullptr;
}

// ----------------------------------------------------------------------------
// GgufValue accessors
// ----------------------------------------------------------------------------

static bool is_signed_int(GgufType t) {
    return t == GgufType::INT8 || t == GgufType::INT16 || t == GgufType::INT32 || t == GgufType::INT64;
}
static bool is_unsigned_int(GgufType t) {
    return t == GgufType::UINT8 || t == GgufType::UINT16 || t == GgufType::UINT32 ||
           t == GgufType::UINT64 || t == GgufType::BOOL;
}

bool GgufValue::is_integer() const { return is_signed_int(type) || is_unsigned_int(type); }

uint64_t GgufValue::as_uint() const {
    if (is_unsigned_int(type)) return u64;
    if (is_signed_int(type) && i64 >= 0) return (uint64_t)i64;
    throw std::runtime_error(std::string("expected non-negative integer, got ") + gguf_type_name(type));
}

int64_t GgufValue::as_int() const {
    if (is_signed_int(type)) return i64;
    if (is_unsigned_int(type) && u64 <= (uint64_t)INT64_MAX) return (int64_t)u64;
    throw std::runtime_error(std::string("expected integer, got ") + gguf_type_name(type));
}

double GgufValue::as_float() const {
    if (type == GgufType::FLOAT32 || type == GgufType::FLOAT64) return f64;
    if (is_signed_int(type)) return (double)i64;
    if (is_unsigned_int(type)) return (double)u64;
    throw std::runtime_error(std::string("expected number, got ") + gguf_type_name(type));
}

std::string_view GgufValue::as_string() const {
    if (type != GgufType::STRING)
        throw std::runtime_error(std::string("expected string, got ") + gguf_type_name(type));
    return str;
}

std::string GgufValue::to_string(size_t max_items) const {
    switch (type) {
        case GgufType::STRING: {
            std::string s(str.substr(0, 60));
            for (char& c : s) if (c == '\n') c = ' ';
            return "\"" + s + (str.size() > 60 ? "...\"" : "\"");
        }
        case GgufType::BOOL: return u64 ? "true" : "false";
        case GgufType::FLOAT32: case GgufType::FLOAT64: return std::to_string(f64);
        case GgufType::ARRAY: {
            std::string s = std::string(gguf_type_name(arr_type)) + "[" + std::to_string(arr.size()) + "] {";
            for (size_t i = 0; i < arr.size() && i < max_items; ++i)
                s += (i ? ", " : "") + arr[i].to_string(0);
            return s + (arr.size() > max_items ? ", ...}" : "}");
        }
        default: return is_signed_int(type) ? std::to_string(i64) : std::to_string(u64);
    }
}

// ----------------------------------------------------------------------------
// Bounds-checked byte reader
// ----------------------------------------------------------------------------
// A model file is UNTRUSTED input. Every length and count read from it must
// be checked before we use it, or a corrupted (or malicious) file could make
// us read past the end of the mapping or allocate terabytes.

namespace {

class Reader {
public:
    Reader(const uint8_t* begin, size_t size) : begin_(begin), p_(begin), end_(begin + size) {}

    size_t pos() const { return (size_t)(p_ - begin_); }
    size_t remaining() const { return (size_t)(end_ - p_); }

    void need(uint64_t n) const {
        if (n > remaining())
            throw std::runtime_error("GGUF truncated: need " + std::to_string(n) + " bytes at offset " +
                                     std::to_string(pos()) + ", only " + std::to_string(remaining()) + " left");
    }

    // memcpy instead of *(T*)p_: the file gives no alignment guarantee for
    // header fields, and an unaligned dereference is undefined behaviour in
    // C++. The compiler turns this memcpy into a single load anyway.
    template <typename T>
    T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p_, sizeof(T));
        p_ += sizeof(T);
        return v;
    }

    std::string_view read_string() {
        uint64_t n = read<uint64_t>();
        need(n);
        std::string_view s(reinterpret_cast<const char*>(p_), (size_t)n);
        p_ += n;
        return s;
    }

private:
    const uint8_t* begin_;
    const uint8_t* p_;
    const uint8_t* end_;
};

// Smallest possible encoded size of one value of type t (used to reject
// absurd array counts before allocating).
uint64_t min_encoded_size(GgufType t) {
    switch (t) {
        case GgufType::UINT8: case GgufType::INT8: case GgufType::BOOL: return 1;
        case GgufType::UINT16: case GgufType::INT16: return 2;
        case GgufType::UINT32: case GgufType::INT32: case GgufType::FLOAT32: return 4;
        case GgufType::UINT64: case GgufType::INT64: case GgufType::FLOAT64: return 8;
        case GgufType::STRING: return 8;    // the length prefix
        case GgufType::ARRAY: return 12;    // elem type + count
    }
    return 1;
}

GgufValue read_value(Reader& r, GgufType type, int depth) {
    GgufValue v;
    v.type = type;
    switch (type) {
        case GgufType::UINT8:   v.u64 = r.read<uint8_t>(); break;
        case GgufType::UINT16:  v.u64 = r.read<uint16_t>(); break;
        case GgufType::UINT32:  v.u64 = r.read<uint32_t>(); break;
        case GgufType::UINT64:  v.u64 = r.read<uint64_t>(); break;
        case GgufType::INT8:    v.i64 = r.read<int8_t>(); break;
        case GgufType::INT16:   v.i64 = r.read<int16_t>(); break;
        case GgufType::INT32:   v.i64 = r.read<int32_t>(); break;
        case GgufType::INT64:   v.i64 = r.read<int64_t>(); break;
        case GgufType::FLOAT32: v.f64 = r.read<float>(); break;
        case GgufType::FLOAT64: v.f64 = r.read<double>(); break;
        case GgufType::BOOL: {
            uint8_t b = r.read<uint8_t>();
            if (b > 1) throw std::runtime_error("invalid bool value " + std::to_string(b));
            v.u64 = b;
            break;
        }
        case GgufType::STRING: v.str = r.read_string(); break;
        case GgufType::ARRAY: {
            if (depth > 2) throw std::runtime_error("GGUF arrays nested too deeply");
            uint32_t et = r.read<uint32_t>();
            if (et > (uint32_t)GgufType::FLOAT64)
                throw std::runtime_error("invalid array element type " + std::to_string(et));
            v.arr_type = (GgufType)et;
            uint64_t n = r.read<uint64_t>();
            if (n > r.remaining() / min_encoded_size(v.arr_type))
                throw std::runtime_error("GGUF array count " + std::to_string(n) + " exceeds file size");
            v.arr.reserve((size_t)n);
            for (uint64_t i = 0; i < n; ++i) v.arr.push_back(read_value(r, v.arr_type, depth + 1));
            break;
        }
        default:
            throw std::runtime_error("invalid metadata value type " + std::to_string((uint32_t)type));
    }
    return v;
}

constexpr uint32_t GGUF_MAGIC = 0x46554747;   // "GGUF" read as a little-endian u32
constexpr uint32_t GGML_MAX_DIMS = 4;

}  // namespace

// ----------------------------------------------------------------------------
// GgufFile
// ----------------------------------------------------------------------------

GgufFile::GgufFile(const std::string& path) : file_(path) {
    Reader r(file_.data(), file_.size());

    // --- Header ------------------------------------------------------------
    if (r.read<uint32_t>() != GGUF_MAGIC) throw std::runtime_error(path + " is not a GGUF file (bad magic)");
    version_ = r.read<uint32_t>();
    if (version_ < 2 || version_ > 3)
        throw std::runtime_error("unsupported GGUF version " + std::to_string(version_));
    uint64_t n_tensors = r.read<uint64_t>();
    uint64_t n_kv = r.read<uint64_t>();

    // --- Metadata ----------------------------------------------------------
    if (n_kv > r.remaining() / 12) throw std::runtime_error("metadata count exceeds file size");
    kv_.reserve((size_t)n_kv);
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string_view key = r.read_string();
        uint32_t type = r.read<uint32_t>();
        if (type > (uint32_t)GgufType::FLOAT64)
            throw std::runtime_error("invalid type " + std::to_string(type) + " for key " + std::string(key));
        kv_.emplace_back(key, read_value(r, (GgufType)type, 0));
        if (!kv_index_.emplace(key, kv_.size() - 1).second)
            throw std::runtime_error("duplicate metadata key " + std::string(key));
    }

    if (const GgufValue* a = find("general.alignment")) {
        alignment_ = a->as_uint();
        // Power-of-two test: a power of two has exactly one bit set, so
        // x & (x - 1) clears it and gives 0.
        if (alignment_ == 0 || (alignment_ & (alignment_ - 1)) != 0)
            throw std::runtime_error("general.alignment must be a power of two");
    }

    // --- Tensor infos ------------------------------------------------------
    if (n_tensors > r.remaining() / 24) throw std::runtime_error("tensor count exceeds file size");
    tensors_.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo t;
        t.name = r.read_string();
        uint32_t n_dims = r.read<uint32_t>();
        if (n_dims == 0 || n_dims > GGML_MAX_DIMS)
            throw std::runtime_error("tensor " + std::string(t.name) + " has invalid n_dims " + std::to_string(n_dims));
        t.n_elements = 1;
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = r.read<uint64_t>();
            // Guard the running product against 64-bit overflow.
            if (dim == 0 || t.n_elements > UINT64_MAX / dim)
                throw std::runtime_error("tensor " + std::string(t.name) + " has invalid shape");
            t.n_elements *= dim;
            t.dims.push_back(dim);
        }
        t.type = (GgmlType)r.read<uint32_t>();
        t.offset = r.read<uint64_t>();

        const GgmlTypeTraits* tr = ggml_type_traits(t.type);
        if (!tr)
            throw std::runtime_error("tensor " + std::string(t.name) + " has unsupported type " +
                                     std::to_string((uint32_t)t.type));
        // Blocks run along the fastest axis, so each row must hold whole blocks.
        if (t.dims[0] % tr->block_size != 0)
            throw std::runtime_error("tensor " + std::string(t.name) + ": row length not a multiple of block size");
        t.n_bytes = t.n_elements / tr->block_size * tr->type_size;

        tensors_.push_back(t);
        if (!tensor_index_.emplace(t.name, tensors_.size() - 1).second)
            throw std::runtime_error("duplicate tensor name " + std::string(t.name));
    }

    // --- Data section: starts at the next multiple of `alignment` -----------
    // Rounding up to a multiple of a power of two: (x + a - 1) & ~(a - 1)
    data_offset_ = (r.pos() + alignment_ - 1) & ~(alignment_ - 1);
    if (tensors_.empty()) return;   // vocabulary-only files have no data section
    if (data_offset_ > file_.size()) throw std::runtime_error("GGUF data section starts past end of file");
    const uint64_t data_size = file_.size() - data_offset_;

    for (TensorInfo& t : tensors_) {
        if (t.offset % alignment_ != 0)
            throw std::runtime_error("tensor " + std::string(t.name) + " is not aligned");
        // Written as a subtraction so it can't overflow.
        if (t.offset > data_size || t.n_bytes > data_size - t.offset)
            throw std::runtime_error("tensor " + std::string(t.name) + " extends past end of file");
        t.data = file_.data() + data_offset_ + t.offset;
    }
}

const GgufValue* GgufFile::find(std::string_view key) const {
    auto it = kv_index_.find(key);
    return it == kv_index_.end() ? nullptr : &kv_[it->second].second;
}

const GgufValue& GgufFile::get(std::string_view key) const {
    if (const GgufValue* v = find(key)) return *v;
    throw std::runtime_error("missing metadata key " + std::string(key));
}

uint64_t GgufFile::get_uint(std::string_view key, uint64_t fallback) const {
    const GgufValue* v = find(key);
    return v ? v->as_uint() : fallback;
}

double GgufFile::get_float(std::string_view key, double fallback) const {
    const GgufValue* v = find(key);
    return v ? v->as_float() : fallback;
}

std::string_view GgufFile::get_string(std::string_view key) const { return get(key).as_string(); }

const TensorInfo* GgufFile::find_tensor(std::string_view name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const TensorInfo& GgufFile::tensor(std::string_view name) const {
    if (const TensorInfo* t = find_tensor(name)) return *t;
    throw std::runtime_error("missing tensor " + std::string(name));
}

}  // namespace wisteria
