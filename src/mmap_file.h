// Wisteria - read-only memory-mapped file.
//
// Why mmap instead of fread()?
//   * fread copies the whole 540 MB file into a buffer we allocate: slow
//     startup and double memory use (OS page cache + our copy).
//   * mmap asks the OS to make the file *appear* in our address space.
//     Pages are loaded lazily, on first touch, straight from the page cache.
//     Startup is instant, and if two processes map the same model they share
//     the same physical RAM.
//
// The cost: data() points at file bytes with no particular alignment
// guarantees beyond what the file format promises, and the mapping must
// outlive every pointer into it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace wisteria {

class MappedFile {
public:
    explicit MappedFile(const std::string& path);   // throws std::runtime_error
    ~MappedFile();

    // Owning a mapping is like owning a unique_ptr: movable, not copyable.
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }

private:
    void release() noexcept;

    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
#ifdef _WIN32
    void* file_ = nullptr;      // HANDLE from CreateFileW
    void* mapping_ = nullptr;   // HANDLE from CreateFileMappingW
#else
    int fd_ = -1;
#endif
};

}  // namespace wisteria
