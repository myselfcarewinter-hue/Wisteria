#include "mmap_file.h"

#include <stdexcept>
#include <utility>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace wisteria {

#ifdef _WIN32

// Windows file APIs take UTF-16 paths. Converting from UTF-8 means paths with
// non-ASCII characters (common under OneDrive / user folders) still work.
static std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    if (n <= 0) throw std::runtime_error("invalid UTF-8 path: " + s);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}

static std::string last_error_message() {
    return "Windows error " + std::to_string(GetLastError());
}

MappedFile::MappedFile(const std::string& path) {
    // Step 1: open the file for reading.
    HANDLE f = CreateFileW(utf8_to_wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        throw std::runtime_error("cannot open " + path + " (" + last_error_message() + ")");
    file_ = f;

    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz)) { release(); throw std::runtime_error("cannot stat " + path); }
    if (sz.QuadPart == 0) { release(); throw std::runtime_error("file is empty: " + path); }
    size_ = (size_t)sz.QuadPart;

    // Step 2: create a mapping object (a kernel object describing the file
    // as a region of memory), then Step 3: map a view of it into our
    // address space. On Linux, mmap() does both steps in one call.
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { release(); throw std::runtime_error("CreateFileMapping failed (" + last_error_message() + ")"); }
    mapping_ = m;

    void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) { release(); throw std::runtime_error("MapViewOfFile failed (" + last_error_message() + ")"); }
    data_ = static_cast<const uint8_t*>(p);
}

void MappedFile::release() noexcept {
    if (data_) UnmapViewOfFile(data_);
    if (mapping_) CloseHandle(mapping_);
    if (file_) CloseHandle(file_);
    data_ = nullptr; mapping_ = nullptr; file_ = nullptr; size_ = 0;
}

MappedFile::MappedFile(MappedFile&& o) noexcept
    : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)),
      file_(std::exchange(o.file_, nullptr)), mapping_(std::exchange(o.mapping_, nullptr)) {}

MappedFile& MappedFile::operator=(MappedFile&& o) noexcept {
    if (this != &o) {
        release();
        data_ = std::exchange(o.data_, nullptr);
        size_ = std::exchange(o.size_, 0);
        file_ = std::exchange(o.file_, nullptr);
        mapping_ = std::exchange(o.mapping_, nullptr);
    }
    return *this;
}

#else  // POSIX

MappedFile::MappedFile(const std::string& path) {
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    if (fstat(fd_, &st) != 0) { release(); throw std::runtime_error("cannot stat " + path); }
    if (st.st_size == 0) { release(); throw std::runtime_error("file is empty: " + path); }
    size_ = (size_t)st.st_size;
    void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) { release(); throw std::runtime_error("mmap failed for " + path); }
    data_ = static_cast<const uint8_t*>(p);
}

void MappedFile::release() noexcept {
    if (data_) munmap(const_cast<uint8_t*>(data_), size_);
    if (fd_ >= 0) close(fd_);
    data_ = nullptr; fd_ = -1; size_ = 0;
}

MappedFile::MappedFile(MappedFile&& o) noexcept
    : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)),
      fd_(std::exchange(o.fd_, -1)) {}

MappedFile& MappedFile::operator=(MappedFile&& o) noexcept {
    if (this != &o) {
        release();
        data_ = std::exchange(o.data_, nullptr);
        size_ = std::exchange(o.size_, 0);
        fd_ = std::exchange(o.fd_, -1);
    }
    return *this;
}

#endif

MappedFile::~MappedFile() { release(); }

}  // namespace wisteria
