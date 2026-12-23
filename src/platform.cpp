// SetProcessInformation needs the Windows 10 API.
#if defined(_WIN32) && !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0A00
#endif
#include "platform.h"

#include <iostream>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#else
#include <unistd.h>
#endif

namespace wisteria::platform {

#ifdef _WIN32

static std::string wide_to_utf8(const wchar_t* w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s((size_t)n - 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}

std::vector<std::string> utf8_args(int argc, char** argv) {
    int n = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &n);
    if (!wargv) return std::vector<std::string>(argv, argv + argc);
    std::vector<std::string> args;
    for (int i = 0; i < n; ++i) args.push_back(wide_to_utf8(wargv[i]));
    LocalFree(wargv);
    return args;
}

void enable_utf8_console() { SetConsoleOutputCP(CP_UTF8); }

#else

std::vector<std::string> utf8_args(int argc, char** argv) { return std::vector<std::string>(argv, argv + argc); }
void enable_utf8_console() {}

#endif

void disable_power_throttling() {
#ifdef _WIN32
    PROCESS_POWER_THROTTLING_STATE s{};
    s.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    s.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;   // we decide this setting...
    s.StateMask = 0;                                            // ...and turn it off
    // Only a speed hint, and older Windows versions lack it: ignore failure.
    (void)SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &s, sizeof(s));
#endif
}

Memory memory() {
#ifdef _WIN32
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    if (GlobalMemoryStatusEx(&m)) return {m.ullTotalPhys, m.ullAvailPhys};
#elif defined(_SC_PHYS_PAGES) && defined(_SC_AVPHYS_PAGES)
    const long page = sysconf(_SC_PAGESIZE), total = sysconf(_SC_PHYS_PAGES), free = sysconf(_SC_AVPHYS_PAGES);
    if (page > 0 && total > 0 && free > 0) return {(uint64_t)page * total, (uint64_t)page * free};
#endif
    return {};
}

bool read_line(std::string& line) {
#ifdef _WIN32
    const HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode;
    if (GetConsoleMode(in, &mode)) {   // a real console, not a pipe or file
        std::wstring w;
        wchar_t buf[512];
        DWORD n = 0;
        while (w.empty() || w.back() != L'\n') {
            if (!ReadConsoleW(in, buf, 512, &n, nullptr) || n == 0) return false;
            w.append(buf, n);
        }
        if (w[0] == 0x1A) return false;   // Ctrl+Z
        while (!w.empty() && (w.back() == L'\n' || w.back() == L'\r')) w.pop_back();
        line = wide_to_utf8(w.c_str());
        return true;
    }
#endif
    if (!std::getline(std::cin, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return true;
}

}  // namespace wisteria::platform
