// A 40-line test harness: enough for us, and no dependency to download.
#pragma once
#include <cstdio>
#include <exception>
#include <functional>

inline int g_failures = 0;
inline bool g_case_ok = true;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::printf("    %s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            g_case_ok = false;                                                 \
        }                                                                      \
    } while (0)

#define CHECK_THROWS(expr)                                                     \
    do {                                                                       \
        bool threw = false;                                                    \
        try { (void)(expr); } catch (const std::exception&) { threw = true; }  \
        if (!threw) {                                                          \
            std::printf("    %s:%d: expected an exception: %s\n", __FILE__, __LINE__, #expr); \
            g_case_ok = false;                                                 \
        }                                                                      \
    } while (0)

inline void test_case(const char* name, const std::function<void()>& body) {
    g_case_ok = true;
    try { body(); } catch (const std::exception& e) {
        std::printf("    unexpected exception: %s\n", e.what());
        g_case_ok = false;
    }
    std::printf("[%s] %s\n", g_case_ok ? "PASS" : "FAIL", name);
    std::fflush(stdout);
    if (!g_case_ok) ++g_failures;
}

inline int test_summary() {
    std::printf(g_failures ? "\n%d CASE(S) FAILED\n" : "\nALL PASSED\n", g_failures);
    return g_failures ? 1 : 0;
}
