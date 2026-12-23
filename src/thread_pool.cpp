#include "thread_pool.h"

#include <algorithm>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void cpu_relax() { _mm_pause(); }   // tells the CPU we are only waiting
#else
static inline void cpu_relax() { std::this_thread::yield(); }
#endif

namespace wisteria {

// About half a millisecond of spinning before a worker goes to sleep: longer
// than any gap inside a forward pass, short enough not to waste the battery.
constexpr int SPINS = 10000;

ThreadPool::ThreadPool(size_t n_threads) {
    for (size_t i = 1; i < n_threads; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
    stop_ = true;
    { const std::lock_guard<std::mutex> lock(mutex_); }   // nobody is between "check" and "sleep" now
    wake_.notify_all();
    for (std::thread& t : workers_) t.join();
}

void ThreadPool::work() {
    for (;;) {
        const size_t b = next_.fetch_add(chunk_, std::memory_order_relaxed);
        if (b >= n_) return;
        fn_(ctx_, b, std::min(b + chunk_, n_));
    }
}

void ThreadPool::run(size_t n, size_t chunk, Fn fn, const void* ctx) {
    if (n == 0) return;
    if (workers_.empty() || n <= chunk) { fn(ctx, 0, n); return; }
    fn_ = fn; ctx_ = ctx; n_ = n; chunk_ = chunk;
    next_.store(0, std::memory_order_relaxed);
    inside_.fetch_and(~CLOSED, std::memory_order_release);   // open: publishes the fields above

    // Announce the job, THEN look for sleepers. A worker does the opposite:
    // registers as a sleeper, then re-checks the epoch. Whatever the timing, at
    // least one side notices the other, so no wake-up is lost.
    epoch_.fetch_add(1);
    if (sleepers_.load() > 0) {
        { const std::lock_guard<std::mutex> lock(mutex_); }
        wake_.notify_all();
    }

    work();   // the calling thread helps, until everything has been handed out
    inside_.fetch_or(CLOSED, std::memory_order_acquire);     // late workers stay out
    // Whoever did start may still be finishing a chunk.
    for (int i = 0; inside_.load(std::memory_order_acquire) != CLOSED; ++i) {
        if (i < SPINS) cpu_relax();
        else std::this_thread::yield();   // more threads than cores: let them run
    }
}

void ThreadPool::worker_loop() {
    uint64_t seen = 0;
    for (;;) {
        auto ready = [&] { return epoch_.load() != seen || stop_.load(); };
        for (int i = 0; i < SPINS && !ready(); ++i) cpu_relax();
        if (!ready()) {
            std::unique_lock<std::mutex> lock(mutex_);
            ++sleepers_;
            wake_.wait(lock, ready);
            --sleepers_;
        }
        if (stop_.load()) return;
        seen = epoch_.load();
        // Try to enter. If the job is already closed we only bump the counter for
        // a moment, which is harmless: we never look at the job itself.
        if (!(inside_.fetch_add(1, std::memory_order_acquire) & CLOSED)) work();
        inside_.fetch_sub(1, std::memory_order_release);
    }
}

}  // namespace wisteria
