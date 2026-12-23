// Wisteria - a small thread pool for data-parallel loops.
//
// A forward pass opens ~200 parallel loops per token, each only tens of
// microseconds long. Waking a sleeping thread through the OS costs about as
// much as the work itself, so idle workers first SPIN for a short while (the
// next loop usually arrives within microseconds) and only then go to sleep.
//
// Work is handed out DYNAMICALLY: a thread takes the next chunk whenever it is
// free. That matters on hybrid CPUs such as the i5-13420H (4 fast P-cores and
// 4 slow E-cores): equal shares would leave the P-cores waiting for E-cores.
//
// The caller never waits for a worker that has not STARTED. Another program may
// be using that worker's core, and it could be milliseconds before the OS runs
// it again; if every loop waited for every worker, one busy core would stall
// the whole engine (we measured 5 tok/s instead of 35 that way).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace wisteria {

class ThreadPool {
public:
    explicit ThreadPool(size_t n_threads);   // including the calling thread; 1 = no workers
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    size_t size() const { return workers_.size() + 1; }

    // Calls f(begin, end) on pieces of [0, n) of `chunk` items (all of it at once if there are no workers), spread
    // over all threads, and returns when every piece is done. f must not throw.
    // Only one thread may call this at a time, and f must not call it again.
    template <typename F>
    void parallel_for(size_t n, size_t chunk, const F& f) {
        run(n, chunk, [](const void* ctx, size_t b, size_t e) { (*static_cast<const F*>(ctx))(b, e); }, &f);
    }

private:
    using Fn = void (*)(const void* ctx, size_t begin, size_t end);
    void run(size_t n, size_t chunk, Fn fn, const void* ctx);
    void work();
    void worker_loop();

    // The current job. Only written while the job is CLOSED and nobody is inside.
    Fn fn_ = nullptr;
    const void* ctx_ = nullptr;
    size_t n_ = 0, chunk_ = 1;

    // alignas(64): each counter on its own cache line, so threads hammering one
    // do not slow down readers of another ("false sharing").
    alignas(64) std::atomic<size_t> next_{0};       // next item to hand out
    // Number of workers inside the current job, plus the CLOSED flag. A worker
    // must enter before touching the job, and cannot enter once it is closed.
    static constexpr uint32_t CLOSED = 1u << 31;
    alignas(64) std::atomic<uint32_t> inside_{CLOSED};
    alignas(64) std::atomic<uint64_t> epoch_{0};    // job number
    std::atomic<bool> stop_{false};
    std::atomic<int> sleepers_{0};
    std::mutex mutex_;
    std::condition_variable wake_;
    std::vector<std::thread> workers_;
};

}  // namespace wisteria
