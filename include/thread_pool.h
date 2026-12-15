#ifndef __THREAD_POOL_H__
#define __THREAD_POOL_H__

#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <atomic>

// Lightweight persistent fixed-size parallel-for pool (zero per-frame thread creation)
class FixedThreadPool {
public:
    explicit FixedThreadPool(size_t num_threads) : stop_(false), active_tasks_(0), gen_(0) {
        workers_.reserve(num_threads);
        for (size_t i = 0; i < num_threads; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~FixedThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            gen_++;
        }
        cv_start_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    // Run fn(i) for i in [0, count) in parallel using persistent workers, blocking until all finish
    void run_parallel(size_t count, const std::function<void(size_t)> &fn) {
        if (count == 0) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            task_fn_ = &fn;
            task_count_ = count;
            active_tasks_.store((int)count, std::memory_order_release);
            gen_++;
        }
        cv_start_.notify_all();

        std::unique_lock<std::mutex> lk(done_mtx_);
        cv_done_.wait(lk, [this]() { return active_tasks_.load(std::memory_order_acquire) == 0; });
    }

private:
    void worker_loop(size_t worker_id) {
        uint64_t last_gen = 0;
        while (true) {
            const std::function<void(size_t)> *fn = nullptr;
            size_t count = 0;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_start_.wait(lk, [this, last_gen]() { return stop_ || gen_ != last_gen; });
                if (stop_) return;
                last_gen = gen_;
                fn = task_fn_;
                count = task_count_;
            }
            if (worker_id < count) {
                for (size_t idx = worker_id; idx < count; idx += workers_.size()) {
                    (*fn)(idx);
                    if (active_tasks_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(done_mtx_);
                        cv_done_.notify_one();
                    }
                }
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::mutex done_mtx_;
    std::condition_variable cv_done_;
    const std::function<void(size_t)> *task_fn_ = nullptr;
    size_t task_count_ = 0;
    std::atomic<int> active_tasks_;
    uint64_t gen_;
    bool stop_;
};

#endif
