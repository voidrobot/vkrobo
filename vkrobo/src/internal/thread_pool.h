// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace vkrobo {
namespace internal {

inline void cpu_relax() noexcept {
#if defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
  __asm__ __volatile__("pause" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

// Persistent shared thread pool for batch-parallel CPU kernels and solvers (zero external deps).
// Uses a hybrid spin-then-park barrier: workers spin briefly (~150us) on an atomic generation
// counter before parking on a condition variable, eliminating ~0.5ms Linux futex wake latency
// across tight L-BFGS iterations while keeping 0% CPU usage when idle.
class CpuThreadPool {
 public:
  CpuThreadPool() {
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned total = std::min(8u, std::max(1u, hw));
    num_workers_ = (total > 1u) ? (total - 1u) : 0u;
    workers_.reserve(num_workers_);
    for (unsigned w = 0; w < num_workers_; ++w) {
      workers_.emplace_back([this, w]() { worker_loop(w); });
    }
  }

  ~CpuThreadPool() {
    stop_.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(mu_);
      generation_.fetch_add(1u, std::memory_order_release);
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  CpuThreadPool(const CpuThreadPool&) = delete;
  CpuThreadPool& operator=(const CpuThreadPool&) = delete;

  int total_threads() const noexcept { return static_cast<int>(num_workers_ + 1u); }

  template <typename Fn>
  void parallel_for(int count, int min_parallel, Fn&& fn) {
    if (count <= 0) return;
    if (num_workers_ == 0u || count < min_parallel) {
      fn(0, count);
      return;
    }
    bool expected = false;
    if (!in_use_.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
      fn(0, count);
      return;
    }

    struct InUseGuard {
      CpuThreadPool* pool;
      ~InUseGuard() { pool->in_use_.store(false, std::memory_order_release); }
    } in_use_guard{this};

    const int n_threads = std::min(static_cast<int>(num_workers_ + 1u), count);
    const int n_workers_active = n_threads - 1;
    std::function<void(int, int)> task = [&](int s, int e) { fn(s, e); };
    std::exception_ptr worker_exc = nullptr;
    std::mutex exc_mu;

    current_task_ = &task;
    current_dyn_task_ = nullptr;
    current_exc_ = &worker_exc;
    current_exc_mu_ = &exc_mu;
    current_count_ = count;
    current_chunk_ = 1;
    current_threads_ = n_threads;
    dynamic_mode_ = false;
    // All workers must acknowledge this generation before caller destroys stack-allocated task/locals.
    remaining_workers_.store(static_cast<int>(num_workers_), std::memory_order_relaxed);
    WorkerJoinGuard join_guard{this};
    generation_.fetch_add(1u, std::memory_order_seq_cst);

    if (parked_workers_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_start_.notify_all();
    }

    const int c_begin = static_cast<int>((static_cast<std::int64_t>(count) * n_workers_active) / n_threads);
    fn(c_begin, count);

    wait_workers();
    if (worker_exc) std::rethrow_exception(worker_exc);
  }

  // Atomic work-stealing dispatch: faster cores (e.g. QCS8275 Gold cores) claim more chunks automatically.
  // Callback signature: void(int worker_id, int begin, int end), where worker_id in [0, total_threads()).
  template <typename Fn>
  void parallel_for_dynamic(int count, int min_parallel, int chunk_size, Fn&& fn) {
    if (count <= 0) return;
    const int eff_chunk = std::max(1, chunk_size);
    if (num_workers_ == 0u || count < min_parallel) {
      fn(0, 0, count);
      return;
    }
    bool expected = false;
    if (!in_use_.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
      fn(0, 0, count);
      return;
    }

    struct InUseGuard {
      CpuThreadPool* pool;
      ~InUseGuard() { pool->in_use_.store(false, std::memory_order_release); }
    } in_use_guard{this};

    const int num_chunks = (count + eff_chunk - 1) / eff_chunk;
    const int n_threads = std::min(static_cast<int>(num_workers_ + 1u), num_chunks);
    const int n_workers_active = n_threads - 1;
    std::function<void(int, int, int)> dyn_task = [&](int tid, int s, int e) { fn(tid, s, e); };
    std::exception_ptr worker_exc = nullptr;
    std::mutex exc_mu;

    current_task_ = nullptr;
    current_dyn_task_ = &dyn_task;
    current_exc_ = &worker_exc;
    current_exc_mu_ = &exc_mu;
    current_count_ = count;
    current_chunk_ = eff_chunk;
    current_threads_ = n_threads;
    dynamic_mode_ = true;
    next_index_.store(0, std::memory_order_relaxed);
    // All workers must acknowledge this generation before caller destroys stack-allocated task/locals.
    remaining_workers_.store(static_cast<int>(num_workers_), std::memory_order_relaxed);
    WorkerJoinGuard join_guard{this};
    generation_.fetch_add(1u, std::memory_order_seq_cst);

    if (parked_workers_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_start_.notify_all();
    }

    const int caller_id = n_workers_active;
    for (;;) {
      const int start = next_index_.fetch_add(eff_chunk, std::memory_order_relaxed);
      if (start >= count) break;
      const int end = std::min(start + eff_chunk, count);
      fn(caller_id, start, end);
    }

    wait_workers();
    if (worker_exc) std::rethrow_exception(worker_exc);
  }

 private:
  static constexpr int kSpinIters = 12000;

  struct WorkerJoinGuard {
    CpuThreadPool* pool;
    ~WorkerJoinGuard() {
      pool->wait_workers();
      pool->current_task_ = nullptr;
      pool->current_dyn_task_ = nullptr;
      pool->current_exc_ = nullptr;
      pool->current_exc_mu_ = nullptr;
    }
  };

  void wait_workers() {
    int spins = 0;
    while (remaining_workers_.load(std::memory_order_acquire) > 0) {
      if (spins < kSpinIters) {
        cpu_relax();
        ++spins;
      } else {
        std::this_thread::yield();
      }
    }
  }

  void worker_loop(unsigned worker_idx) {
    std::uint64_t seen_gen = 0;
    for (;;) {
      // Short spin wait on atomic generation_ to avoid Linux futex sleep/wake (~0.5ms) during tight loops.
      std::uint64_t cur_gen = generation_.load(std::memory_order_acquire);
      if (cur_gen == seen_gen) {
        for (int s = 0; s < kSpinIters; ++s) {
          cpu_relax();
          cur_gen = generation_.load(std::memory_order_acquire);
          if (cur_gen != seen_gen) break;
        }
      }
      if (cur_gen == seen_gen) {
        parked_workers_.fetch_add(1, std::memory_order_seq_cst);
        std::unique_lock<std::mutex> lk(mu_);
        cv_start_.wait(lk, [&]() {
          cur_gen = generation_.load(std::memory_order_seq_cst);
          return cur_gen != seen_gen || stop_.load(std::memory_order_acquire);
        });
        parked_workers_.fetch_sub(1, std::memory_order_acq_rel);
      }
      if (stop_.load(std::memory_order_acquire)) return;
      seen_gen = cur_gen;

      const int n_threads = current_threads_;
      if (static_cast<int>(worker_idx) < n_threads - 1) {
        const bool dyn = dynamic_mode_;
        const int count = current_count_;
        const int chunk = current_chunk_;
        auto* task = current_task_;
        auto* dyn_task = current_dyn_task_;
        auto* exc_slot = current_exc_;
        auto* exc_mu = current_exc_mu_;
        try {
          if (dyn && dyn_task != nullptr) {
            for (;;) {
              const int start = next_index_.fetch_add(chunk, std::memory_order_relaxed);
              if (start >= count) break;
              const int end = std::min(start + chunk, count);
              (*dyn_task)(static_cast<int>(worker_idx), start, end);
            }
          } else if (!dyn && task != nullptr) {
            const int begin = static_cast<int>((static_cast<std::int64_t>(count) * worker_idx) / n_threads);
            const int end = static_cast<int>((static_cast<std::int64_t>(count) * (worker_idx + 1u)) / n_threads);
            if (begin < end) {
              (*task)(begin, end);
            }
          }
        } catch (...) {
          if (exc_slot != nullptr && exc_mu != nullptr) {
            std::lock_guard<std::mutex> elk(*exc_mu);
            if (!*exc_slot) *exc_slot = std::current_exception();
          }
        }
      }
      remaining_workers_.fetch_sub(1, std::memory_order_release);
    }
  }

  unsigned num_workers_ = 0u;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::atomic<std::uint64_t> generation_{0};
  std::atomic<bool> stop_{false};
  std::atomic<int> parked_workers_{0};
  std::function<void(int, int)>* current_task_ = nullptr;
  std::function<void(int, int, int)>* current_dyn_task_ = nullptr;
  std::exception_ptr* current_exc_ = nullptr;
  std::mutex* current_exc_mu_ = nullptr;
  int current_count_ = 0;
  int current_chunk_ = 1;
  int current_threads_ = 1;
  bool dynamic_mode_ = false;
  std::atomic<int> next_index_{0};
  std::atomic<int> remaining_workers_{0};
  std::atomic<bool> in_use_{false};
};

inline CpuThreadPool& cpu_thread_pool() {
  static CpuThreadPool pool;
  return pool;
}

}  // namespace internal
}  // namespace vkrobo
