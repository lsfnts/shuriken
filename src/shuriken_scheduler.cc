// Shuriken: Adaptive memory-pressure-aware concurrency & scheduling implementation.

#include "shuriken_scheduler.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace shuriken {

SystemMemoryInfo QuerySystemMemory() noexcept {
  SystemMemoryInfo info;
#ifdef _WIN32
  MEMORYSTATUSEX st;
  st.dwLength = sizeof(st);
  if (GlobalMemoryStatusEx(&st)) {
    info.total_bytes = static_cast<uint64_t>(st.ullTotalPhys);
    info.available_bytes = static_cast<uint64_t>(st.ullAvailPhys);
    info.valid = true;
  }
#elif defined(__linux__)
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (f) {
    char line[256];
    uint64_t total_kb = 0, avail_kb = 0, free_kb = 0;
    bool has_total = false, has_avail = false;
    while (std::fgets(line, sizeof(line), f)) {
      unsigned long long val = 0;
      if (std::sscanf(line, "MemTotal: %llu kB", &val) == 1) {
        total_kb = static_cast<uint64_t>(val);
        has_total = true;
      } else if (std::sscanf(line, "MemAvailable: %llu kB", &val) == 1) {
        avail_kb = static_cast<uint64_t>(val);
        has_avail = true;
      } else if (std::sscanf(line, "MemFree: %llu kB", &val) == 1) {
        free_kb = static_cast<uint64_t>(val);
      }
      if (has_total && has_avail)
        break;
    }
    std::fclose(f);
    if (has_total) {
      info.total_bytes = total_kb * 1024ULL;
      info.available_bytes = (has_avail ? avail_kb : free_kb) * 1024ULL;
      info.valid = true;
    }
  }
#elif defined(__APPLE__)
  int mib[2] = {CTL_HW, HW_MEMSIZE};
  uint64_t total = 0;
  size_t len = sizeof(total);
  if (sysctl(mib, 2, &total, &len, nullptr, 0) == 0) {
    info.total_bytes = total;
    vm_size_t page_size = 4096;
    host_page_size(mach_host_self(), &page_size);
    vm_statistics64_data_t vm_stat;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm_stat),
                          &count) == KERN_SUCCESS) {
      uint64_t avail_pages =
          static_cast<uint64_t>(vm_stat.free_count) +
          static_cast<uint64_t>(vm_stat.inactive_count);
      info.available_bytes = avail_pages * static_cast<uint64_t>(page_size);
      info.valid = true;
    }
  }
#endif
  return info;
}

size_t ApplyMemoryPressureCap(size_t base_capacity,
                              int active_jobs,
                              uint64_t min_free_mem_bytes,
                              const SystemMemoryInfo* override_mem) noexcept {
  if (base_capacity == 0 || min_free_mem_bytes == 0)
    return base_capacity;

  SystemMemoryInfo mem = override_mem ? *override_mem : QuerySystemMemory();
  if (!mem.valid)
    return base_capacity;

  if (mem.available_bytes >= min_free_mem_bytes) {
    // Smooth ramp: if we're within 2x headroom, allow launching at most 1-2
    // new jobs per tick so memory doesn't spike abruptly into OOM.
    if (mem.available_bytes < min_free_mem_bytes * 2 && base_capacity > 2) {
      return 2;
    }
    return base_capacity;
  }

  // Below headroom threshold: never deadlock if nothing is running yet.
  if (active_jobs <= 0)
    return 1;
  return 0;
}

size_t AdaptiveThreadCount(size_t item_count,
                           size_t min_items_for_threads,
                           size_t items_per_thread) noexcept {
  if (item_count < min_items_for_threads)
    return 1;
  unsigned hw = std::thread::hardware_concurrency();
  if (hw <= 1)
    return 1;
  size_t desired = (item_count + items_per_thread - 1) / items_per_thread;
  return std::min<size_t>(static_cast<size_t>(hw), std::max<size_t>(1, desired));
}

namespace {

thread_local bool g_in_pool_worker = false;

class PersistentWorkPool {
 public:
  static PersistentWorkPool& Global() {
    // Intentionally leaked on process exit to avoid static destruction races.
    static PersistentWorkPool* pool = new PersistentWorkPool();
    return *pool;
  }

  void Run(size_t count, void (*fn)(void*, size_t), void* ctx) {
    if (count <= 1 || g_in_pool_worker || worker_count_ == 0) {
      for (size_t i = 0; i < count; ++i)
        fn(ctx, i);
      return;
    }
    std::lock_guard<std::mutex> serial(dispatch_mu_);

    std::atomic<size_t> next{0};
    std::atomic<size_t> done{0};
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_fn_ = fn;
      job_ctx_ = ctx;
      job_count_ = count;
      job_next_ = &next;
      job_done_ = &done;
      ++epoch_;
      active_job_ = true;
    }
    cv_.notify_all();

    // Calling thread participates as worker #0.
    while (true) {
      size_t idx = next.fetch_add(1, std::memory_order_relaxed);
      if (idx >= count)
        break;
      fn(ctx, idx);
      done.fetch_add(1, std::memory_order_release);
    }

    // Wait for all items to complete.
    unsigned spins = 0;
    while (done.load(std::memory_order_acquire) < count) {
      if (spins < 256) {
        ++spins;
      } else {
        std::this_thread::yield();
      }
    }

    // Clear active job and drain all workers before stack-allocated next/done unwind.
    {
      std::lock_guard<std::mutex> lk(mu_);
      active_job_ = false;
      job_fn_ = nullptr;
    }
    while (active_workers_.load(std::memory_order_acquire) > 0) {
      std::this_thread::yield();
    }
  }

 private:
  PersistentWorkPool() {
    unsigned hw = std::thread::hardware_concurrency();
    size_t total = std::clamp<size_t>(hw ? hw : 4, 2, 16);
    worker_count_ = total - 1;
    workers_.reserve(worker_count_);
    for (size_t i = 0; i < worker_count_; ++i) {
      workers_.emplace_back([this] { WorkerLoop(); });
      workers_.back().detach();
    }
  }

  void WorkerLoop() {
    g_in_pool_worker = true;
    uint64_t seen_epoch = 0;
    for (;;) {
      void (*fn)(void*, size_t) = nullptr;
      void* ctx = nullptr;
      size_t count = 0;
      std::atomic<size_t>* next = nullptr;
      std::atomic<size_t>* done = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return active_job_ && epoch_ != seen_epoch; });
        seen_epoch = epoch_;
        active_workers_.fetch_add(1, std::memory_order_acq_rel);
        fn = job_fn_;
        ctx = job_ctx_;
        count = job_count_;
        next = job_next_;
        done = job_done_;
      }
      while (true) {
        size_t idx = next->fetch_add(1, std::memory_order_relaxed);
        if (idx >= count)
          break;
        fn(ctx, idx);
        done->fetch_add(1, std::memory_order_release);
      }
      active_workers_.fetch_sub(1, std::memory_order_release);
    }
  }

  std::mutex dispatch_mu_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<size_t> active_workers_{0};
  uint64_t epoch_ = 0;
  bool active_job_ = false;
  void (*job_fn_)(void*, size_t) = nullptr;
  void* job_ctx_ = nullptr;
  size_t job_count_ = 0;
  std::atomic<size_t>* job_next_ = nullptr;
  std::atomic<size_t>* job_done_ = nullptr;
  size_t worker_count_ = 0;
  std::vector<std::thread> workers_;
};

}  // namespace

void ParallelForRaw(size_t count, void (*fn)(void* ctx, size_t idx), void* ctx) {
  PersistentWorkPool::Global().Run(count, fn, ctx);
}

}  // namespace shuriken
