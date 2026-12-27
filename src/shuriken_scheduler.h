// Shuriken: Adaptive memory-pressure-aware concurrency & scheduling helpers.

#ifndef SHURIKEN_SCHEDULER_H_
#define SHURIKEN_SCHEDULER_H_

#include <cstddef>
#include <cstdint>

namespace shuriken {

struct SystemMemoryInfo {
  uint64_t total_bytes = 0;
  uint64_t available_bytes = 0;
  bool valid = false;
};

/// Query live host RAM (GlobalMemoryStatusEx on Windows, /proc/meminfo on Linux,
/// vm_statistics64 on macOS). Fast and zero-dependency.
SystemMemoryInfo QuerySystemMemory() noexcept;

/// Compute how many additional jobs may be launched right now without breaching
/// `min_free_mem_bytes` headroom.
///
/// Guarantees:
/// - Always permits at least 1 active job (when active_jobs == 0) so builds
///   never deadlock even under severe external memory pressure.
/// - When min_free_mem_bytes == 0, returns `base_capacity` unchanged.
size_t ApplyMemoryPressureCap(size_t base_capacity,
                              int active_jobs,
                              uint64_t min_free_mem_bytes,
                              const SystemMemoryInfo* override_mem = nullptr) noexcept;

/// Compute adaptive worker thread count for parallel internal phases
/// (e.g. parallel pre-stat). Returns 1 for small workloads (< min_items_for_threads)
/// to avoid thread-launch overhead.
size_t AdaptiveThreadCount(size_t item_count,
                           size_t min_items_for_threads = 64,
                           size_t items_per_thread = 64) noexcept;

/// Zero-spawn-overhead persistent work-stealing parallel-for.
/// Safe to call reentrantly (nested calls execute inline on the worker thread).
void ParallelForRaw(size_t count,
                    void (*fn)(void* ctx, size_t idx),
                    void* ctx);

template <typename Fn>
inline void ParallelFor(size_t count, Fn&& fn) {
  if (count <= 1) {
    if (count == 1)
      fn(0);
    return;
  }
  struct Wrapper {
    Fn* f;
    static void Run(void* p, size_t idx) { (*static_cast<Wrapper*>(p)->f)(idx); }
  };
  Wrapper w{&fn};
  ParallelForRaw(count, &Wrapper::Run, &w);
}

}  // namespace shuriken

#endif  // SHURIKEN_SCHEDULER_H_
