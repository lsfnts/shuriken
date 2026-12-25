// Shuriken: Adaptive memory-pressure-aware concurrency & scheduling implementation.

#include "shuriken_scheduler.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <thread>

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

}  // namespace shuriken
