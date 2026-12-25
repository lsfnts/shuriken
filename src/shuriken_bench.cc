// Shuriken: Microbenchmark suite comparing Shuriken SIMD & parallel StatBatch
// against scalar/serial baselines.

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "disk_interface.h"
#include "shuriken_simd.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static double ElapsedMs(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

int main() {
  printf("Shuriken Benchmark Suite (Active SIMD: %s)\n\n",
         shuriken::simd::ActiveIsaName());

  // 1. ToLowerAscii (4 MiB buffer x 50 iterations = 200 MiB)
  {
    constexpr size_t kSize = 4 * 1024 * 1024;
    constexpr int kIters = 50;
    std::string src(kSize, 'A');
    for (size_t i = 0; i < kSize; ++i)
      src[i] = static_cast<char>('A' + (i % 58));
    std::string dst(kSize, '\0');

    auto t0 = Clock::now();
    for (int i = 0; i < kIters; ++i)
      shuriken::simd::ToLowerAsciiScalar(dst.data(), src.data(), kSize);
    auto t1 = Clock::now();

    auto t2 = Clock::now();
    for (int i = 0; i < kIters; ++i)
      shuriken::simd::ToLowerAscii(dst.data(), src.data(), kSize);
    auto t3 = Clock::now();

    double scalar_ms = ElapsedMs(t0, t1);
    double simd_ms = ElapsedMs(t2, t3);
    double total_gb = (static_cast<double>(kSize) * kIters) / (1024.0 * 1024.0 * 1024.0);
    printf("1. ToLowerAscii (200 MiB):\n");
    printf("   Scalar: %7.2f ms (%.2f GiB/s)\n", scalar_ms, total_gb / (scalar_ms / 1000.0));
    printf("   SIMD:   %7.2f ms (%.2f GiB/s)  [%.2fx speedup]\n\n",
           simd_ms, total_gb / (simd_ms / 1000.0), scalar_ms / simd_ms);
  }

  // 2. IsFastCanonicalRelativePath (100,000 realistic 64-byte paths x 20 iterations)
  {
    constexpr size_t kCount = 100000;
    constexpr int kIters = 20;
    std::vector<std::string> paths;
    paths.reserve(kCount);
    for (size_t i = 0; i < kCount; ++i) {
      paths.push_back("third_party/engine/modules/renderer/backend/vulkan/shader_pass_" +
                      std::to_string(i));
    }

    volatile size_t sink = 0;
    auto t0 = Clock::now();
    for (int it = 0; it < kIters; ++it) {
      size_t ok = 0;
      for (const auto& p : paths)
        ok += shuriken::simd::IsFastCanonicalRelativePathScalar(p.data(), p.size());
      sink += ok;
    }
    auto t1 = Clock::now();

    auto t2 = Clock::now();
    for (int it = 0; it < kIters; ++it) {
      size_t ok = 0;
      for (const auto& p : paths)
        ok += shuriken::simd::IsFastCanonicalRelativePath(p.data(), p.size());
      sink += ok;
    }
    auto t3 = Clock::now();

    double scalar_ms = ElapsedMs(t0, t1);
    double simd_ms = ElapsedMs(t2, t3);
    printf("2. IsFastCanonicalRelativePath (2,000,000 paths):\n");
    printf("   Scalar: %7.2f ms\n", scalar_ms);
    printf("   SIMD:   %7.2f ms  [%.2fx speedup]\n\n", simd_ms, scalar_ms / simd_ms);
    (void)sink;
  }

  // 3. ContentHash128 (16 MiB buffer x 20 iterations = 320 MiB)
  {
    constexpr size_t kSize = 16 * 1024 * 1024;
    constexpr int kIters = 20;
    std::vector<uint8_t> buf(kSize);
    for (size_t i = 0; i < kSize; ++i)
      buf[i] = static_cast<uint8_t>((i * 131 + 7) & 0xFF);

    volatile uint64_t sink = 0;
    auto t0 = Clock::now();
    for (int i = 0; i < kIters; ++i)
      sink ^= shuriken::simd::ContentHash128Scalar(buf.data(), buf.size(), i).lo;
    auto t1 = Clock::now();

    auto t2 = Clock::now();
    for (int i = 0; i < kIters; ++i)
      sink ^= shuriken::simd::ContentHash128(buf.data(), buf.size(), i).lo;
    auto t3 = Clock::now();

    double scalar_ms = ElapsedMs(t0, t1);
    double simd_ms = ElapsedMs(t2, t3);
    double total_gb = (static_cast<double>(kSize) * kIters) / (1024.0 * 1024.0 * 1024.0);
    printf("3. ContentHash128 (320 MiB):\n");
    printf("   Scalar: %7.2f ms (%.2f GiB/s)\n", scalar_ms, total_gb / (scalar_ms / 1000.0));
    printf("   SIMD:   %7.2f ms (%.2f GiB/s)  [%.2fx speedup]\n\n",
           simd_ms, total_gb / (simd_ms / 1000.0), scalar_ms / simd_ms);
    (void)sink;
  }

  // 4. Parallel StatBatch vs Serial Stat (64 directories x 32 files = 2,048 files)
  {
    fs::path root = fs::temp_directory_path() / "shuriken_bench_stat";
    std::error_code ec;
    fs::remove_all(root, ec);
    std::vector<std::string> paths;
    paths.reserve(64 * 32);
    for (int d = 0; d < 64; ++d) {
      fs::path dir = root / ("pkg_" + std::to_string(d));
      fs::create_directories(dir, ec);
      for (int f = 0; f < 32; ++f) {
        fs::path fp = dir / ("mod_" + std::to_string(f) + ".cc");
        std::ofstream ofs(fp, std::ios::binary);
        ofs << "// file\n";
        paths.push_back(fp.string());
      }
    }

    std::string err;
    RealDiskInterface serial_disk;
    serial_disk.AllowStatCache(false);
    auto t0 = Clock::now();
    for (const auto& p : paths)
      serial_disk.Stat(p, &err);
    auto t1 = Clock::now();

    RealDiskInterface batch_disk;
    batch_disk.AllowStatCache(true);
    std::vector<TimeStamp> out;
    auto t2 = Clock::now();
    batch_disk.StatBatch(paths, &out, &err);
    auto t3 = Clock::now();

    double serial_ms = ElapsedMs(t0, t1);
    double batch_ms = ElapsedMs(t2, t3);
    printf("4. Stat 2,048 files across 64 directories:\n");
    printf("   Serial Stat (no cache): %7.2f ms\n", serial_ms);
    printf("   Parallel StatBatch:     %7.2f ms  [%.2fx speedup]\n",
           batch_ms, serial_ms / batch_ms);

    fs::remove_all(root, ec);
  }

  return 0;
}
