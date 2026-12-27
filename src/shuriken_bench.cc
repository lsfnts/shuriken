// Shuriken: Microbenchmark suite (Pass 1 + Pass 2).
// Measures SIMD vs Scalar throughput, rANS and LZ + rANS throughput, parallel StatBatch,
// parallel PreHashFiles, and binary .shuriken_graph snapshot vs ManifestParser.

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "disk_interface.h"
#include "manifest_parser.h"
#include "shuriken_cas.h"
#include "shuriken_graph_cache.h"
#include "shuriken_lz.h"
#include "shuriken_rans.h"
#include "shuriken_simd.h"
#include "state.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static double ElapsedMs(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

int main() {
  printf("Shuriken Benchmark Suite (Active SIMD: %s)\n\n",
         shuriken::simd::ActiveIsaName());

  // 1. ToLowerAscii (200 MiB)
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

    double s_ms = ElapsedMs(t0, t1), v_ms = ElapsedMs(t2, t3);
    double gb = (static_cast<double>(kSize) * kIters) / (1024.0 * 1024.0 * 1024.0);
    printf("1. ToLowerAscii (200 MiB):\n");
    printf("   Scalar: %7.2f ms (%.2f GiB/s)\n", s_ms, gb / (s_ms / 1000.0));
    printf("   SIMD:   %7.2f ms (%.2f GiB/s)  [%.2fx speedup]\n\n",
           v_ms, gb / (v_ms / 1000.0), s_ms / v_ms);
  }

  // 2. CountByte + FindAnyByte4 (200 MiB)
  {
    constexpr size_t kSize = 4 * 1024 * 1024;
    constexpr int kIters = 50;
    std::string buf(kSize, 'x');
    for (size_t i = 0; i < kSize; i += 64) buf[i] = '\n';

    volatile size_t sink = 0;
    auto t0 = Clock::now();
    for (int i = 0; i < kIters; ++i)
      sink += shuriken::simd::CountByteScalar(buf.data(), buf.size(), '\n');
    auto t1 = Clock::now();

    auto t2 = Clock::now();
    for (int i = 0; i < kIters; ++i)
      sink += shuriken::simd::CountByte(buf.data(), buf.size(), '\n');
    auto t3 = Clock::now();

    double s_ms = ElapsedMs(t0, t1), v_ms = ElapsedMs(t2, t3);
    double gb = (static_cast<double>(kSize) * kIters) / (1024.0 * 1024.0 * 1024.0);
    printf("2. CountByte (200 MiB newline scan):\n");
    printf("   Scalar: %7.2f ms (%.2f GiB/s)\n", s_ms, gb / (s_ms / 1000.0));
    printf("   SIMD:   %7.2f ms (%.2f GiB/s)  [%.2fx speedup]\n\n",
           v_ms, gb / (v_ms / 1000.0), s_ms / v_ms);
    (void)sink;
  }

  // 3. ContentHash128 (320 MiB)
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

    double s_ms = ElapsedMs(t0, t1), v_ms = ElapsedMs(t2, t3);
    double gb = (static_cast<double>(kSize) * kIters) / (1024.0 * 1024.0 * 1024.0);
    printf("3. ContentHash128 (320 MiB):\n");
    printf("   Scalar: %7.2f ms (%.2f GiB/s)\n", s_ms, gb / (s_ms / 1000.0));
    printf("   SIMD:   %7.2f ms (%.2f GiB/s)  [%.2fx speedup]\n\n",
           v_ms, gb / (v_ms / 1000.0), s_ms / v_ms);
    (void)sink;
  }

  // 4. rANS coder (256 KiB of structured text x 128 = 32 MiB)
  {
    std::string raw;
    for (int i = 0; raw.size() < 256 * 1024; ++i) {
      raw += "build obj/sub_" + std::to_string(i % 64) + "/unit_" +
             std::to_string(i % 256) + ".o: cxx src/sub_" +
             std::to_string(i % 64) + "/unit_" + std::to_string(i % 256) + ".cc\n";
    }
    std::string comp;
    std::vector<uint8_t> decomp;
    constexpr int kIters = 128;
    auto compress = [&](shuriken::simd::IsaTier tier) {
      for (int i = 0; i < kIters; ++i) {
        comp.clear();
        shuriken::rans::PutStream(reinterpret_cast<const uint8_t*>(raw.data()),
                                  raw.size(), tier, &comp);
      }
    };
    auto decompress = [&](shuriken::simd::IsaTier tier) {
      for (int i = 0; i < kIters; ++i) {
        const auto* in = reinterpret_cast<const uint8_t*>(comp.data());
        size_t len = 0;
        shuriken::rans::TakeStream(&in, in + comp.size(), raw.size(), tier,
                                   &decomp, &len);
      }
    };

    auto t0 = Clock::now();
    compress(shuriken::simd::IsaTier::Scalar);
    auto t1 = Clock::now();
    compress(shuriken::simd::ActiveIsaTier());
    auto t2 = Clock::now();

    auto t3 = Clock::now();
    decompress(shuriken::simd::IsaTier::Scalar);
    auto t4 = Clock::now();
    decompress(shuriken::simd::ActiveIsaTier());
    auto t5 = Clock::now();

    double cs_ms = ElapsedMs(t0, t1), cv_ms = ElapsedMs(t1, t2);
    double ds_ms = ElapsedMs(t3, t4), dv_ms = ElapsedMs(t4, t5);
    double mb = (static_cast<double>(raw.size()) * kIters) / (1024.0 * 1024.0);
    printf("4. rANS coder (32 MiB, ratio %.1f%%):\n",
           100.0 * static_cast<double>(comp.size()) / static_cast<double>(raw.size()));
    printf("   Compress Scalar: %7.2f ms (%6.1f MiB/s) | SIMD: %7.2f ms (%6.1f MiB/s) | %.2fx\n",
           cs_ms, mb / (cs_ms / 1000.0), cv_ms, mb / (cv_ms / 1000.0), cs_ms / cv_ms);
    printf("   Decomp   Scalar: %7.2f ms (%6.1f MiB/s) | SIMD: %7.2f ms (%6.1f MiB/s) | %.2fx\n\n",
           ds_ms, mb / (ds_ms / 1000.0), dv_ms, mb / (dv_ms / 1000.0), ds_ms / dv_ms);
  }

  // 4b. LZ + rANS, as used by --cache-compress, on this executable.
#ifdef _WIN32
  if (std::ifstream self("shuriken_bench.exe", std::ios::binary); self) {
#else
  if (std::ifstream self("/proc/self/exe", std::ios::binary); self) {
#endif
    const std::string raw((std::istreambuf_iterator<char>(self)), {});
    std::string comp, decomp;
    auto t0 = Clock::now();
    shuriken::lz::Compress(raw.data(), raw.size(), &comp);
    auto t1 = Clock::now();
    shuriken::lz::Decompress(comp.data(), comp.size(), &decomp);
    auto t2 = Clock::now();
    const double mb = static_cast<double>(raw.size()) / (1024.0 * 1024.0);
    printf("4b. LZ + rANS of this executable (%.1f MiB, ratio %.1f%%):\n", mb,
           100.0 * static_cast<double>(comp.size()) / static_cast<double>(raw.size()));
    printf("   Compress: %6.1f MiB/s | Decompress: %6.1f MiB/s\n\n",
           mb / (ElapsedMs(t0, t1) / 1000.0), mb / (ElapsedMs(t1, t2) / 1000.0));
  }

  // 5. Parallel StatBatch vs Serial Stat (2,048 files / 64 dirs)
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
    for (const auto& p : paths) serial_disk.Stat(p, &err);
    auto t1 = Clock::now();

    RealDiskInterface batch_disk;
    batch_disk.AllowStatCache(true);
    std::vector<TimeStamp> out;
    auto t2 = Clock::now();
    batch_disk.StatBatch(paths, &out, &err);
    auto t3 = Clock::now();

    printf("5. Stat 2,048 files across 64 directories:\n");
    printf("   Serial Stat:        %7.2f ms\n", ElapsedMs(t0, t1));
    printf("   Parallel StatBatch: %7.2f ms  [%.2fx speedup]\n\n",
           ElapsedMs(t2, t3), ElapsedMs(t0, t1) / ElapsedMs(t2, t3));
    fs::remove_all(root, ec);
  }

  // 6. Binary .shuriken_graph Snapshot vs ManifestParser (5,000-edge build.ninja)
  {
    fs::path root = fs::temp_directory_path() / "shuriken_bench_graph";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);
    fs::path mf = root / "build.ninja";
    fs::path snap = root / ".shuriken_graph";
    {
      std::ofstream ofs(mf, std::ios::binary);
      ofs << "cflags = -O2 -Wall -Wextra\n"
          << "rule cxx\n  command = clang++ $cflags -c $in -o $out\n"
          << "rule link\n  command = clang++ $in -o $out\n";
      for (int i = 0; i < 5000; ++i) {
        ofs << "build obj/unit_" << i << ".o: cxx src/unit_" << i
            << ".cc | inc/common_" << (i % 32) << ".h\n";
      }
      ofs << "build app.exe: link";
      for (int i = 0; i < 5000; ++i) ofs << " obj/unit_" << i << ".o";
      ofs << "\ndefault app.exe\n";
    }

    RealDiskInterface disk;
    std::string err;
    std::vector<std::string> mfs;
    auto t0 = Clock::now();
    {
      State s;
      ManifestParser p(&s, &disk);
      p.SetLoadedFilesSink(&mfs);
      p.Load(mf.string(), &err);
      shuriken::SaveGraphSnapshot(snap.string(), s, mfs, &disk, &err);
    }
    auto t1 = Clock::now();

    // Warmup both files so Windows Defender / OS page cache don't skew one side
    {
      State s1, s2;
      ManifestParser p(&s1, &disk);
      p.Load(mf.string(), &err);
      shuriken::TryLoadGraphSnapshot(snap.string(), &s2, &disk, nullptr, &err);
    }

    // Measure steady-state ManifestParser parse vs Binary Graph Snapshot load (5x)
    constexpr int kGraphIters = 5;
    auto t2 = Clock::now();
    for (int i = 0; i < kGraphIters; ++i) {
      State s;
      ManifestParser p(&s, &disk);
      p.Load(mf.string(), &err);
    }
    auto t3 = Clock::now();

    auto t4 = Clock::now();
    for (int i = 0; i < kGraphIters; ++i) {
      State s;
      shuriken::TryLoadGraphSnapshot(snap.string(), &s, &disk, nullptr, &err);
    }
    auto t5 = Clock::now();

    double parse_ms = ElapsedMs(t2, t3) / kGraphIters;
    double snap_ms = ElapsedMs(t4, t5) / kGraphIters;
    printf("6. Load 5,001-edge build.ninja graph (steady-state avg):\n");
    printf("   ManifestParser (text):       %7.2f ms\n", parse_ms);
    printf("   .shuriken_graph (binary):    %7.2f ms  [%.2fx speedup]\n\n",
           snap_ms, parse_ms / snap_ms);
    (void)t0; (void)t1;
    fs::remove_all(root, ec);
  }

  // 7. Cascading SIMD MatchLen (200 MiB) + Parallel Multi-Block LZR2 (4 MiB x 8 = 32 MiB)
  {
    constexpr size_t kSize = 4 * 1024 * 1024;
    std::vector<uint8_t> a(kSize, 0x5A), b(kSize, 0x5A);
    b[kSize - 1] = 0x5B;
    volatile size_t sink = 0;
    auto t0 = Clock::now();
    for (int i = 0; i < 50; ++i)
      sink += shuriken::simd::MatchLenScalar(a.data(), b.data(), kSize);
    auto t1 = Clock::now();
    auto t2 = Clock::now();
    for (int i = 0; i < 50; ++i)
      sink += shuriken::simd::MatchLen(a.data(), b.data(), kSize);
    auto t3 = Clock::now();
    double s_ms = ElapsedMs(t0, t1), v_ms = ElapsedMs(t2, t3);
    double gb = (static_cast<double>(kSize) * 50) / (1024.0 * 1024.0 * 1024.0);
    printf("7. MatchLen (200 MiB):\n");
    printf("   Scalar: %7.2f ms (%.2f GiB/s)\n", s_ms, gb / (s_ms / 1000.0));
    printf("   SIMD:   %7.2f ms (%.2f GiB/s)  [%.2fx speedup]\n\n",
           v_ms, gb / (v_ms / 1000.0), s_ms / v_ms);
    (void)sink;

    std::string raw;
    raw.reserve(kSize);
    for (int i = 0; raw.size() < kSize; ++i) {
      raw += "build obj/sub_" + std::to_string(i % 64) + "/unit_" +
             std::to_string(i % 256) + ".o: cxx src/sub_" +
             std::to_string(i % 64) + "/unit_" + std::to_string(i % 256) + ".cc\n";
    }
    std::string comp, decomp;
    shuriken::lz::Compress(raw.data(), raw.size(), &comp);  // warmup persistent pool
    shuriken::lz::Decompress(comp.data(), comp.size(), &decomp);
    constexpr int kPasses = 8;
    auto c0 = Clock::now();
    for (int i = 0; i < kPasses; ++i)
      shuriken::lz::Compress(raw.data(), raw.size(), &comp);
    auto c1 = Clock::now();
    auto d0 = Clock::now();
    for (int i = 0; i < kPasses; ++i)
      shuriken::lz::Decompress(comp.data(), comp.size(), &decomp);
    auto d1 = Clock::now();
    double c_ms = ElapsedMs(c0, c1), d_ms = ElapsedMs(d0, d1);
    double mib = (static_cast<double>(raw.size()) * kPasses) / (1024.0 * 1024.0);
    printf("8. LZ77+rANS LZR2 Parallel Codec (%.0f MiB, ratio %.1f%%):\n",
           mib, 100.0 * static_cast<double>(comp.size()) / static_cast<double>(raw.size()));
    printf("   Compress:   %7.2f ms (%7.1f MiB/s)\n", c_ms, mib / (c_ms / 1000.0));
    printf("   Decompress: %7.2f ms (%7.1f MiB/s)\n", d_ms, mib / (d_ms / 1000.0));
  }

  return 0;
}
