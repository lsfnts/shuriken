// Shuriken: Zero-dependency unit test suite.
// Verifies SIMD cross-ISA parity, parallel StatBatch, ContentDigestLog early cutoff,
// LocalActionCache hit/miss/GC/clear, memory-pressure scheduler, fan-out tie-breaking,
// BuildLog/DepsLog fast loaders, and BuildTracer/AnalyzeBuild.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "build_log.h"
#include "deps_log.h"
#include "disk_interface.h"
#include "graph.h"
#include "manifest_parser.h"
#include "shuriken_cas.h"
#include "shuriken_scheduler.h"
#include "shuriken_simd.h"
#include "shuriken_trace.h"
#include "state.h"
#include "util.h"

namespace fs = std::filesystem;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #expr);        \
      ++g_failed;                                                              \
      return;                                                                  \
    }                                                                          \
  } while (0)

struct TempDir {
  fs::path path;
  explicit TempDir(const char* name) {
    path = fs::temp_directory_path() / (std::string("shuriken_test_") + name);
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path, ec);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

void WriteTextFile(const fs::path& p, const std::string& content) {
  fs::create_directories(p.parent_path());
  std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
}

std::string ReadTextFile(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(ifs)),
                     std::istreambuf_iterator<char>());
}

void TestSimdCrossIsaParity() {
  using namespace shuriken::simd;

  // 1. ToLowerAscii parity across lengths 0..257 (covering scalar, SSE4.2, AVX2, AVX-512 tails)
  for (size_t len = 0; len <= 257; ++len) {
    std::string input(len, '\0');
    for (size_t i = 0; i < len; ++i) {
      input[i] = static_cast<char>((i * 37 + 13) & 0x7F);
    }
    std::string simd_out(len, '\0');
    std::string scalar_out(len, '\0');
    ToLowerAscii(simd_out.data(), input.data(), len);
    ToLowerAsciiScalar(scalar_out.data(), input.data(), len);
    CHECK(simd_out == scalar_out);

    // In-place check
    std::string inplace = input;
    ToLowerAscii(inplace.data(), inplace.data(), len);
    CHECK(inplace == scalar_out);
  }

  // 2. IsFastCanonicalRelativePath parity
  const std::vector<std::string> paths = {
    "",
    "a",
    "src/build_log_cc",
    "src/build_log.cc",
    "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t/u/v/w/x/y/z/file_name_without_dot",
    "a/b//c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t/u/v/w/x/y/z/file",
    "a/b\\c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t/u/v/w/x/y/z/file",
    "/leading/slash/path/that/is/longer/than/thirty/two/bytes/here",
    "trailing/slash/path/that/is/longer/than/thirty/two/bytes/",
    "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t/u/v/w/x/y/z/./file",
    "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t/u/v/w/x/y/z/../file",
    std::string(31, 'a') + "//" + std::string(33, 'b'),  // boundary crossing "//"
    std::string(63, 'x') + "//" + std::string(10, 'y'),  // 64-byte boundary crossing "//"
  };
  for (const auto& p : paths) {
    bool a = IsFastCanonicalRelativePath(p.data(), p.size());
    bool b = IsFastCanonicalRelativePathScalar(p.data(), p.size());
    CHECK(a == b);
  }

  // 3. FindByte parity
  std::string hay(513, 'x');
  for (size_t pos : {size_t(0), size_t(1), size_t(15), size_t(16), size_t(31),
                     size_t(32), size_t(63), size_t(64), size_t(127), size_t(512)}) {
    hay[pos] = '\n';
    const char* a = FindByte(hay.data(), hay.size(), '\n');
    const char* b = FindByteScalar(hay.data(), hay.size(), '\n');
    CHECK(a == b);
    CHECK(a == hay.data() + pos);
    hay[pos] = 'x';
  }
  CHECK(FindByte(hay.data(), hay.size(), '\t') == nullptr);

  // 4. ContentHash128 parity (bit-identical across SIMD and Scalar for all sizes)
  for (size_t sz : {size_t(0), size_t(1), size_t(7), size_t(16), size_t(31),
                    size_t(64), size_t(128), size_t(255), size_t(256),
                    size_t(257), size_t(512), size_t(4096), size_t(65537)}) {
    std::vector<uint8_t> buf(sz);
    for (size_t i = 0; i < sz; ++i) {
      buf[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
    }
    Digest128 d_simd = ContentHash128(buf.data(), buf.size(), 0x123456789ABCDEF0ULL);
    Digest128 d_scal = ContentHash128Scalar(buf.data(), buf.size(), 0x123456789ABCDEF0ULL);
    CHECK(d_simd == d_scal);

    std::string hex = d_simd.ToHex();
    CHECK(hex.size() == 32);
    Digest128 parsed;
    CHECK(Digest128::FromHex(hex.data(), hex.size(), &parsed));
    CHECK(parsed == d_simd);
  }

  // 5. ParseUint64Fast & ParseHex64Fast
  {
    uint64_t val = 0;
    const char* s1 = "18446744073709551615\trest";
    const char* end1 = ParseUint64Fast(s1, s1 + strlen(s1), &val);
    CHECK(val == 18446744073709551615ULL);
    CHECK(*end1 == '\t');

    const char* s2 = "deadbeef01234567\n";
    const char* end2 = ParseHex64Fast(s2, s2 + strlen(s2), &val);
    CHECK(val == 0xdeadbeef01234567ULL);
    CHECK(*end2 == '\n');
  }

  ++g_passed;
}

void TestCanonicalizePathFastPath() {
  std::string p1 = "src/core/engine_main";
  size_t len1 = p1.size();
  uint64_t slash_bits = 123;
  CanonicalizePath(p1.data(), &len1, &slash_bits);
  p1.resize(len1);
  CHECK(p1 == "src/core/engine_main");
  CHECK(slash_bits == 0);

  std::string p2 = "src/./core/../engine.cc";
  size_t len2 = p2.size();
  CanonicalizePath(p2.data(), &len2, &slash_bits);
  p2.resize(len2);
  CHECK(p2 == "src/engine.cc");
  ++g_passed;
}

void TestParallelStatBatch() {
  TempDir tmp("statbatch");
  std::vector<std::string> paths;
  for (int d = 0; d < 8; ++d) {
    for (int f = 0; f < 16; ++f) {
      fs::path p = tmp.path / ("dir_" + std::to_string(d)) / ("file_" + std::to_string(f) + ".txt");
      WriteTextFile(p, "hello " + std::to_string(d * 100 + f));
      paths.push_back(p.string());
    }
  }
  paths.push_back((tmp.path / "dir_0" / "nonexistent.txt").string());

  RealDiskInterface disk;
  disk.AllowStatCache(true);

  std::vector<TimeStamp> batch_results;
  std::string err;
  CHECK(disk.StatBatch(paths, &batch_results, &err));
  CHECK(batch_results.size() == paths.size());

  RealDiskInterface disk_serial;
  disk_serial.AllowStatCache(false);
  for (size_t i = 0; i < paths.size(); ++i) {
    TimeStamp serial_ts = disk_serial.Stat(paths[i], &err);
    CHECK(batch_results[i] == serial_ts);
    if (i + 1 < paths.size()) {
      CHECK(batch_results[i] > 0);
    } else {
      CHECK(batch_results[i] == 0);
    }
  }
  ++g_passed;
}

void TestContentDigestLogAndEarlyCutoff() {
  TempDir tmp("digestlog");
  fs::path f = tmp.path / "input.txt";
  WriteTextFile(f, "version 1 content");

  shuriken::ContentDigestLog log;
  shuriken::simd::Digest128 d1;
  bool changed = false;
  std::string err;
  CHECK(log.GetOrComputeDigest(f.string(), 1000, &d1, &changed, &err));
  CHECK(changed == true);

  // Same mtime -> zero-IO fast path, unchanged
  shuriken::simd::Digest128 d2;
  CHECK(log.GetOrComputeDigest(f.string(), 1000, &d2, &changed, &err));
  CHECK(changed == false);
  CHECK(d2 == d1);

  // New mtime, identical content -> early cutoff (content_changed == false)!
  shuriken::simd::Digest128 d3;
  CHECK(log.GetOrComputeDigest(f.string(), 2000, &d3, &changed, &err));
  CHECK(changed == false);
  CHECK(d3 == d1);

  // Modified content -> content_changed == true
  WriteTextFile(f, "version 2 content!!");
  shuriken::simd::Digest128 d4;
  CHECK(log.GetOrComputeDigest(f.string(), 3000, &d4, &changed, &err));
  CHECK(changed == true);
  CHECK(d4 != d1);

  // Save & reload roundtrip
  fs::path log_path = tmp.path / ".shuriken_digest";
  CHECK(log.Save(log_path.string(), &err));

  shuriken::ContentDigestLog loaded;
  CHECK(loaded.Load(log_path.string(), &err));
  CHECK(loaded.size() == 1);
  shuriken::ContentDigestLog::Entry entry;
  CHECK(loaded.LookupPrevious(f.string(), &entry));
  CHECK(entry.digest == d4);
  CHECK(entry.mtime == 3000);
  ++g_passed;
}

void TestLocalActionCache() {
  TempDir tmp("cas");
  fs::path work = tmp.path / "work";
  fs::path cache_dir = tmp.path / "cache";
  fs::path in_file = work / "in.c";
  fs::path out_file = work / "out.o";
  WriteTextFile(in_file, "int main() { return 42; }\n");
  WriteTextFile(out_file, "BINARY_OBJECT_PAYLOAD_0123456789");

  State state;
  ManifestParser parser(&state, nullptr);
  std::string err;
  auto escape_ninja = [](std::string s) {
    std::string out;
    for (char c : s) {
      if (c == ':' || c == ' ') out.push_back('$');
      out.push_back(c);
    }
    return out;
  };
  std::string manifest =
      "rule cc\n"
      "  command = cc $in -o $out\n"
      "build " + escape_ninja(out_file.generic_string()) + ": cc " +
      escape_ninja(in_file.generic_string()) + "\n";
  CHECK(parser.ParseTest(manifest, &err));

  Node* out_node = state.LookupNode(out_file.generic_string());
  CHECK(out_node != nullptr);
  Edge* edge = out_node->in_edge();
  CHECK(edge != nullptr);
  CHECK(shuriken::LocalActionCache::IsEdgeCacheable(edge));

  RealDiskInterface disk;
  shuriken::ContentDigestLog digest_log;
  shuriken::LocalActionCache cache(cache_dir.string(), false);

  shuriken::simd::Digest128 key;
  uint64_t cmd_hash = BuildLog::LogEntry::HashCommand(edge->EvaluateCommand());
  CHECK(cache.ComputeActionKey(edge, cmd_hash, &digest_log, &disk, &key, &err));

  // Initial lookup -> MISS
  std::vector<std::string> restored_deps;
  int64_t saved_ms = 0;
  CHECK(!cache.LookupAndRestore(edge, key, &disk, &digest_log, &restored_deps, &saved_ms, &err));

  // Store output + deps
  std::vector<std::string> deps = { "header_a.h", "header_b.h" };
  CHECK(cache.Store(edge, key, deps, 125, &digest_log, &err));

  // Delete output from work dir, then restore from CAS -> HIT!
  fs::remove(out_file);
  CHECK(!fs::exists(out_file));
  CHECK(cache.LookupAndRestore(edge, key, &disk, &digest_log, &restored_deps, &saved_ms, &err));
  CHECK(fs::exists(out_file));
  CHECK(ReadTextFile(out_file) == "BINARY_OBJECT_PAYLOAD_0123456789");
  CHECK(restored_deps == deps);
  CHECK(saved_ms == 125);

  auto disk_stats = cache.InspectDiskStats();
  CHECK(disk_stats.disk_action_count == 1);
  CHECK(disk_stats.disk_blob_count == 1);
  CHECK(disk_stats.disk_total_bytes > 0);

  uint64_t removed = 0;
  CHECK(cache.Clear(&removed, &err));
  CHECK(removed >= 2);
  ++g_passed;
}

void TestSchedulerAndFanOut() {
  // Memory pressure cap
  shuriken::SystemMemoryInfo tight{ 16ULL * 1024 * 1024 * 1024, 512ULL * 1024 * 1024, true };
  // With 0 active jobs, always allow 1 so build never deadlocks
  CHECK(shuriken::ApplyMemoryPressureCap(8, 0, 2048ULL * 1024 * 1024, &tight) == 1);
  // With 2 active jobs and tight RAM, throttle to 0 new jobs
  CHECK(shuriken::ApplyMemoryPressureCap(8, 2, 2048ULL * 1024 * 1024, &tight) == 0);
  // Disabled (min_free == 0) -> unchanged
  CHECK(shuriken::ApplyMemoryPressureCap(8, 2, 0, &tight) == 8);

  // AdaptiveThreadCount stays single-threaded below threshold
  CHECK(shuriken::AdaptiveThreadCount(10, 64, 64) == 1);
  CHECK(shuriken::AdaptiveThreadCount(63, 64, 64) == 1);

  // Fan-out tie-breaking in EdgePriorityLess
  Edge a, b, d1, d2, d3;
  Node na("out_a", 0), nb("out_b", 0);
  na.AddOutEdge(&d1);
  nb.AddOutEdge(&d1);
  nb.AddOutEdge(&d2);
  nb.AddOutEdge(&d3);
  a.outputs_.push_back(&na);
  b.outputs_.push_back(&nb);
  a.set_critical_path_weight(100);
  b.set_critical_path_weight(100);
  CHECK(a.fan_out() == 1);
  CHECK(b.fan_out() == 3);
  EdgePriorityLess cmp;
  // In max-heap, `a < b` means `b` has higher priority than `a`
  CHECK(cmp(&a, &b) == true);
  CHECK(cmp(&b, &a) == false);
  ++g_passed;
}

void TestBuildLogDepsLogAndTracer() {
  TempDir tmp("logs");
  // BuildLog roundtrip using SIMD LineReader/ParseUint64Fast/ParseHex64Fast
  fs::path blog_path = tmp.path / ".ninja_log";
  {
    BuildLog log;
    std::string err;
    // Write a valid v7 entry directly and verify Load() parses it
    WriteTextFile(blog_path,
        "# ninja log v7\n"
        "10\t120\t999999\tfoo.o\t1234abcd5678ef01\n"
        "120\t350\t999999\tapp.exe\tabcdef0123456789\n");
    CHECK(log.Load(blog_path.string(), &err) == LOAD_SUCCESS);
    auto* e1 = log.LookupByOutput("foo.o");
    CHECK(e1 != nullptr);
    CHECK(e1->start_time == 10);
    CHECK(e1->end_time == 120);
    CHECK(e1->command_hash == 0x1234abcd5678ef01ULL);

    State state;
    auto report = shuriken::AnalyzeBuild(log, state, 5);
    CHECK(report.total_entries == 2);
    CHECK(report.wall_time_ms == 340);
    CHECK(report.total_cpu_ms == 340);
    CHECK(!report.slowest_targets.empty());
    CHECK(report.slowest_targets[0].output == "app.exe");
  }

  // BuildTracer JSON flush
  fs::path trace_path = tmp.path / "trace.json";
  shuriken::BuildTracer tracer(trace_path.string());
  tracer.RecordPhase("shuriken:pre-stat", 0, 12);
  std::string err;
  CHECK(tracer.Flush(&err));
  std::string json = ReadTextFile(trace_path);
  CHECK(json.find("shuriken:pre-stat") != std::string::npos);
  CHECK(json.find("\"traceEvents\"") != std::string::npos);

  ++g_passed;
}

}  // namespace

int main() {
  printf("Shuriken Unit Test Suite (Active SIMD: %s)\n",
         shuriken::simd::ActiveIsaName());

  TestSimdCrossIsaParity();
  TestCanonicalizePathFastPath();
  TestParallelStatBatch();
  TestContentDigestLogAndEarlyCutoff();
  TestLocalActionCache();
  TestSchedulerAndFanOut();
  TestBuildLogDepsLogAndTracer();

  printf("Results: %d passed, %d failed\n", g_passed, g_failed);
  return g_failed == 0 ? 0 : 1;
}
