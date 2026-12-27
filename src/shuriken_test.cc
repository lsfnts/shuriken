// Shuriken: Zero-dependency unit test suite (Pass 1 + Pass 2).
// Verifies SIMD cross-ISA parity (ToLowerAscii, IsFastCanonicalRelativePath,
// FindByte, CountByte, FindAnyByte4, ContentHash128, ParseUint64Fast/Hex64Fast),
// parallel StatBatch, LZ + rANS codec, ContentDigestLog + PreHashFiles,
// LocalActionCache (raw, compressed, hardlink), binary .shuriken_graph
// snapshot roundtrip & invalidation, memory-pressure scheduler, fan-out
// tie-breaking, BuildLog, BuildTracer, per-rule AnalyzeBuild, and -t audit.

#include <algorithm>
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
#include "shuriken_graph_cache.h"
#include "shuriken_lz.h"
#include "shuriken_rans.h"
#include "shuriken_scheduler.h"
#include "shuriken_simd.h"
#include "shuriken_trace.h"
#include "shuriken_watch.h"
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

std::string EscapeNinjaPath(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == ':' || c == ' ') out.push_back('$');
    out.push_back(c);
  }
  return out;
}

void TestSimdCrossIsaParity() {
  using namespace shuriken::simd;

  for (size_t len = 0; len <= 257; ++len) {
    std::string input(len, '\0');
    for (size_t i = 0; i < len; ++i)
      input[i] = static_cast<char>((i * 37 + 13) & 0x7F);
    std::string simd_out(len, '\0'), scalar_out(len, '\0');
    ToLowerAscii(simd_out.data(), input.data(), len);
    ToLowerAsciiScalar(scalar_out.data(), input.data(), len);
    CHECK(simd_out == scalar_out);
    std::string inplace = input;
    ToLowerAscii(inplace.data(), inplace.data(), len);
    CHECK(inplace == scalar_out);
  }

  const std::vector<std::string> paths = {
    "", "a", "src/build_log_cc", "src/build_log.cc",
    "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t/u/v/w/x/y/z/file_name_without_dot",
    "a/b//c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t/u/v/w/x/y/z/file",
    "a/b\\c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t/u/v/w/x/y/z/file",
    "/leading/slash/path/that/is/longer/than/thirty/two/bytes/here",
    "trailing/slash/path/that/is/longer/than/thirty/two/bytes/",
    std::string(31, 'a') + "//" + std::string(33, 'b'),
    std::string(63, 'x') + "//" + std::string(10, 'y'),
  };
  for (const auto& p : paths) {
    CHECK(IsFastCanonicalRelativePath(p.data(), p.size()) ==
          IsFastCanonicalRelativePathScalar(p.data(), p.size()));
  }

  // FindByte, CountByte, and FindAnyByte4 parity across lengths 0..513
  for (size_t len : {size_t(0), size_t(1), size_t(15), size_t(16), size_t(31),
                     size_t(32), size_t(63), size_t(64), size_t(129), size_t(513)}) {
    std::string buf(len, 'x');
    for (size_t i = 0; i < len; i += 7) buf[i] = '\n';
    CHECK(CountByte(buf.data(), buf.size(), '\n') ==
          CountByteScalar(buf.data(), buf.size(), '\n'));
    CHECK(FindByte(buf.data(), buf.size(), '\n') ==
          FindByteScalar(buf.data(), buf.size(), '\n'));
    CHECK(FindAnyByte4(buf.data(), buf.size(), ' ', '\t', '\r', '\n') ==
          FindAnyByte4Scalar(buf.data(), buf.size(), ' ', '\t', '\r', '\n'));
  }

  std::string hay(257, 'z');
  for (size_t pos : {size_t(0), size_t(15), size_t(16), size_t(31), size_t(32),
                     size_t(63), size_t(64), size_t(256)}) {
    hay[pos] = ':';
    CHECK(FindAnyByte4(hay.data(), hay.size(), ' ', '\\', ':', '\n') == hay.data() + pos);
    hay[pos] = 'z';
  }
  CHECK(FindAnyByte4(hay.data(), hay.size(), ' ', '\\', ':', '\n') == nullptr);

  for (size_t sz : {size_t(0), size_t(1), size_t(16), size_t(31), size_t(64),
                    size_t(255), size_t(256), size_t(257), size_t(4096), size_t(65537)}) {
    std::vector<uint8_t> buf(sz);
    for (size_t i = 0; i < sz; ++i)
      buf[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
    Digest128 d_simd = ContentHash128(buf.data(), buf.size(), 0x123456789ABCDEF0ULL);
    Digest128 d_scal = ContentHash128Scalar(buf.data(), buf.size(), 0x123456789ABCDEF0ULL);
    CHECK(d_simd == d_scal);
    Digest128 parsed;
    CHECK(Digest128::FromHex(d_simd.ToHex().data(), 32, &parsed));
    CHECK(parsed == d_simd);
  }

  // Every single-byte change must change both halves of the digest, also when
  // the surrounding data is zero.
  for (size_t sz = 1; sz <= 100; ++sz) {
    for (char fill : { '\0', 'a' }) {
      const std::string base(sz, fill);
      const Digest128 base_digest = ContentHash128(base.data(), sz);
      for (size_t i = 0; i < sz; ++i) {
        std::string changed = base;
        changed[i] = 'b';
        const Digest128 digest = ContentHash128(changed.data(), sz);
        CHECK(digest.lo != base_digest.lo);
        CHECK(digest.hi != base_digest.hi);
      }
    }
  }

  uint64_t val = 0;
  const char* s1 = "18446744073709551615\trest";
  CHECK(*ParseUint64Fast(s1, s1 + strlen(s1), &val) == '\t');
  CHECK(val == 18446744073709551615ULL);
  const char* s2 = "deadbeef01234567\n";
  CHECK(*ParseHex64Fast(s2, s2 + strlen(s2), &val) == '\n');
  CHECK(val == 0xdeadbeef01234567ULL);

  ++g_passed;
}

void TestCanonicalizePathFastPath() {
  std::string p1 = "src/core/engine_main";
  size_t len1 = p1.size();
  uint64_t slash_bits = 123;
  CanonicalizePath(p1.data(), &len1, &slash_bits);
  p1.resize(len1);
  CHECK(p1 == "src/core/engine_main" && slash_bits == 0);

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
    CHECK(batch_results[i] == disk_serial.Stat(paths[i], &err));
  }
  ++g_passed;
}

void TestRansCodec() {
  using shuriken::simd::IsaTier;
  auto encode = [](const std::string& data, IsaTier tier) {
    std::string out;
    shuriken::rans::PutStream(reinterpret_cast<const uint8_t*>(data.data()),
                              data.size(), tier, &out);
    return out;
  };
  // Every tier must write the same bytes, and read them back.
  std::string reference;
  auto check = [&](const std::string& data) {
    reference = encode(data, IsaTier::Scalar);
    CHECK(reference.size() <= data.size() + 4);
    for (IsaTier tier : { IsaTier::Scalar, IsaTier::SSE42, IsaTier::AVX2,
                          IsaTier::AVX512 }) {
      if (tier > shuriken::simd::ActiveIsaTier()) continue;
      CHECK(encode(data, tier) == reference);
      const auto* in = reinterpret_cast<const uint8_t*>(reference.data());
      const uint8_t* const end = in + reference.size();
      std::vector<uint8_t> out;
      size_t len = 0;
      CHECK(shuriken::rans::TakeStream(&in, end, data.size(), tier, &out, &len));
      CHECK(in == end && len == data.size());
      CHECK(std::equal(data.begin(), data.end(), out.begin(),
                       [](char a, uint8_t b) { return static_cast<uint8_t>(a) == b; }));
    }
  };

  std::string text;
  for (int i = 0; i < 1600; ++i) {
    text += "build obj/module_" + std::to_string(i % 16) +
            ".o: cxx src/module_" + std::to_string(i % 16) + ".cc\n";
  }
  check(text);
  CHECK(reference.size() < text.size() * 65 / 100);
  check(std::string(10000, 'A'));
  CHECK(reference.size() < 8);

  // From one byte that nearly always comes, which has a frequency close to the
  // maximum, to all of them alike. The short ones have fewer lanes.
  uint64_t seed = 0x2545F4914F6CDD1DULL;
  auto random = [&seed] {
    seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27;
    return static_cast<uint32_t>((seed * 2685821657736338717ULL) >> 32);
  };
  std::vector<size_t> sizes = { 4096, 65536, 200003 };
  for (size_t size = 0; size < 70; ++size) sizes.push_back(size);
  for (size_t size = 500; size < 550; ++size) sizes.push_back(size);
  for (unsigned rarity : { 1u, 2u, 3u, 5u, 16u, 100u, 1000u, 4096u, 30000u }) {
    for (uint32_t symbols : { 2u, 7u, 256u }) {
      for (size_t size : sizes) {
        std::string skewed(size, 'A');
        for (char& c : skewed)
          if (random() % rarity == 0) c = static_cast<char>(random() % symbols);
        check(skewed);
      }
    }
  }
  ++g_passed;
}

void TestLzCodec() {
  uint64_t seed = 0x9E3779B97F4A7C15ULL;
  auto random = [&seed](uint32_t limit) {
    seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27;
    return static_cast<uint32_t>((seed * 2685821657736338717ULL) >> 32) % limit;
  };
  std::string packed, unpacked;

  // Must be compressed well: long runs, short periods and distant repeats.
  for (size_t period = 1; period <= 40; ++period) {
    std::string data;
    for (size_t i = 0; i < period; ++i)
      data.push_back(static_cast<char>(random(256)));
    while (data.size() < 5000)
      data.push_back(data[data.size() - period]);
    CHECK(shuriken::lz::Compress(data.data(), data.size(), &packed));
    CHECK(packed.size() < 250);
    CHECK(shuriken::lz::Decompress(packed.data(), packed.size(), &unpacked));
    CHECK(unpacked == data);
  }

  // Must not grow, whatever it is.
  std::string noise(300000, '\0');
  for (char& c : noise) c = static_cast<char>(random(256));
  CHECK(!shuriken::lz::Compress(noise.data(), noise.size(), &packed));
  CHECK(!shuriken::lz::Compress("", 0, &packed));

  // Mixtures of literals and copies, of all sizes around the block sizes.
  std::vector<std::string> blobs;
  for (int round = 0; round < 300; ++round) {
    const size_t size = round < 200 ? random(3000) : random(700000);
    const uint32_t alphabet = 1 + random(256);
    const uint32_t copy_chance = random(12);
    std::string data;
    while (data.size() < size) {
      if (!data.empty() && random(12) < copy_chance) {
        const size_t offset =
            1 + random(static_cast<uint32_t>(
                    random(2) ? std::min<size_t>(data.size(), 50) : data.size()));
        for (uint32_t n = 1 + random(random(8) ? 40 : 5000); n > 0; --n)
          data.push_back(data[data.size() - offset]);
      } else {
        for (uint32_t n = 1 + random(30); n > 0; --n)
          data.push_back(static_cast<char>(random(alphabet)));
      }
    }
    if (!shuriken::lz::Compress(data.data(), data.size(), &packed)) continue;
    CHECK(packed.size() < data.size());
    CHECK(shuriken::lz::Decompress(packed.data(), packed.size(), &unpacked));
    CHECK(unpacked == data);
    if (packed.size() < 20000) blobs.push_back(packed);
  }
  CHECK(blobs.size() > 50);

  // Damaged blobs must be rejected or decode to something, but never crash.
  // Run this with -Db_sanitize=address,undefined to make it meaningful.
  for (int round = 0; round < 20000; ++round) {
    std::string bad = blobs[random(static_cast<uint32_t>(blobs.size()))];
    // Keep the raw size, so that not everything fails at the first check.
    for (uint32_t n = 1 + random(4); n > 0; --n) {
      const size_t at =
          12 + random(static_cast<uint32_t>(
                   random(2) ? std::min<size_t>(bad.size() - 12, 150)
                             : bad.size() - 12));
      bad[at] = static_cast<char>(random(256));
    }
    if (random(8) == 0) bad.resize(random(static_cast<uint32_t>(bad.size())));
    shuriken::lz::Decompress(bad.data(), bad.size(), &unpacked);
  }
  ++g_passed;
}

void TestContentDigestLogAndPreHash() {
  TempDir tmp("digestlog");
  std::vector<std::pair<std::string, TimeStamp>> batch;
  for (int i = 0; i < 32; ++i) {
    fs::path p = tmp.path / ("f_" + std::to_string(i) + ".txt");
    WriteTextFile(p, "payload_" + std::to_string(i));
    batch.emplace_back(p.string(), 1000 + i);
  }

  shuriken::ContentDigestLog log;
  CHECK(log.PreHashFiles(batch) == 32);
  // Second call at same mtimes -> 0 newly hashed
  CHECK(log.PreHashFiles(batch) == 0);

  // Verify early cutoff on mtime bump with identical bytes
  shuriken::simd::Digest128 d1, d2;
  bool changed = false;
  std::string err;
  CHECK(log.GetOrComputeDigest(batch[0].first, 1000, &d1, &changed, &err));
  CHECK(!changed);
  CHECK(log.GetOrComputeDigest(batch[0].first, 9999, &d2, &changed, &err));
  CHECK(!changed && d1 == d2);

  // Save & reload roundtrip
  fs::path log_path = tmp.path / ".shuriken_digest";
  CHECK(log.Save(log_path.string(), &err));
  shuriken::ContentDigestLog loaded;
  CHECK(loaded.Load(log_path.string(), &err));
  CHECK(loaded.size() == 32);
  ++g_passed;
}

void TestLocalActionCacheCompressedAndHardlink() {
  TempDir tmp("cas");
  fs::path work = tmp.path / "work";
  fs::path cache_dir = tmp.path / "cache";
  fs::path in_file = work / "in.c";
  fs::path out_file = work / "out.o";
  WriteTextFile(in_file, "int main() { return 42; }\n");
  std::string payload;
  for (int i = 0; i < 200; ++i) payload += "OBJECT_SECTION_DATA_0123456789\n";
  WriteTextFile(out_file, payload);

  State state;
  ManifestParser parser(&state, nullptr);
  std::string err;
  std::string manifest =
      "rule cc\n"
      "  command = cc $in -o $out\n"
      "build " + EscapeNinjaPath(out_file.generic_string()) + ": cc " +
      EscapeNinjaPath(in_file.generic_string()) + "\n";
  CHECK(parser.ParseTest(manifest, &err));

  Edge* edge = state.LookupNode(out_file.generic_string())->in_edge();
  RealDiskInterface disk;
  shuriken::ContentDigestLog digest_log;
  shuriken::LocalActionCache cache(cache_dir.string(), false,
                                   /*compress_blobs=*/true,
                                   /*allow_hardlink=*/true);

  shuriken::simd::Digest128 key;
  uint64_t cmd_hash = BuildLog::LogEntry::HashCommand(edge->EvaluateCommand());
  CHECK(cache.ComputeActionKey(edge, cmd_hash, &digest_log, &disk, &key, &err));

  std::vector<shuriken::LocalActionCache::FileState> restored_deps;
  int64_t saved_ms = 0;
  std::string output;
  CHECK(!cache.LookupAndRestore(edge, key, &disk, &digest_log, &restored_deps,
                                &output, &saved_ms, &err));

  std::vector<shuriken::LocalActionCache::FileState> deps;
  for (const char* name : { "a.h", "b.h" }) {
    const std::string path = (work / name).generic_string();
    WriteTextFile(path, "header");
    deps.push_back({ path, disk.Stat(path, &err) });
  }
  CHECK(cache.Store(edge, key, deps, "a warning", 125, &digest_log, &err));
  CHECK(cache.SessionStats().session_compressed_bytes_saved > 0);

  fs::remove(out_file);
  CHECK(cache.LookupAndRestore(edge, key, &disk, &digest_log, &restored_deps,
                               &output, &saved_ms, &err));
  CHECK(ReadTextFile(out_file) == payload);
  CHECK(restored_deps.size() == 2 && restored_deps[1].path == deps[1].path);
  CHECK(saved_ms == 125 && output == "a warning");

  // A changed header must invalidate the entry.
  WriteTextFile(deps[1].path, "changed header");
  CHECK(!cache.LookupAndRestore(edge, key, &disk, &digest_log, &restored_deps,
                                &output, &saved_ms, &err));

  uint64_t removed = 0;
  CHECK(cache.Clear(&removed, &err));
  CHECK(removed >= 2);
  ++g_passed;
}

void TestBinaryGraphSnapshotRoundtrip() {
  TempDir tmp("graphcache");
  fs::path mf = tmp.path / "build.ninja";
  fs::path snap = tmp.path / ".shuriken_graph";
  WriteTextFile(mf,
      "cflags = -O2 -Wall\n"
      "pool link_pool\n"
      "  depth = 2\n"
      "rule cc\n"
      "  command = clang++ $cflags -c $in -o $out\n"
      "  restat = 1\n"
      "rule link\n"
      "  command = clang++ $in -o $out\n"
      "  pool = link_pool\n"
      "build a.o: cc a.cc | common.h || gen_dir\n"
      "build b.o: cc b.cc | common.h\n"
      "  cflags = -O3\n"
      "build app: link a.o b.o\n"
      "default app\n");

  RealDiskInterface disk;
  State s1;
  ManifestParser parser(&s1, &disk);
  std::vector<std::string> loaded_files;
  parser.SetLoadedFilesSink(&loaded_files);
  std::string err;
  CHECK(parser.Load(mf.string(), &err));
  CHECK(loaded_files.size() == 1);

  CHECK(shuriken::SaveGraphSnapshot(snap.string(), s1, loaded_files, &disk, &err));

  // Load into fresh State and verify lossless parity
  State s2;
  std::vector<std::string> out_mfs;
  CHECK(shuriken::TryLoadGraphSnapshot(snap.string(), &s2, &disk, &out_mfs, &err));
  CHECK(s2.edges_.size() == s1.edges_.size());
  CHECK(s2.paths_.size() == s1.paths_.size());
  CHECK(s2.defaults_.size() == 1 && s2.defaults_[0]->path() == "app");
  CHECK(s2.LookupPool("link_pool") != nullptr &&
        s2.LookupPool("link_pool")->depth() == 2);

  // Verify per-edge BindingEnv override survived!
  Node* b_o = s2.LookupNode("b.o");
  CHECK(b_o != nullptr && b_o->in_edge() != nullptr);
  CHECK(b_o->in_edge()->EvaluateCommand() == "clang++ -O3 -c b.cc -o b.o");
  Node* a_o = s2.LookupNode("a.o");
  CHECK(a_o != nullptr && a_o->in_edge() != nullptr);
  CHECK(a_o->in_edge()->EvaluateCommand() == "clang++ -O2 -Wall -c a.cc -o a.o");
  CHECK(a_o->in_edge()->implicit_deps_ == 1);
  CHECK(a_o->in_edge()->order_only_deps_ == 1);

  // Modify manifest -> snapshot must invalidate cleanly!
  WriteTextFile(mf, "rule cc\n  command = echo changed\n");
  State s3;
  CHECK(!shuriken::TryLoadGraphSnapshot(snap.string(), &s3, &disk, nullptr, &err));
  ++g_passed;
}

void TestSchedulerAndFanOut() {
  shuriken::SystemMemoryInfo tight{ 16ULL * 1024 * 1024 * 1024, 512ULL * 1024 * 1024, true };
  CHECK(shuriken::ApplyMemoryPressureCap(8, 0, 2048ULL * 1024 * 1024, &tight) == 1);
  CHECK(shuriken::ApplyMemoryPressureCap(8, 2, 2048ULL * 1024 * 1024, &tight) == 0);
  CHECK(shuriken::ApplyMemoryPressureCap(8, 2, 0, &tight) == 8);
  CHECK(shuriken::AdaptiveThreadCount(10, 64, 64) == 1);

  Edge a, b, d1, d2, d3;
  Node na("out_a", 0), nb("out_b", 0);
  na.AddOutEdge(&d1);
  nb.AddOutEdge(&d1); nb.AddOutEdge(&d2); nb.AddOutEdge(&d3);
  a.outputs_.push_back(&na);
  b.outputs_.push_back(&nb);
  a.set_critical_path_weight(100);
  b.set_critical_path_weight(100);
  EdgePriorityLess cmp;
  CHECK(cmp(&a, &b) == true && cmp(&b, &a) == false);
  CHECK(shuriken::IsIgnoredWatchPath(".shuriken_graph") == true);
  CHECK(shuriken::IsIgnoredWatchPath("src/main.cc") == false);
  ++g_passed;
}

void TestAnalyticsAuditAndTracer() {
  TempDir tmp("logs");
  State state;
  ManifestParser parser(&state, nullptr);
  std::string err;
  CHECK(parser.ParseTest(
      "rule gen\n  command = gen $out\n"
      "rule cc\n  command = cc $in -o $out\n"
      "build gen.h: gen\n"
      "build a.o: cc a.cc | gen.h\n"
      "build b.o: cc b.cc | gen.h\n"
      "build c.o: cc c.cc | gen.h\n"
      "build d.o: cc d.cc | gen.h\n",
      &err));

  // Audit should detect gen.h as fan-out=4 missing restat=1, chain=2, ceiling=2.5x
  auto audit = shuriken::AuditBuildGraph(state, 10);
  CHECK(audit.command_edges == 5);
  CHECK(audit.longest_chain_edges == 2);
  CHECK(audit.missing_restat_candidates.size() == 1);
  CHECK(audit.missing_restat_candidates[0].node_path == "gen.h");
  CHECK(audit.missing_restat_candidates[0].fan_out == 4);

  fs::path blog_path = tmp.path / ".ninja_log";
  WriteTextFile(blog_path,
      "# ninja log v7\n"
      "0\t50\t999999\tgen.h\t1111111111111111\n"
      "50\t150\t999999\ta.o\t2222222222222222\n"
      "50\t250\t999999\tb.o\t3333333333333333\n");
  BuildLog log;
  CHECK(log.Load(blog_path.string(), &err) == LOAD_SUCCESS);
  auto report = shuriken::AnalyzeBuild(log, state, 5);
  CHECK(report.total_entries == 3);
  CHECK(report.rule_stats.size() == 2);
  CHECK(report.rule_stats[0].rule_name == "cc");
  CHECK(report.rule_stats[0].count == 2);

  fs::path trace_path = tmp.path / "trace.json";
  shuriken::BuildTracer tracer(trace_path.string());
  tracer.RecordPhase("shuriken:pre-stat", 0, 12);
  CHECK(tracer.Flush(&err));
  std::string json = ReadTextFile(trace_path);
  CHECK(json.find("shuriken:pre-stat") != std::string::npos);
  ++g_passed;
}

void TestMatchLenParallelPoolAndLzr2() {
  // 1. Cross-ISA MatchLen parity across all offsets and tail lengths
  std::vector<uint8_t> a(512), b(512);
  for (size_t i = 0; i < a.size(); ++i) {
    a[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFF);
    b[i] = a[i];
  }
  CHECK(shuriken::simd::MatchLen(a.data(), b.data(), a.size()) == a.size());
  for (size_t pos : {size_t{0}, size_t{1}, size_t{7}, size_t{15}, size_t{16},
                     size_t{31}, size_t{32}, size_t{63}, size_t{64}, size_t{199}, size_t{511}}) {
    b[pos] ^= 0x55;
    size_t got = shuriken::simd::MatchLen(a.data(), b.data(), a.size());
    size_t ref = shuriken::simd::MatchLenScalar(a.data(), b.data(), a.size());
    CHECK(got == pos);
    CHECK(got == ref);
    b[pos] ^= 0x55;
  }

  // 2. Zero-spawn persistent ParallelFor + reentrancy safety
  constexpr size_t kN = 128;
  std::vector<size_t> out(kN, 0);
  shuriken::ParallelFor(kN, [&](size_t i) {
    size_t acc = 0;
    shuriken::ParallelFor(4, [&](size_t j) { acc += i * 4 + j; });
    out[i] = acc;
  });
  for (size_t i = 0; i < kN; ++i) {
    CHECK(out[i] == i * 16 + 6);
  }

  // 3. Parallel multi-block LZR2 roundtrip + truncation/corruption safety (1.5 MiB)
  std::string big;
  big.reserve(1536 * 1024);
  for (int i = 0; big.size() < 1536 * 1024; ++i) {
    big += "build obj/mod_" + std::to_string(i % 48) + "/file_" +
           std::to_string(i % 512) + ".o: cxx src/mod_" +
           std::to_string(i % 48) + "/file_" + std::to_string(i % 512) + ".cc\n";
  }
  std::string comp, decomp;
  CHECK(shuriken::lz::Compress(big.data(), big.size(), &comp));
  CHECK(shuriken::lz::IsCompressed(comp.data(), comp.size()));
  CHECK(comp.size() >= 4 && std::memcmp(comp.data(), "LZR2", 4) == 0);
  CHECK(shuriken::lz::Decompress(comp.data(), comp.size(), &decomp));
  CHECK(decomp == big);

  // Truncated / mutated LZR2 must fail cleanly without crashing
  std::string bad;
  CHECK(!shuriken::lz::Decompress(comp.data(), comp.size() / 2, &bad));
  std::string flipped = comp;
  flipped[flipped.size() - 1] ^= 0xFF;
  (void)shuriken::lz::Decompress(flipped.data(), flipped.size(), &bad);
  ++g_passed;
}

}  // namespace

int main() {
  printf("Shuriken Unit Test Suite (Active SIMD: %s)\n",
         shuriken::simd::ActiveIsaName());

  TestSimdCrossIsaParity();
  TestCanonicalizePathFastPath();
  TestParallelStatBatch();
  TestRansCodec();
  TestLzCodec();
  TestContentDigestLogAndPreHash();
  TestLocalActionCacheCompressedAndHardlink();
  TestBinaryGraphSnapshotRoundtrip();
  TestSchedulerAndFanOut();
  TestAnalyticsAuditAndTracer();
  TestMatchLenParallelPoolAndLzr2();

  printf("Results: %d passed, %d failed\n", g_passed, g_failed);
  return g_failed == 0 ? 0 : 1;
}
