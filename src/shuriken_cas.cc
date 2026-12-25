// Shuriken: Beyond-SOTA Content-Addressable Digest Log (.shuriken_digest)
// and Local Content-Addressable Action Cache implementation.

#include "shuriken_cas.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "disk_interface.h"
#include "graph.h"
#include "metrics.h"
#include "shuriken_rans.h"
#include "shuriken_scheduler.h"
#include "state.h"

namespace fs = std::filesystem;

namespace shuriken {

namespace {

constexpr char kDigestMagic[8] = {'S', 'H', 'U', 'R', 'D', 'G', '0', '2'};
constexpr char kActionMagic[8] = {'S', 'H', 'U', 'R', 'A', 'C', '0', '2'};

// Subdirectories of the cache directory that belong to the cache.
constexpr const char* kCacheSubdirs[] = {"actions", "blobs"};

// Prefixes of the ContentDigestLog keys holding edge input signatures. They
// start with a control character so that they cannot clash with file paths.
constexpr char kManifestSignature[] = "\x01manifest:";
constexpr char kAllInputsSignature[] = "\x01" "all:";

template <typename T>
void AppendPod(std::string& buf, const T& val) {
  const char* raw = reinterpret_cast<const char*>(&val);
  buf.append(raw, sizeof(T));
}

template <typename T>
bool ReadPod(const char*& p, const char* end, T* out) {
  if (static_cast<size_t>(end - p) < sizeof(T))
    return false;
  std::memcpy(out, p, sizeof(T));
  p += sizeof(T);
  return true;
}

void AppendString(std::string& buf, const std::string& s) {
  uint32_t len = static_cast<uint32_t>(s.size());
  AppendPod(buf, len);
  buf.append(s.data(), s.size());
}

bool ReadString(const char*& p, const char* end, std::string* out) {
  uint32_t len = 0;
  if (!ReadPod(p, end, &len))
    return false;
  if (static_cast<size_t>(end - p) < len)
    return false;
  out->assign(p, len);
  p += len;
  return true;
}

std::string MakeTempSibling(const std::string& dst) {
#ifdef _WIN32
  uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId());
  uint64_t tid = static_cast<uint64_t>(GetCurrentThreadId());
#else
  uint64_t pid = static_cast<uint64_t>(getpid());
  uint64_t tid = 0;
#endif
  static std::atomic<uint64_t> counter{0};
  uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
  return dst + ".tmp." + std::to_string(pid) + "." + std::to_string(tid) + "." +
         std::to_string(seq);
}

bool EnsureParentDirs(const std::string& file_path, std::string* err) {
  std::error_code ec;
  fs::path parent = fs::path(file_path).parent_path();
  if (!parent.empty()) {
    fs::create_directories(parent, ec);
    if (ec) {
      if (err)
        *err = "create_directories(" + parent.string() + "): " + ec.message();
      return false;
    }
  }
  return true;
}

// Give `path` a current mtime. The time is taken from a freshly written file
// because the system clock may be ahead of the one the filesystem uses.
void TouchFile(const std::string& path) {
  std::string tmp = MakeTempSibling(path);
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f)
    return;
  std::fputc('.', f);
  std::fclose(f);
  std::error_code ec;
  fs::file_time_type now = fs::last_write_time(tmp, ec);
  if (!ec)
    fs::last_write_time(path, now, ec);
  fs::remove(tmp, ec);
}

// Digest identifying the contents of `inputs` together with the exact version
// of `outputs`. Fails if an input cannot be read.
bool ComputeSignature(ContentDigestLog* log,
                      std::vector<ContentDigestLog::FileState> inputs,
                      const std::vector<ContentDigestLog::FileState>& outputs,
                      simd::Digest128* out) {
  std::sort(inputs.begin(), inputs.end(),
            [](const auto& a, const auto& b) { return a.path < b.path; });
  std::string material;
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (i > 0 && inputs[i].path == inputs[i - 1].path)
      continue;
    simd::Digest128 digest;
    if (!log->GetOrComputeDigest(inputs[i].path, inputs[i].mtime, &digest))
      return false;
    AppendString(material, inputs[i].path);
    AppendPod(material, digest.lo);
    AppendPod(material, digest.hi);
  }
  for (const auto& output : outputs) {
    AppendString(material, output.path);
    AppendPod(material, output.mtime);
  }
  *out = simd::ContentHash128(material.data(), material.size());
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// ContentDigestLog
// ---------------------------------------------------------------------------

void ContentDigestLog::RecordEdgeInputs(
    const std::vector<FileState>& outputs,
    const std::vector<FileState>* manifest_inputs,
    const std::vector<FileState>* all_inputs) {
  if (outputs.empty())
    return;
  auto record = [&](const char* prefix, const std::vector<FileState>* inputs) {
    const std::string key = prefix + outputs[0].path;
    simd::Digest128 signature;
    if (inputs && ComputeSignature(this, *inputs, outputs, &signature)) {
      RecordDigest(key, 0, 0, signature);
    } else {
      std::unique_lock<std::shared_mutex> lock(mu_);
      if (entries_.erase(key))
        dirty_ = true;
    }
  };
  record(kManifestSignature, manifest_inputs);
  record(kAllInputsSignature, all_inputs);
}

bool ContentDigestLog::EdgeInputsMatch(const std::vector<FileState>& outputs,
                                       const std::vector<FileState>& inputs) {
  if (outputs.empty())
    return false;
  Entry manifest, all;
  const bool has_manifest =
      LookupPrevious(kManifestSignature + outputs[0].path, &manifest);
  const bool has_all =
      LookupPrevious(kAllInputsSignature + outputs[0].path, &all);
  if (!has_manifest && !has_all)
    return false;
  simd::Digest128 current;
  if (!ComputeSignature(this, inputs, outputs, &current))
    return false;
  return (has_manifest && manifest.digest == current) ||
         (has_all && all.digest == current);
}

bool ContentDigestLog::HashFile(const std::string& path,
                                simd::Digest128* out_digest,
                                uint64_t* out_size,
                                std::string* err) {
  // POSIX allows opening a directory, but reports a nonsensical size for it.
  std::error_code type_ec;
  FILE* f = fs::is_regular_file(path, type_ec) ? std::fopen(path.c_str(), "rb")
                                               : nullptr;
  if (!f) {
    if (err)
      *err = "fopen(" + path + ") failed";
    return false;
  }

  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  if (sz < 0) {
    std::fclose(f);
    if (err)
      *err = "ftell(" + path + ") failed";
    return false;
  }
  std::fseek(f, 0, SEEK_SET);

  const uint64_t file_size = static_cast<uint64_t>(sz);
  if (out_size)
    *out_size = file_size;

  if (file_size == 0) {
    std::fclose(f);
    *out_digest = simd::ContentHash128("", 0);
    return true;
  }

  // Single-pass read for files <= 16 MB; streaming chunked fold for larger files.
  constexpr uint64_t kSingleReadLimit = 16ULL * 1024ULL * 1024ULL;
  if (file_size <= kSingleReadLimit) {
    std::string buf(static_cast<size_t>(file_size), '\0');
    size_t nread = std::fread(buf.data(), 1, buf.size(), f);
    std::fclose(f);
    if (nread != buf.size()) {
      if (err)
        *err = "fread(" + path + ") short read";
      return false;
    }
    *out_digest = simd::ContentHash128(buf.data(), buf.size());
    return true;
  }

  // Streaming chunked digest for very large artifacts (>16 MB).
  std::vector<char> chunk(1024 * 1024);
  simd::Digest128 rolling{0, file_size};
  uint64_t remaining = file_size;
  while (remaining > 0) {
    size_t to_read = static_cast<size_t>(
        std::min<uint64_t>(remaining, chunk.size()));
    size_t nread = std::fread(chunk.data(), 1, to_read, f);
    if (nread == 0) {
      std::fclose(f);
      if (err)
        *err = "fread(" + path + ") short read";
      return false;
    }
    simd::Digest128 h = simd::ContentHash128(chunk.data(), nread, rolling.lo);
    rolling.lo ^= h.lo + 0x9e3779b97f4a7c15ULL + (rolling.hi << 6) + (rolling.hi >> 2);
    rolling.hi ^= h.hi + 0x517cc1b727220a95ULL + (rolling.lo << 6) + (rolling.lo >> 2);
    remaining -= nread;
  }
  std::fclose(f);
  *out_digest = rolling;
  return true;
}

bool ContentDigestLog::Load(const std::string& path, std::string* err) {
  METRIC_RECORD(".shuriken_digest load");
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    return true;  // Missing log is normal on first build.
  }
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (sz < static_cast<long>(sizeof(kDigestMagic) + sizeof(uint32_t))) {
    std::fclose(f);
    return true;
  }
  std::string buf(static_cast<size_t>(sz), '\0');
  if (std::fread(buf.data(), 1, buf.size(), f) != buf.size()) {
    std::fclose(f);
    if (err)
      *err = "failed reading " + path;
    return false;
  }
  std::fclose(f);

  if (std::memcmp(buf.data(), kDigestMagic, sizeof(kDigestMagic)) != 0) {
    return true;  // Incompatible or corrupt: start fresh gracefully.
  }

  const char* p = buf.data() + sizeof(kDigestMagic);
  const char* end = buf.data() + buf.size();
  uint32_t count = 0;
  if (!ReadPod(p, end, &count))
    return true;

  std::unique_lock<std::shared_mutex> lock(mu_);
  entries_.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    std::string key;
    Entry e;
    if (!ReadString(p, end, &key) ||
        !ReadPod(p, end, &e.mtime) ||
        !ReadPod(p, end, &e.size) ||
        !ReadPod(p, end, &e.digest.lo) ||
        !ReadPod(p, end, &e.digest.hi)) {
      break;  // Truncated tail: keep all valid entries read so far.
    }
    entries_.insert_or_assign(std::move(key), std::move(e));
  }
  dirty_ = false;
  return true;
}

bool ContentDigestLog::Save(const std::string& path, std::string* err) const {
  std::shared_lock<std::shared_mutex> lock(mu_);
  if (!dirty_)
    return true;

  std::string buf;
  buf.reserve(sizeof(kDigestMagic) + sizeof(uint32_t) + entries_.size() * 64);
  buf.append(kDigestMagic, sizeof(kDigestMagic));
  uint32_t count = static_cast<uint32_t>(entries_.size());
  AppendPod(buf, count);
  for (const auto& kv : entries_) {
    AppendString(buf, kv.first);
    AppendPod(buf, kv.second.mtime);
    AppendPod(buf, kv.second.size);
    AppendPod(buf, kv.second.digest.lo);
    AppendPod(buf, kv.second.digest.hi);
  }
  lock.unlock();

  if (!EnsureParentDirs(path, err))
    return false;

  std::string tmp = MakeTempSibling(path);
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) {
    if (err)
      *err = "cannot open " + tmp + " for writing";
    return false;
  }
  bool ok = std::fwrite(buf.data(), 1, buf.size(), f) == buf.size();
  std::fclose(f);
  if (!ok) {
    std::error_code ec;
    fs::remove(tmp, ec);
    if (err)
      *err = "failed writing " + tmp;
    return false;
  }

  std::error_code ec;
  fs::rename(tmp, path, ec);
  if (ec) {
    // Windows rename over existing file can fail in some environments; replace cleanly.
    fs::remove(path, ec);
    ec.clear();
    fs::rename(tmp, path, ec);
    if (ec) {
      fs::remove(tmp, ec);
      if (err)
        *err = "rename(" + tmp + " -> " + path + "): " + ec.message();
      return false;
    }
  }
  return true;
}

bool ContentDigestLog::LookupPrevious(const std::string& path,
                                      Entry* out) const {
  std::shared_lock<std::shared_mutex> lock(mu_);
  auto it = entries_.find(path);
  if (it == entries_.end())
    return false;
  if (out)
    *out = it->second;
  return true;
}

void ContentDigestLog::RecordDigest(const std::string& path, TimeStamp mtime,
                                    uint64_t size, simd::Digest128 digest) {
  std::unique_lock<std::shared_mutex> lock(mu_);
  entries_.insert_or_assign(path, Entry{mtime, size, digest});
  dirty_ = true;
}

size_t ContentDigestLog::size() const {
  std::shared_lock<std::shared_mutex> lock(mu_);
  return entries_.size();
}

bool ContentDigestLog::GetOrComputeDigest(const std::string& path,
                                          TimeStamp mtime,
                                          simd::Digest128* out_digest,
                                          bool* content_changed,
                                          std::string* err) {
  Entry prev;
  bool had_prev = false;
  {
    std::shared_lock<std::shared_mutex> lock(mu_);
    auto it = entries_.find(path);
    if (it != entries_.end()) {
      prev = it->second;
      had_prev = true;
    }
  }

  // Fast path: like the rest of Ninja, trust that a file with an unchanged mtime
  // is unchanged. This is called for every header of every edge, so it must not
  // touch the disk.
  if (had_prev && mtime > 0 && prev.mtime == mtime) {
    *out_digest = prev.digest;
    if (content_changed)
      *content_changed = false;
    return true;
  }

  // Slow path: hash file contents with SIMD ContentHash128.
  simd::Digest128 fresh;
  uint64_t fresh_size = 0;
  if (!HashFile(path, &fresh, &fresh_size, err))
    return false;

  const bool changed = !had_prev || (fresh != prev.digest);
  *out_digest = fresh;
  if (content_changed)
    *content_changed = changed;

  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    entries_.insert_or_assign(path, Entry{mtime, fresh_size, fresh});
    dirty_ = true;
  }
  return true;
}

size_t ContentDigestLog::PreHashFiles(
    const std::vector<std::pair<std::string, TimeStamp>>& files) {
  if (files.empty())
    return 0;
  METRIC_RECORD("shuriken:pre-hash");

  // Filter to files whose (path, mtime) is not already cached.
  std::vector<std::pair<std::string, TimeStamp>> todo;
  todo.reserve(files.size());
  {
    std::shared_lock<std::shared_mutex> lock(mu_);
    for (const auto& fm : files) {
      if (fm.second <= 0)
        continue;
      auto it = entries_.find(fm.first);
      if (it != entries_.end() && it->second.mtime == fm.second)
        continue;
      todo.push_back(fm);
    }
  }
  if (todo.empty())
    return 0;

  struct HashOut {
    bool ok = false;
    uint64_t size = 0;
    simd::Digest128 digest;
  };
  std::vector<HashOut> results(todo.size());

  const size_t nthreads = AdaptiveThreadCount(todo.size(), 16, 16);
  if (nthreads <= 1) {
    for (size_t i = 0; i < todo.size(); ++i) {
      results[i].ok =
          HashFile(todo[i].first, &results[i].digest, &results[i].size, nullptr);
    }
  } else {
    std::atomic<size_t> next_idx{0};
    std::vector<std::thread> workers;
    workers.reserve(nthreads);
    for (size_t t = 0; t < nthreads; ++t) {
      workers.emplace_back([&]() {
        for (;;) {
          size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
          if (idx >= todo.size())
            break;
          results[idx].ok = HashFile(todo[idx].first, &results[idx].digest,
                                     &results[idx].size, nullptr);
        }
      });
    }
    for (auto& w : workers)
      w.join();
  }

  size_t hashed = 0;
  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    for (size_t i = 0; i < todo.size(); ++i) {
      if (results[i].ok) {
        entries_[todo[i].first] =
            Entry{todo[i].second, results[i].size, results[i].digest};
        ++hashed;
      }
    }
    if (hashed > 0)
      dirty_ = true;
  }
  return hashed;
}

// ---------------------------------------------------------------------------
// LocalActionCache
// ---------------------------------------------------------------------------

LocalActionCache::LocalActionCache(std::string cache_dir, bool read_only,
                                   bool compress_blobs, bool allow_hardlink)
    : cache_dir_(std::move(cache_dir)),
      read_only_(read_only),
      compress_blobs_(compress_blobs),
      allow_hardlink_(allow_hardlink) {}

bool LocalActionCache::IsEdgeCacheable(const Edge* edge) {
  if (!edge || edge->is_phony() || edge->outputs_.empty())
    return false;
  if (edge->use_console())
    return false;
  if (edge->GetBindingBool("generator"))
    return false;
  if (edge->GetBindingBool("shuriken_nocache"))
    return false;
  // Without `deps`, headers listed in the depfile are unknown when the command
  // finishes, so changes to them could not be noticed.
  if (edge->GetBinding("deps").empty() && !edge->GetUnescapedDepfile().empty())
    return false;
  return true;
}

void LocalActionCache::DetachHardlink(const std::string& path) {
  std::error_code ec;
  if (fs::hard_link_count(path, ec) <= 1 || ec)
    return;
  const fs::file_time_type mtime = fs::last_write_time(path, ec);
  if (ec)
    return;
  const std::string tmp = MakeTempSibling(path);
  fs::copy_file(path, tmp, ec);
  if (!ec)
    fs::last_write_time(tmp, mtime, ec);
  if (!ec)
    fs::rename(tmp, path, ec);
  if (ec)
    fs::remove(tmp, ec);
}

std::string LocalActionCache::BlobPath(const simd::Digest128& digest) const {
  std::string hex = digest.ToHex();
  return cache_dir_ + "/blobs/" + hex.substr(0, 2) + "/" + hex;
}

std::string LocalActionCache::ActionPath(const simd::Digest128& key) const {
  std::string hex = key.ToHex();
  return cache_dir_ + "/actions/" + hex.substr(0, 2) + "/" + hex + ".sact";
}

bool LocalActionCache::AtomicWriteFile(const std::string& dst,
                                       const void* data, size_t len,
                                       std::string* err) {
  if (!EnsureParentDirs(dst, err))
    return false;
  std::string tmp = MakeTempSibling(dst);
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) {
    if (err)
      *err = "cannot create cache temp file " + tmp;
    return false;
  }
  bool ok = (len == 0) || (std::fwrite(data, 1, len, f) == len);
  std::fclose(f);
  if (!ok) {
    std::error_code ec;
    fs::remove(tmp, ec);
    if (err)
      *err = "write failed for " + tmp;
    return false;
  }
  std::error_code ec;
  fs::rename(tmp, dst, ec);
  if (ec) {
    // Another process/thread may have raced to write the same immutable blob.
    if (fs::exists(dst, ec)) {
      fs::remove(tmp, ec);
      return true;
    }
    fs::remove(dst, ec);
    ec.clear();
    fs::rename(tmp, dst, ec);
    if (ec) {
      fs::remove(tmp, ec);
      if (err)
        *err = "rename failed for " + dst + ": " + ec.message();
      return false;
    }
  }
  return true;
}

bool LocalActionCache::CopyOrHardlinkFile(const std::string& src,
                                          const std::string& dst,
                                          bool allow_hardlink,
                                          std::string* err) {
  if (!EnsureParentDirs(dst, err))
    return false;

  // Write to a sibling temp path first so destination is updated atomically.
  std::string tmp = MakeTempSibling(dst);
  std::error_code ec;

  bool materialized = false;
  if (allow_hardlink) {
    fs::create_hard_link(src, tmp, ec);
    if (!ec) {
      materialized = true;
    }
  }
  if (!materialized) {
    ec.clear();
    fs::copy_file(src, tmp, fs::copy_options::overwrite_existing, ec);
    if (ec) {
      if (err)
        *err = "copy_file(" + src + " -> " + dst + "): " + ec.message();
      return false;
    }
  }

  fs::rename(tmp, dst, ec);
  if (ec) {
    fs::remove(dst, ec);
    ec.clear();
    fs::rename(tmp, dst, ec);
    if (ec) {
      fs::remove(tmp, ec);
      if (err)
        *err = "rename(" + tmp + " -> " + dst + "): " + ec.message();
      return false;
    }
  }
  return true;
}

bool LocalActionCache::ComputeActionKey(const Edge* edge,
                                        uint64_t command_hash,
                                        ContentDigestLog* digest_log,
                                        const DiskInterface* disk,
                                        simd::Digest128* out_key,
                                        std::string* err) {
  METRIC_RECORD("CAS ComputeActionKey");
  if (!digest_log)
    digest_log = &own_digests_;
  std::string material;
  material.reserve(1024);
  AppendPod(material, command_hash);

  // Collect explicit + implicit inputs (excluding order-only inputs, which do
  // not affect output content semantics in Ninja). Headers loaded from the deps
  // log are excluded too: they are absent in a fresh build tree, and the key
  // must be the same there.
  const size_t regular_inputs = edge->inputs_.size() - edge->order_only_deps_ -
                                edge->loaded_deps_;
  std::vector<const Node*> sorted_inputs;
  sorted_inputs.reserve(regular_inputs);
  for (size_t i = 0; i < regular_inputs; ++i) {
    sorted_inputs.push_back(edge->inputs_[i]);
  }
  std::sort(sorted_inputs.begin(), sorted_inputs.end(),
            [](const Node* a, const Node* b) { return a->path() < b->path(); });

  for (const Node* n : sorted_inputs) {
    // Node::mtime() is from the initial scan, but this build may have
    // regenerated the input since.
    std::string stat_err;
    TimeStamp mtime = disk ? disk->Stat(n->path(), &stat_err) : n->mtime();
    if (mtime <= 0)
      return false;  // Missing input -> cannot compute valid cache key.

    simd::Digest128 d;
    if (!digest_log->GetOrComputeDigest(n->path(), mtime, &d, nullptr, err))
      return false;
    AppendString(material, n->path());
    AppendPod(material, d.lo);
    AppendPod(material, d.hi);
  }

  // Include sorted output paths so distinct target paths don't collide.
  std::vector<std::string> out_paths;
  out_paths.reserve(edge->outputs_.size());
  for (const Node* o : edge->outputs_)
    out_paths.push_back(o->path());
  std::sort(out_paths.begin(), out_paths.end());
  for (const auto& op : out_paths)
    AppendString(material, op);

  *out_key = simd::ContentHash128(material.data(), material.size(), 0x534855524B454E01ULL);
  return true;
}

bool LocalActionCache::LookupAndRestore(const Edge* edge,
                                        const simd::Digest128& action_key,
                                        DiskInterface* disk,
                                        ContentDigestLog* digest_log,
                                        std::vector<FileState>* restored_deps,
                                        std::string* command_output,
                                        int64_t* saved_elapsed_ms,
                                        std::string* err) {
  METRIC_RECORD("CAS Lookup");
  if (!digest_log)
    digest_log = &own_digests_;
  std::string apath = ActionPath(action_key);
  FILE* f = std::fopen(apath.c_str(), "rb");
  if (!f) {
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_.session_misses;
    return false;
  }

  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (sz < static_cast<long>(sizeof(kActionMagic))) {
    std::fclose(f);
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_.session_misses;
    return false;
  }
  std::string buf(static_cast<size_t>(sz), '\0');
  bool ok = std::fread(buf.data(), 1, buf.size(), f) == buf.size();
  std::fclose(f);
  if (!ok || std::memcmp(buf.data(), kActionMagic, sizeof(kActionMagic)) != 0) {
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_.session_misses;
    return false;
  }

  const char* p = buf.data() + sizeof(kActionMagic);
  const char* end = buf.data() + buf.size();
  int64_t elapsed_ms = 0;
  uint32_t out_count = 0;
  if (!ReadPod(p, end, &elapsed_ms) || !ReadPod(p, end, &out_count) ||
      out_count != edge->outputs_.size()) {
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_.session_misses;
    return false;
  }

  struct CachedOutput {
    std::string path;
    simd::Digest128 digest;
    uint64_t size = 0;
  };
  std::vector<CachedOutput> outputs(out_count);
  for (uint32_t i = 0; i < out_count; ++i) {
    if (!ReadString(p, end, &outputs[i].path) ||
        !ReadPod(p, end, &outputs[i].digest.lo) ||
        !ReadPod(p, end, &outputs[i].digest.hi) ||
        !ReadPod(p, end, &outputs[i].size)) {
      std::lock_guard<std::mutex> lk(stats_mu_);
      ++stats_.session_misses;
      return false;
    }
    // Verify blob exists on disk before restoring anything.
    std::error_code ec;
    if (!fs::exists(BlobPath(outputs[i].digest), ec)) {
      std::lock_guard<std::mutex> lk(stats_mu_);
      ++stats_.session_misses;
      return false;
    }
  }

  std::string cached_output;
  uint32_t dep_count = 0;
  if (!ReadString(p, end, &cached_output) || !ReadPod(p, end, &dep_count)) {
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_.session_misses;
    return false;
  }
  std::vector<FileState> deps;
  for (uint32_t i = 0; i < dep_count; ++i) {
    TimeStamp mtime = 0;
    std::string dp, stat_err;
    simd::Digest128 stored, current;
    bool dep_ok = ReadString(p, end, &dp) && ReadPod(p, end, &stored.lo) &&
                  ReadPod(p, end, &stored.hi);
    // The entry is only valid for the header contents it was built from.
    if (dep_ok) {
      mtime = disk ? disk->Stat(dp, &stat_err) : 0;
      dep_ok = digest_log->GetOrComputeDigest(dp, mtime, &current) &&
               current == stored;
    }
    if (!dep_ok) {
      std::lock_guard<std::mutex> lk(stats_mu_);
      ++stats_.session_misses;
      return false;
    }
    deps.push_back({ std::move(dp), mtime });
  }

  // Materialize all outputs (auto-detecting rANS-compressed SHKR blobs vs raw).
  uint64_t bytes_restored = 0;
  for (const auto& co : outputs) {
    if (disk && !disk->MakeDirs(co.path)) {
      if (err)
        *err = "CAS restore MakeDirs failed for " + co.path;
      return false;
    }
    std::string bpath = BlobPath(co.digest);
    bool is_compressed = false;
    {
      FILE* bf = std::fopen(bpath.c_str(), "rb");
      if (bf) {
        char hdr[4] = {};
        if (std::fread(hdr, 1, 4, bf) == 4 && std::memcmp(hdr, rans::kMagic, 4) == 0)
          is_compressed = true;
        std::fclose(bf);
      }
    }
    if (is_compressed) {
      FILE* bf = std::fopen(bpath.c_str(), "rb");
      if (!bf) return false;
      std::fseek(bf, 0, SEEK_END);
      long bsz = std::ftell(bf);
      std::fseek(bf, 0, SEEK_SET);
      std::string cbuf(static_cast<size_t>(bsz > 0 ? bsz : 0), '\0');
      bool rok = bsz > 0 && std::fread(cbuf.data(), 1, cbuf.size(), bf) == cbuf.size();
      std::fclose(bf);
      std::string raw;
      if (!rok || !rans::DecompressWithHeader(cbuf.data(), cbuf.size(), &raw)) {
        // Remove the damaged blob, or it would never be stored again.
        std::error_code ec;
        fs::remove(bpath, ec);
        std::lock_guard<std::mutex> lk(stats_mu_);
        ++stats_.session_misses;
        return false;
      }
      if (!AtomicWriteFile(co.path, raw.data(), raw.size(), err))
        return false;
    } else {
      if (!CopyOrHardlinkFile(bpath, co.path, allow_hardlink_, err)) {
        return false;
      }
      // Copies and hardlinks carry the blob's old mtime, which would make the
      // output look older than its inputs.
      TouchFile(co.path);
    }

    // Never trust a blob that was damaged or modified through a hardlink.
    simd::Digest128 restored;
    uint64_t restored_size = 0;
    if (!ContentDigestLog::HashFile(co.path, &restored, &restored_size, err) ||
        restored != co.digest || restored_size != co.size) {
      std::error_code ec;
      fs::remove(co.path, ec);
      fs::remove(bpath, ec);
      std::lock_guard<std::mutex> lk(stats_mu_);
      ++stats_.session_misses;
      return false;
    }

    bytes_restored += co.size;
    if (disk) {
      std::string serr;
      TimeStamp new_mtime = disk->Stat(co.path, &serr);
      if (new_mtime > 0)
        digest_log->RecordDigest(co.path, new_mtime, co.size, co.digest);
    }
  }

  if (restored_deps)
    *restored_deps = std::move(deps);
  if (command_output)
    *command_output = std::move(cached_output);
  if (saved_elapsed_ms)
    *saved_elapsed_ms = elapsed_ms;

  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_.session_hits;
    stats_.session_bytes_restored += bytes_restored;
    if (elapsed_ms > 0)
      stats_.session_time_saved_ms += static_cast<uint64_t>(elapsed_ms);
  }
  return true;
}

bool LocalActionCache::Store(const Edge* edge,
                             const simd::Digest128& action_key,
                             const std::vector<FileState>& deps,
                             const std::string& command_output,
                             int64_t elapsed_ms,
                             ContentDigestLog* digest_log,
                             std::string* err) {
  if (read_only_ || cache_dir_.empty())
    return true;
  if (!digest_log)
    digest_log = &own_digests_;

  METRIC_RECORD("CAS Store");
  std::string meta;
  meta.reserve(512);
  meta.append(kActionMagic, sizeof(kActionMagic));
  AppendPod(meta, elapsed_ms);
  uint32_t out_count = static_cast<uint32_t>(edge->outputs_.size());
  AppendPod(meta, out_count);

  for (const Node* o : edge->outputs_) {
    simd::Digest128 d;
    uint64_t sz = 0;
    if (!ContentDigestLog::HashFile(o->path(), &d, &sz, err))
      return false;

    std::string bpath = BlobPath(d);
    std::error_code ec;
    if (!fs::exists(bpath, ec)) {
      bool stored_compressed = false;
      if (compress_blobs_ && sz >= 64 && sz <= (256ULL << 20)) {
        FILE* sf = std::fopen(o->path().c_str(), "rb");
        if (sf) {
          std::string raw(static_cast<size_t>(sz), '\0');
          bool rok = std::fread(raw.data(), 1, raw.size(), sf) == raw.size();
          std::fclose(sf);
          std::string comp;
          if (rok && rans::CompressWithHeader(raw.data(), raw.size(), &comp)) {
            if (!AtomicWriteFile(bpath, comp.data(), comp.size(), err))
              return false;
            stored_compressed = true;
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.session_compressed_bytes_saved += (sz - comp.size());
          }
        }
      }
      if (!stored_compressed) {
        if (!CopyOrHardlinkFile(o->path(), bpath, /*allow_hardlink=*/false, err))
          return false;
      }
    }
    AppendString(meta, o->path());
    AppendPod(meta, d.lo);
    AppendPod(meta, d.hi);
    AppendPod(meta, sz);
  }

  AppendString(meta, command_output);
  uint32_t dep_count = static_cast<uint32_t>(deps.size());
  AppendPod(meta, dep_count);
  for (const auto& dep : deps) {
    simd::Digest128 d;
    if (!digest_log->GetOrComputeDigest(dep.path, dep.mtime, &d, nullptr, err))
      return false;
    AppendString(meta, dep.path);
    AppendPod(meta, d.lo);
    AppendPod(meta, d.hi);
  }

  if (!AtomicWriteFile(ActionPath(action_key), meta.data(), meta.size(), err))
    return false;

  {
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_.session_stores;
  }
  return true;
}

LocalActionCache::Stats LocalActionCache::SessionStats() const {
  std::lock_guard<std::mutex> lk(stats_mu_);
  return stats_;
}

LocalActionCache::Stats LocalActionCache::InspectDiskStats() const {
  Stats s = SessionStats();
  std::error_code ec;
  if (!fs::exists(cache_dir_, ec))
    return s;

  auto scan_dir = [&](const std::string& sub, uint64_t& count) {
    fs::path dir = fs::path(cache_dir_) / sub;
    if (!fs::exists(dir, ec))
      return;
    for (const auto& entry : fs::recursive_directory_iterator(dir, ec)) {
      if (entry.is_regular_file(ec)) {
        ++count;
        s.disk_total_bytes += entry.file_size(ec);
      }
    }
  };
  scan_dir("actions", s.disk_action_count);
  scan_dir("blobs", s.disk_blob_count);
  return s;
}

bool LocalActionCache::GarbageCollect(uint64_t max_bytes,
                                      uint64_t* evicted_files,
                                      uint64_t* freed_bytes,
                                      std::string* err) const {
  if (evicted_files) *evicted_files = 0;
  if (freed_bytes) *freed_bytes = 0;

  std::error_code ec;
  if (!fs::exists(cache_dir_, ec))
    return true;

  struct FileRec {
    fs::path path;
    uint64_t size;
    fs::file_time_type mtime;
  };
  std::vector<FileRec> files;
  uint64_t total = 0;

  for (const char* sub : kCacheSubdirs) {
    for (const auto& entry :
         fs::recursive_directory_iterator(fs::path(cache_dir_) / sub, ec)) {
      if (entry.is_regular_file(ec)) {
        uint64_t sz = entry.file_size(ec);
        auto mt = entry.last_write_time(ec);
        files.push_back(FileRec{entry.path(), sz, mt});
        total += sz;
      }
    }
  }
  if (total <= max_bytes)
    return true;

  // Evict oldest files first (LRU by last_write_time).
  std::sort(files.begin(), files.end(),
            [](const FileRec& a, const FileRec& b) { return a.mtime < b.mtime; });

  for (const auto& f : files) {
    if (total <= max_bytes)
      break;
    ec.clear();
    if (fs::remove(f.path, ec) && !ec) {
      total -= f.size;
      if (evicted_files) ++(*evicted_files);
      if (freed_bytes) *freed_bytes += f.size;
    }
  }
  (void)err;
  return true;
}

bool LocalActionCache::Clear(uint64_t* removed_files, std::string* err) const {
  if (removed_files) *removed_files = 0;
  std::error_code ec;
  if (!fs::exists(cache_dir_, ec))
    return true;
  uint64_t count = 0;
  for (const char* sub : kCacheSubdirs) {
    const fs::path dir = fs::path(cache_dir_) / sub;
    const auto removed = fs::remove_all(dir, ec);
    if (ec) {
      if (err)
        *err = "remove_all(" + dir.string() + "): " + ec.message();
      return false;
    }
    count += removed;
  }
  fs::remove(cache_dir_, ec);  // Only succeeds if nothing else is in there.
  if (removed_files)
    *removed_files = count;
  return true;
}

}  // namespace shuriken
