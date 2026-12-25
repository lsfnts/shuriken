// Shuriken: Beyond-SOTA Content-Addressable Digest Log (.shuriken_digest)
// and Local Content-Addressable Action Cache (--cache-dir).

#ifndef SHURIKEN_CAS_H_
#define SHURIKEN_CAS_H_

#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "shuriken_simd.h"
#include "third_party/emhash/hash_table8.hpp"
#include "timestamp.h"

struct DiskInterface;
struct Edge;
struct Node;

namespace shuriken {

/// Persistent content-digest table (.shuriken_digest) mapping file path ->
/// (mtime, file_size, 128-bit content hash).
///
/// Enables:
/// 1) Zero-I/O fast path when (mtime, size) is unchanged.
/// 2) Content-hash early cutoff: when a file is touched or regenerated with
///    identical bytes (mtime changed, content hash unchanged), downstream
///    rebuilds are skipped automatically.
class ContentDigestLog {
 public:
  struct Entry {
    TimeStamp mtime = 0;
    uint64_t size = 0;
    simd::Digest128 digest;
  };

  ContentDigestLog() = default;
  ~ContentDigestLog() = default;

  bool Load(const std::string& path, std::string* err);
  bool Save(const std::string& path, std::string* err) const;

  /// Compute or retrieve cached content digest for a file.
  /// If `had_previous` is non-null, sets it to true if an entry existed before.
  /// If `content_changed` is non-null, sets it to true iff no prior digest
  /// existed or the new content digest differs from the previously recorded one.
  bool GetOrComputeDigest(const std::string& path, TimeStamp mtime,
                          simd::Digest128* out_digest,
                          bool* content_changed = nullptr,
                          std::string* err = nullptr);

  /// Lookup previously recorded digest without touching disk.
  bool LookupPrevious(const std::string& path, Entry* out) const;

  /// Update or insert a digest entry explicitly (e.g. after CAS restore).
  void RecordDigest(const std::string& path, TimeStamp mtime, uint64_t size,
                    simd::Digest128 digest);

  /// Parallel batch pre-hashing of (path, mtime) pairs using AdaptiveThreadCount.
  /// Populates the digest table for any files not already cached at the same mtime.
  /// Returns number of files newly hashed.
  size_t PreHashFiles(const std::vector<std::pair<std::string, TimeStamp>>& files);

  size_t size() const;
  bool dirty() const { return dirty_; }

  /// Utility: hash an arbitrary file on disk using SIMD ContentHash128.
  static bool HashFile(const std::string& path, simd::Digest128* out_digest,
                       uint64_t* out_size, std::string* err);

 private:
  mutable std::shared_mutex mu_;
  emhash8::HashMap<std::string, Entry> entries_;
  bool dirty_ = false;
};

/// Build-graph-native, language-agnostic Local Content-Addressable Action Cache.
///
/// Layout under <cache_dir>:
///   blobs/<hh>/<32-hex-digest>     (immutable content-addressed output files)
///   actions/<hh>/<32-hex-key>.sact (action metadata: outputs + blob digests + deps)
///
/// Thread-safe and atomic (writes to temp file then renames).
class LocalActionCache {
 public:
  struct Stats {
    uint64_t session_hits = 0;
    uint64_t session_misses = 0;
    uint64_t session_stores = 0;
    uint64_t session_bytes_restored = 0;
    uint64_t session_time_saved_ms = 0;
    uint64_t session_compressed_bytes_saved = 0;

    uint64_t disk_action_count = 0;
    uint64_t disk_blob_count = 0;
    uint64_t disk_total_bytes = 0;
  };

  LocalActionCache(std::string cache_dir, bool read_only = false,
                   bool compress_blobs = false, bool allow_hardlink = false);

  bool enabled() const { return !cache_dir_.empty(); }
  bool read_only() const { return read_only_; }
  bool compress_blobs() const { return compress_blobs_; }
  bool allow_hardlink() const { return allow_hardlink_; }
  const std::string& cache_dir() const { return cache_dir_; }

  /// Returns true if an edge is eligible for CAS caching
  /// (non-phony, non-console, non-generator, non-empty outputs).
  static bool IsEdgeCacheable(const Edge* edge);

  /// Compute deterministic 128-bit action key from command hash, sorted input
  /// content digests, and sorted output paths.
  bool ComputeActionKey(const Edge* edge, uint64_t command_hash,
                        ContentDigestLog* digest_log,
                        const DiskInterface* disk,
                        simd::Digest128* out_key,
                        std::string* err);

  /// Try to restore all outputs (and recorded deps paths) for `edge` from CAS.
  /// Returns true on cache HIT (outputs materialized on disk), false on MISS.
  bool LookupAndRestore(const Edge* edge, const simd::Digest128& action_key,
                        DiskInterface* disk,
                        ContentDigestLog* digest_log,
                        std::vector<std::string>* restored_deps,
                        int64_t* saved_elapsed_ms,
                        std::string* err);

  /// Store all outputs (and optional deps paths + elapsed_ms) into CAS.
  bool Store(const Edge* edge, const simd::Digest128& action_key,
             const std::vector<std::string>& dep_paths,
             int64_t elapsed_ms,
             ContentDigestLog* digest_log,
             std::string* err);

  /// Inspect on-disk cache statistics.
  Stats InspectDiskStats() const;
  Stats SessionStats() const;

  /// Evict least-recently-modified blobs/actions until total disk usage <= max_bytes.
  bool GarbageCollect(uint64_t max_bytes, uint64_t* evicted_files,
                      uint64_t* freed_bytes, std::string* err) const;

  /// Remove all entries from the cache directory.
  bool Clear(uint64_t* removed_files, std::string* err) const;

 private:
  std::string BlobPath(const simd::Digest128& digest) const;
  std::string ActionPath(const simd::Digest128& key) const;

  static bool CopyOrHardlinkFile(const std::string& src, const std::string& dst,
                                 bool allow_hardlink, std::string* err);
  static bool AtomicWriteFile(const std::string& dst, const void* data,
                              size_t len, std::string* err);

  std::string cache_dir_;
  bool read_only_ = false;
  bool compress_blobs_ = false;
  bool allow_hardlink_ = false;
  mutable std::mutex stats_mu_;
  Stats stats_;
};

}  // namespace shuriken

#endif  // SHURIKEN_CAS_H_
