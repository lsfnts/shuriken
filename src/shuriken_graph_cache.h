// Shuriken: Binary Manifest Graph Snapshot Cache (.shuriken_graph).
// Serializes the parsed Ninja State (pools, BindingEnv hierarchy, rules,
// nodes, edges, defaults) plus manifest file (mtime, size) dependencies and
// a 128-bit SIMD integrity checksum. When no .ninja file has changed, loads
// the entire graph in a single linear pass — bypassing ManifestParser + Lexer.

#ifndef SHURIKEN_GRAPH_CACHE_H_
#define SHURIKEN_GRAPH_CACHE_H_

#include <string>
#include <vector>

struct DiskInterface;
struct State;

namespace shuriken {

/// Save a parsed State and its source manifest paths into a binary snapshot.
bool SaveGraphSnapshot(const std::string& snapshot_path,
                       const State& state,
                       const std::vector<std::string>& manifest_files,
                       const DiskInterface* disk,
                       std::string* err);

/// Attempt to load a State directly from a binary snapshot.
/// Validates that every source manifest file's (mtime, size) matches and that
/// the 128-bit SIMD integrity checksum matches.
/// Returns true on cache HIT (state populated); returns false on MISS or
/// invalidation (caller should fall back to ManifestParser).
/// If `root_manifest` is not empty, only a snapshot of that manifest is a HIT.
bool TryLoadGraphSnapshot(const std::string& snapshot_path,
                          State* state,
                          DiskInterface* disk,
                          std::vector<std::string>* out_manifest_files,
                          std::string* err,
                          const std::string& root_manifest = std::string());

}  // namespace shuriken

#endif  // SHURIKEN_GRAPH_CACHE_H_
