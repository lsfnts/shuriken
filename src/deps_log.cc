// Copyright 2012 Google Inc. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "deps_log.h"

#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifndef _WIN32
#include <unistd.h>
#elif defined(_MSC_VER) && (_MSC_VER < 1900)
typedef __int32 int32_t;
typedef unsigned __int32 uint32_t;
#endif

#include "graph.h"
#include "metrics.h"
#include "simd_bytes.h"
#include "state.h"
#include "util.h"

using namespace std;

// The version is stored as 4 bytes after the signature and also serves as a
// byte order mark. Signature and version combined are 16 bytes long.
static const char kFileSignature[] = "# shurikendeps\n";
static const char kNinjaFileSignature[] = "# ninjadeps\n";

/// Reads one of the signatures from the start of \a f.
static bool ReadSignature(FILE* f) {
  for (StringPiece signature :
       { StringPiece(kFileSignature), StringPiece(kNinjaFileSignature) }) {
    char buf[sizeof(kFileSignature)];
    rewind(f);
    if (fread(buf, signature.len_, 1, f) == 1 &&
        !memcmp(buf, signature.str_, signature.len_))
      return true;
  }
  return false;
}

static const int32_t kCurrentVersion = 4;

// Record size is currently limited to less than the full 32 bit, due to
// internal buffers having to have this size.
static constexpr size_t kMaxRecordSize = (1 << 19) - 1;

DepsLog::~DepsLog() {
  Close();
}

bool DepsLog::OpenForWrite(const string& path, string* err) {
  if (needs_recompaction_) {
    if (!Recompact(path, err))
      return false;
  }

  assert(!file_);
  file_path_ = path;  // we don't actually open the file right now, but will do
                      // so on the first write attempt
  return true;
}

bool DepsLog::RecordDeps(Node* node, TimeStamp mtime,
                         const vector<Node*>& nodes) {
  return RecordDeps(node, mtime, static_cast<int>(nodes.size()), nodes.data());
}

bool DepsLog::RecordDeps(Node* node, TimeStamp mtime, int node_count,
                         Node* const* nodes) {
  // Track whether there's any new data to be recorded.
  bool made_change = false;

  // Assign ids to all nodes that are missing one.
  if (node->id() < 0) {
    if (!RecordId(node))
      return false;
    made_change = true;
  }
  for (int i = 0; i < node_count; ++i) {
    if (nodes[i]->id() < 0) {
      if (!RecordId(nodes[i]))
        return false;
      made_change = true;
    }
  }

  // See if the new data is different than the existing data, if any.
  if (!made_change) {
    Deps* deps = GetDeps(node);
    if (!deps ||
        deps->mtime != mtime ||
        deps->node_count != node_count) {
      made_change = true;
    } else {
      for (int i = 0; i < node_count; ++i) {
        if (deps->nodes[i] != nodes[i]) {
          made_change = true;
          break;
        }
      }
    }
  }

  // Don't write anything if there's no new info.
  if (!made_change)
    return true;

  // Update on-disk representation.
  unsigned size = 4 * (1 + 2 + node_count);
  if (size > kMaxRecordSize) {
    errno = ERANGE;
    return false;
  }

  if (!OpenForWriteIfNeeded()) {
    return false;
  }
  size |= 0x80000000;  // Deps record: set high bit.
  if (fwrite(&size, 4, 1, file_) < 1)
    return false;
  int id = node->id();
  if (fwrite(&id, 4, 1, file_) < 1)
    return false;
  uint32_t mtime_part = static_cast<uint32_t>(mtime & 0xffffffff);
  if (fwrite(&mtime_part, 4, 1, file_) < 1)
    return false;
  mtime_part = static_cast<uint32_t>((mtime >> 32) & 0xffffffff);
  if (fwrite(&mtime_part, 4, 1, file_) < 1)
    return false;
  for (int i = 0; i < node_count; ++i) {
    id = nodes[i]->id();
    if (fwrite(&id, 4, 1, file_) < 1)
      return false;
  }
  if (fflush(file_) != 0)
    return false;

  // Update in-memory representation.
  node_lists_.emplace_back(new Node*[node_count]);
  std::copy(nodes, nodes + node_count, node_lists_.back().get());
  UpdateDeps(node->id(),
             new Deps(mtime, node_count, node_lists_.back().get()));

  return true;
}

void DepsLog::Close() {
  OpenForWriteIfNeeded();  // create the file even if nothing has been recorded
  if (file_)
    fclose(file_);
  file_ = NULL;
}

LoadStatus DepsLog::Load(const string& path, State* state, string* err) {
  METRIC_RECORD(".shuriken_deps load");
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) {
    if (errno == ENOENT)
      return LOAD_NOT_FOUND;
    *err = strerror(errno);
    return LOAD_ERROR;
  }
  setvbuf(f, NULL, _IOFBF, 1 << 20);

  bool valid_header = ReadSignature(f);

  int32_t version = 0;
  bool valid_version = valid_header && fread(&version, 4, 1, f) == 1 &&
                       version == kCurrentVersion;

  if (!valid_header || !valid_version) {
    if (version == 1)
      *err = "deps log version change; rebuilding";
    else
      *err = "bad deps log signature or version; starting over";
    fclose(f);
    platformAwareUnlink(path.c_str());
    return LOAD_SUCCESS;
  }

  // Read all records in one pass instead of issuing two fread() calls for each
  // (100k+ on large graphs). They start at a multiple of 4 bytes in this buffer,
  // unlike in the file, where that depends on the signature.
  const long records_start = ftell(f);
  long file_len = -1;
  if (records_start >= 0 && fseek(f, 0, SEEK_END) == 0)
    file_len = ftell(f);
  if (file_len < records_start || fseek(f, records_start, SEEK_SET) != 0) {
    *err = strerror(errno);
    fclose(f);
    return LOAD_ERROR;
  }
  const size_t total_len = static_cast<size_t>(file_len - records_start);
  std::unique_ptr<uint32_t[]> records(new uint32_t[total_len / 4 + 1]);
  const char* base = reinterpret_cast<const char*>(records.get());
  if (total_len > 0 && fread(records.get(), 1, total_len, f) != total_len) {
    *err = ferror(f) ? strerror(errno) : "deps log changed while reading it";
    fclose(f);
    return LOAD_ERROR;
  }

  size_t pos = 0;
  long offset = records_start;
  // Every dependency takes 4 bytes in the file, so this has room for them all.
  // The memory is only touched as far as it's used.
  node_lists_.emplace_back(new Node*[total_len / 4]);
  Node** next_nodes = node_lists_.back().get();
  bool read_failed = false;
  int unique_dep_record_count = 0;
  int total_dep_record_count = 0;
  while (pos < total_len) {
    // A partially written size field at the end of the file is treated as EOF.
    if (total_len - pos < sizeof(unsigned))
      break;
    unsigned size = 0;
    memcpy(&size, base + pos, sizeof(size));
    pos += sizeof(size);

    bool is_deps = (size >> 31) != 0;
    size = size & 0x7FFFFFFF;

    if (size > kMaxRecordSize || total_len - pos < size) {
      read_failed = true;
      break;
    }
    const char* rec = base + pos;
    pos += size;

    if (is_deps) {
      if ((size % 4) != 0 || size < 4 * 3) {
        read_failed = true;
        break;
      }
      int out_id = 0;
      unsigned int mtime_lo = 0, mtime_hi = 0;
      memcpy(&out_id, rec, 4);
      memcpy(&mtime_lo, rec + 4, 4);
      memcpy(&mtime_hi, rec + 8, 4);
      if (out_id < 0 || out_id >= (int)nodes_.size() || !nodes_[out_id]) {
        read_failed = true;
        break;
      }
      TimeStamp mtime = (TimeStamp)(((uint64_t)mtime_hi << 32) | (uint64_t)mtime_lo);
      int deps_count = (size / 4) - 3;

      // nodes_ never holds a null pointer.
      Node* const* const nodes = nodes_.data();
      // Negative ids are larger than any valid one when seen as unsigned.
      const uint32_t* ids = reinterpret_cast<const uint32_t*>(rec + 12);
      if (deps_count > 0 &&
          SimdBytes::Get().max_u32(ids, deps_count) >= nodes_.size()) {
        read_failed = true;
        break;
      }
      for (int i = 0; i < deps_count; ++i)
        next_nodes[i] = nodes[ids[i]];

      Deps* deps = new Deps(mtime, deps_count, next_nodes);
      next_nodes += deps_count;

      total_dep_record_count++;
      if (!UpdateDeps(out_id, deps))
        ++unique_dep_record_count;
    } else {
      int path_size = size - 4;
      // Records are padded to 4 bytes, which keeps the next one aligned.
      if (path_size <= 0 || (size % 4) != 0) {
        read_failed = true;
        break;
      }
      // There can be up to 3 bytes of padding. Keep at least one byte so an
      // all-zero (truncated or crafted) record cannot walk path_size below the
      // start of the record and read out of bounds.
      if (path_size > 1 && rec[path_size - 1] == '\0') --path_size;
      if (path_size > 1 && rec[path_size - 1] == '\0') --path_size;
      if (path_size > 1 && rec[path_size - 1] == '\0') --path_size;
      StringPiece subpath(rec, path_size);
      Node* node = state->GetNode(subpath, 0);

      // Check that the expected index matches the actual index. This can only
      // happen if two shuriken processes write to the same deps log concurrently.
      // (This uses unary complement to make the checksum look less like a
      // dependency record entry.)
      unsigned checksum = 0;
      memcpy(&checksum, rec + size - 4, 4);
      int expected_id = ~checksum;
      int id = static_cast<int>(nodes_.size());
      if (id != expected_id || node->id() >= 0) {
        read_failed = true;
        break;
      }
      node->set_id(id);
      nodes_.push_back(node);
    }
    offset += size + sizeof(size);
  }

  if (read_failed) {
    // An error occurred while loading; try to recover by truncating the
    // file to the last fully-read record.
    if (ferror(f)) {
      *err = strerror(ferror(f));
    } else {
      *err = "premature end of file";
    }
    fclose(f);

    if (!Truncate(path, offset, err))
      return LOAD_ERROR;

    // The truncate succeeded; we'll just report the load error as a
    // warning because the build can proceed.
    *err += "; recovering";
    return LOAD_SUCCESS;
  }

  fclose(f);

  // Rebuild the log if there are too many dead records.
  int kMinCompactionEntryCount = 1000;
  int kCompactionRatio = 3;
  if (total_dep_record_count > kMinCompactionEntryCount &&
      total_dep_record_count > unique_dep_record_count * kCompactionRatio) {
    needs_recompaction_ = true;
  }

  return LOAD_SUCCESS;
}

DepsLog::Deps* DepsLog::GetDeps(Node* node) {
  // Abort if the node has no id (never referenced in the deps) or if
  // there's no deps recorded for the node.
  if (node->id() < 0 || node->id() >= (int)deps_.size())
    return NULL;
  return deps_[node->id()];
}

Node* DepsLog::GetFirstReverseDepsNode(Node* node) {
  for (size_t id = 0; id < deps_.size(); ++id) {
    Deps* deps = deps_[id];
    if (!deps)
      continue;
    if (id >= nodes_.size() || !nodes_[id])
      continue;
    for (int i = 0; i < deps->node_count; ++i) {
      if (deps->nodes[i] == node)
        return nodes_[id];
    }
  }
  return NULL;
}

bool DepsLog::Recompact(const string& path, string* err) {
  METRIC_RECORD(".shuriken_deps recompact");

  Close();
  string temp_path = path + ".recompact";

  // OpenForWrite() opens for append.  Make sure it's not appending to a
  // left-over file from a previous recompaction attempt that crashed somehow.
  platformAwareUnlink(temp_path.c_str());

  DepsLog new_log;
  if (!new_log.OpenForWrite(temp_path, err))
    return false;

  // Clear all known ids so that new ones can be reassigned.  The new indices
  // will refer to the ordering in new_log, not in the current log.
  for (vector<Node*>::iterator i = nodes_.begin(); i != nodes_.end(); ++i)
    (*i)->set_id(-1);

  // Write out all deps again.
  for (int old_id = 0; old_id < (int)deps_.size(); ++old_id) {
    Deps* deps = deps_[old_id];
    if (!deps) continue;  // If nodes_[old_id] is a leaf, it has no deps.
    if (old_id >= (int)nodes_.size() || !nodes_[old_id])
      continue;

    if (!IsDepsEntryLiveFor(nodes_[old_id]))
      continue;

    if (!new_log.RecordDeps(nodes_[old_id], deps->mtime,
                            deps->node_count, deps->nodes)) {
      new_log.Close();
      return false;
    }
  }

  new_log.Close();

  // All nodes now have ids that refer to new_log, so steal its data.
  deps_.swap(new_log.deps_);
  nodes_.swap(new_log.nodes_);
  node_lists_.swap(new_log.node_lists_);

  return ReplaceContent(path, temp_path, err);
}

bool DepsLog::IsDepsEntryLiveFor(const Node* node) {
  // Skip entries that don't have in-edges or whose edges don't have a
  // "deps" attribute. They were in the deps log from previous builds, but
  // the the files they were for were removed from the build and their deps
  // entries are no longer needed.
  // (Without the check for "deps", a chain of two or more nodes that each
  // had deps wouldn't be collected in a single recompaction.)
  return node->in_edge() && !node->in_edge()->GetBinding("deps").empty();
}

bool DepsLog::UpdateDeps(int out_id, Deps* deps) {
  if (out_id >= (int)deps_.size())
    deps_.resize(out_id + 1);

  bool delete_old = deps_[out_id] != NULL;
  if (delete_old)
    delete deps_[out_id];
  deps_[out_id] = deps;
  return delete_old;
}

bool DepsLog::RecordId(Node* node) {
  int path_size = static_cast<int>(node->path().size());
  assert(path_size > 0 && "Trying to record empty path Node!");
  int padding = (4 - path_size % 4) % 4;  // Pad path to 4 byte boundary.

  unsigned size = path_size + padding + 4;
  if (size > kMaxRecordSize) {
    errno = ERANGE;
    return false;
  }

  if (!OpenForWriteIfNeeded()) {
    return false;
  }
  if (fwrite(&size, 4, 1, file_) < 1)
    return false;
  if (fwrite(node->path().data(), path_size, 1, file_) < 1) {
    return false;
  }
  if (padding && fwrite("\0\0", padding, 1, file_) < 1)
    return false;
  int id = static_cast<int>(nodes_.size());
  unsigned checksum = ~(unsigned)id;
  if (fwrite(&checksum, 4, 1, file_) < 1)
    return false;
  if (fflush(file_) != 0)
    return false;

  node->set_id(id);
  nodes_.push_back(node);

  return true;
}

bool DepsLog::OpenForWriteIfNeeded() {
  if (file_path_.empty()) {
    return true;
  }
  file_ = fopen(file_path_.c_str(), "ab");
  if (!file_) {
    return false;
  }
  // Set the buffer size to this and flush the file buffer after every record
  // to make sure records aren't written partially.
  if (setvbuf(file_, NULL, _IOFBF, kMaxRecordSize + 1) != 0) {
    return false;
  }
  SetCloseOnExec(fileno(file_));

  // Opening a file in append mode doesn't set the file pointer to the file's
  // end on Windows. Do that explicitly.
  fseek(file_, 0, SEEK_END);

  if (ftell(file_) == 0) {
    if (fputs(IsNinjaStateFile(file_path_) ? kNinjaFileSignature
                                           : kFileSignature, file_) < 0) {
      return false;
    }
    if (fwrite(&kCurrentVersion, 4, 1, file_) < 1) {
      return false;
    }
  }
  if (fflush(file_) != 0) {
    return false;
  }
  file_path_.clear();
  return true;
}
