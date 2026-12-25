// Shuriken: Binary Manifest Graph Snapshot Cache (.shuriken_graph).

#include "shuriken_graph_cache.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "disk_interface.h"
#include "eval_env.h"
#include "graph.h"
#include "metrics.h"
#include "shuriken_simd.h"
#include "state.h"
#include "third_party/emhash/hash_table8.hpp"

namespace fs = std::filesystem;

namespace shuriken {

namespace {

constexpr char kGraphMagic[8] = {'S', 'H', 'K', 'G', 'R', 'A', 'P', 'H'};
constexpr uint32_t kGraphVersion = 2;

template <typename T>
inline void AppendPod(std::string& buf, const T& val) {
  buf.append(reinterpret_cast<const char*>(&val), sizeof(T));
}

inline void AppendString(std::string& buf, const std::string& s) {
  uint32_t len = static_cast<uint32_t>(s.size());
  AppendPod(buf, len);
  if (len > 0)
    buf.append(s.data(), len);
}

template <typename T>
inline bool ReadPod(const char*& p, const char* end, T* out) {
  if (static_cast<size_t>(end - p) < sizeof(T))
    return false;
  std::memcpy(out, p, sizeof(T));
  p += sizeof(T);
  return true;
}

inline bool ReadString(const char*& p, const char* end, std::string* out) {
  uint32_t len = 0;
  if (!ReadPod(p, end, &len))
    return false;
  if (static_cast<size_t>(end - p) < len)
    return false;
  out->assign(p, len);
  p += len;
  return true;
}

bool GetFileSize(const std::string& path, uint64_t* out_size) {
  std::error_code ec;
  auto sz = fs::file_size(path, ec);
  if (ec)
    return false;
  *out_size = static_cast<uint64_t>(sz);
  return true;
}

}  // namespace

struct GraphCacheSerializer {
  static void WriteEvalString(std::string& buf, const EvalString& es) {
    if (es.parsed_.empty()) {
      uint8_t mode = 0;  // single raw token
      AppendPod(buf, mode);
      AppendString(buf, es.single_token_);
    } else {
      uint8_t mode = 1;  // token list
      AppendPod(buf, mode);
      uint32_t n = static_cast<uint32_t>(es.parsed_.size());
      AppendPod(buf, n);
      for (const auto& tok : es.parsed_) {
        uint8_t kind = static_cast<uint8_t>(tok.second);
        AppendPod(buf, kind);
        AppendString(buf, tok.first);
      }
    }
  }

  static bool ReadEvalString(const char*& p, const char* end, EvalString* es) {
    es->Clear();
    uint8_t mode = 0;
    if (!ReadPod(p, end, &mode))
      return false;
    if (mode == 0) {
      return ReadString(p, end, &es->single_token_);
    }
    uint32_t n = 0;
    if (!ReadPod(p, end, &n))
      return false;
    es->parsed_.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
      uint8_t kind = 0;
      std::string text;
      if (!ReadPod(p, end, &kind) || !ReadString(p, end, &text))
        return false;
      es->parsed_.emplace_back(std::move(text),
                               static_cast<EvalString::TokenType>(kind));
    }
    return true;
  }

  static bool Save(const std::string& snapshot_path,
                   const State& state,
                   const std::vector<std::string>& manifest_files,
                   const DiskInterface* disk,
                   std::string* err) {
    METRIC_RECORD("shuriken:graph-cache save");

    // 1. Collect all unique BindingEnvs in topological order (parent before child).
    std::vector<const BindingEnv*> envs;
    emhash8::HashMap<const BindingEnv*, uint32_t> env_to_id;

    auto register_env = [&](const BindingEnv* env, auto&& self) -> uint32_t {
      if (!env)
        return UINT32_MAX;
      auto it = env_to_id.find(env);
      if (it != env_to_id.end())
        return it->second;
      if (env->parent_)
        self(env->parent_, self);
      uint32_t id = static_cast<uint32_t>(envs.size());
      envs.push_back(env);
      env_to_id[env] = id;
      return id;
    };

    register_env(&state.bindings_, register_env);
    for (const Edge* e : state.edges_) {
      if (e->env_)
        register_env(e->env_, register_env);
    }

    // Build rule pointer -> (env_id, rule_name) lookup.
    struct RuleRef {
      uint32_t env_id;
      std::string name;
    };
    emhash8::HashMap<const Rule*, RuleRef> rule_to_ref;
    for (uint32_t eid = 0; eid < envs.size(); ++eid) {
      for (const auto& kv : envs[eid]->rules_) {
        rule_to_ref[kv.second.get()] = RuleRef{eid, kv.first};
      }
    }

    // 2. Collect all Nodes and assign dense uint32_t IDs.
    std::vector<const Node*> nodes;
    nodes.reserve(state.paths_.size());
    emhash8::HashMap<const Node*, uint32_t> node_to_id;
    node_to_id.reserve(state.paths_.size());
    for (const auto& kv : state.paths_) {
      uint32_t id = static_cast<uint32_t>(nodes.size());
      nodes.push_back(kv.second);
      node_to_id[kv.second] = id;
    }

    // 3. Serialize into binary buffer.
    std::string buf;
    buf.reserve(65536 + state.edges_.size() * 96 + nodes.size() * 48);
    buf.append(kGraphMagic, sizeof(kGraphMagic));
    AppendPod(buf, kGraphVersion);

    // 3a. Manifest files with (mtime, size).
    uint32_t mf_count = static_cast<uint32_t>(manifest_files.size());
    AppendPod(buf, mf_count);
    for (const auto& mf : manifest_files) {
      std::string serr;
      TimeStamp mt = disk ? disk->Stat(mf, &serr) : 0;
      uint64_t fsz = 0;
      GetFileSize(mf, &fsz);
      AppendString(buf, mf);
      AppendPod(buf, mt);
      AppendPod(buf, fsz);
    }

    // 3b. Custom pools (skip built-in "" and "console").
    std::vector<const Pool*> custom_pools;
    for (const auto& kv : state.pools_) {
      if (kv.first != "" && kv.first != "console")
        custom_pools.push_back(kv.second);
    }
    uint32_t pool_count = static_cast<uint32_t>(custom_pools.size());
    AppendPod(buf, pool_count);
    for (const Pool* pool : custom_pools) {
      AppendString(buf, pool->name());
      int32_t depth = pool->depth();
      AppendPod(buf, depth);
    }

    // 3c. BindingEnvs (index 0 is always state.bindings_).
    uint32_t env_count = static_cast<uint32_t>(envs.size());
    AppendPod(buf, env_count);
    for (const BindingEnv* env : envs) {
      uint32_t parent_id = env->parent_ ? env_to_id[env->parent_] : UINT32_MAX;
      AppendPod(buf, parent_id);

      uint32_t b_count = static_cast<uint32_t>(env->bindings_.size());
      AppendPod(buf, b_count);
      for (const auto& bkv : env->bindings_) {
        AppendString(buf, bkv.first);
        AppendString(buf, bkv.second);
      }

      // Skip "phony" in root env (State ctor already inserts it).
      std::vector<const Rule*> rules_to_write;
      for (const auto& rkv : env->rules_) {
        if (env == &state.bindings_ && rkv.first == "phony")
          continue;
        rules_to_write.push_back(rkv.second.get());
      }
      uint32_t r_count = static_cast<uint32_t>(rules_to_write.size());
      AppendPod(buf, r_count);
      for (const Rule* r : rules_to_write) {
        AppendString(buf, r->name_);
        uint8_t is_phony = r->phony_ ? 1 : 0;
        AppendPod(buf, is_phony);
        uint32_t rb_count = static_cast<uint32_t>(r->bindings_.size());
        AppendPod(buf, rb_count);
        for (const auto& rb : r->bindings_) {
          AppendString(buf, rb.first);
          WriteEvalString(buf, rb.second);
        }
      }
    }

    // 3d. Nodes.
    uint32_t node_count = static_cast<uint32_t>(nodes.size());
    AppendPod(buf, node_count);
    for (const Node* n : nodes) {
      AppendString(buf, n->path());
      uint64_t sb = n->slash_bits();
      AppendPod(buf, sb);
    }

    // 3e. Edges.
    uint32_t edge_count = static_cast<uint32_t>(state.edges_.size());
    AppendPod(buf, edge_count);
    for (const Edge* e : state.edges_) {
      auto rit = rule_to_ref.find(e->rule_);
      if (rit == rule_to_ref.end()) {
        if (err) *err = "graph cache: edge references unknown rule";
        return false;
      }
      AppendPod(buf, rit->second.env_id);
      AppendString(buf, rit->second.name);
      AppendString(buf, e->pool_ ? e->pool_->name() : std::string());
      uint32_t eid = e->env_ ? env_to_id[e->env_] : 0;
      AppendPod(buf, eid);
      uint8_t has_local_bindings = e->has_local_bindings_ ? 1 : 0;
      AppendPod(buf, has_local_bindings);

      int32_t imp_deps = e->implicit_deps_;
      int32_t oo_deps = e->order_only_deps_;
      int32_t imp_outs = e->implicit_outs_;
      AppendPod(buf, imp_deps);
      AppendPod(buf, oo_deps);
      AppendPod(buf, imp_outs);

      uint32_t in_cnt = static_cast<uint32_t>(e->inputs_.size());
      AppendPod(buf, in_cnt);
      for (const Node* in_n : e->inputs_)
        AppendPod(buf, node_to_id[in_n]);

      uint32_t out_cnt = static_cast<uint32_t>(e->outputs_.size());
      AppendPod(buf, out_cnt);
      for (const Node* out_n : e->outputs_)
        AppendPod(buf, node_to_id[out_n]);

      uint32_t val_cnt = static_cast<uint32_t>(e->validations_.size());
      AppendPod(buf, val_cnt);
      for (const Node* v_n : e->validations_)
        AppendPod(buf, node_to_id[v_n]);

      uint32_t dyndep_id = e->dyndep_ ? node_to_id[e->dyndep_] : UINT32_MAX;
      AppendPod(buf, dyndep_id);
    }

    // 3f. Defaults.
    uint32_t def_count = static_cast<uint32_t>(state.defaults_.size());
    AppendPod(buf, def_count);
    for (const Node* d : state.defaults_) {
      AppendPod(buf, node_to_id[d]);
    }

    // 4. Append 128-bit SIMD integrity hash.
    simd::Digest128 digest =
        simd::ContentHash128(buf.data(), buf.size(), 0x53484B4752415048ULL);
    AppendPod(buf, digest.lo);
    AppendPod(buf, digest.hi);

    // 5. Atomic write via temp sibling + rename.
    std::string tmp = snapshot_path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
      if (err) *err = "failed to open " + tmp + " for writing";
      return false;
    }
    bool wrote = std::fwrite(buf.data(), 1, buf.size(), f) == buf.size();
    std::fclose(f);
    if (!wrote) {
      std::error_code ec;
      fs::remove(tmp, ec);
      if (err) *err = "failed to write " + tmp;
      return false;
    }
    std::error_code ec;
    fs::rename(tmp, snapshot_path, ec);
    if (ec) {
      fs::remove(snapshot_path, ec);
      ec.clear();
      fs::rename(tmp, snapshot_path, ec);
      if (ec) {
        fs::remove(tmp, ec);
        if (err) *err = "failed to rename graph snapshot: " + ec.message();
        return false;
      }
    }
    return true;
  }

  static bool TryLoad(const std::string& snapshot_path,
                      State* state,
                      DiskInterface* disk,
                      std::vector<std::string>* out_manifest_files,
                      std::string* err,
                      const std::string& root_manifest) {
    METRIC_RECORD("shuriken:graph-cache load");
    FILE* f = std::fopen(snapshot_path.c_str(), "rb");
    if (!f)
      return false;

    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    constexpr size_t kMinSize = sizeof(kGraphMagic) + sizeof(uint32_t) + 16;
    if (sz < static_cast<long>(kMinSize)) {
      std::fclose(f);
      return false;
    }

    std::string buf(static_cast<size_t>(sz), '\0');
    bool ok = std::fread(buf.data(), 1, buf.size(), f) == buf.size();
    std::fclose(f);
    if (!ok)
      return false;

    // Verify magic + version + 128-bit SIMD integrity hash.
    if (std::memcmp(buf.data(), kGraphMagic, sizeof(kGraphMagic)) != 0)
      return false;

    const size_t payload_len = buf.size() - 16;
    simd::Digest128 stored_digest;
    std::memcpy(&stored_digest.lo, buf.data() + payload_len, 8);
    std::memcpy(&stored_digest.hi, buf.data() + payload_len + 8, 8);
    simd::Digest128 actual_digest =
        simd::ContentHash128(buf.data(), payload_len, 0x53484B4752415048ULL);
    if (stored_digest != actual_digest)
      return false;

    const char* p = buf.data() + sizeof(kGraphMagic);
    const char* end = buf.data() + payload_len;
    uint32_t version = 0;
    if (!ReadPod(p, end, &version) || version != kGraphVersion)
      return false;

    // Validate all manifest files (parallel StatBatch + file size check).
    uint32_t mf_count = 0;
    if (!ReadPod(p, end, &mf_count) || mf_count == 0)
      return false;

    std::vector<std::string> mf_paths;
    std::vector<TimeStamp> mf_mtimes;
    std::vector<uint64_t> mf_sizes;
    mf_paths.reserve(mf_count);
    mf_mtimes.reserve(mf_count);
    mf_sizes.reserve(mf_count);
    for (uint32_t i = 0; i < mf_count; ++i) {
      std::string path;
      TimeStamp mt = 0;
      uint64_t fsz = 0;
      if (!ReadString(p, end, &path) || !ReadPod(p, end, &mt) ||
          !ReadPod(p, end, &fsz)) {
        return false;
      }
      mf_paths.push_back(std::move(path));
      mf_mtimes.push_back(mt);
      mf_sizes.push_back(fsz);
    }
    // The root manifest is always loaded, and thus listed, first.
    if (!root_manifest.empty() && mf_paths[0] != root_manifest)
      return false;

    if (disk) {
      std::vector<TimeStamp> cur_mtimes;
      std::string serr;
      if (!disk->StatBatch(mf_paths, &cur_mtimes, &serr) ||
          cur_mtimes.size() != mf_count) {
        return false;
      }
      for (uint32_t i = 0; i < mf_count; ++i) {
        uint64_t cur_sz = 0;
        if (cur_mtimes[i] <= 0 || cur_mtimes[i] != mf_mtimes[i] ||
            !GetFileSize(mf_paths[i], &cur_sz) || cur_sz != mf_sizes[i]) {
          return false;  // Manifest changed -> cache miss!
        }
      }
    }

    // Reconstruct pools.
    uint32_t pool_count = 0;
    if (!ReadPod(p, end, &pool_count))
      return false;
    for (uint32_t i = 0; i < pool_count; ++i) {
      std::string name;
      int32_t depth = 0;
      if (!ReadString(p, end, &name) || !ReadPod(p, end, &depth))
        return false;
      state->AddPool(new Pool(name, depth));
    }

    // Reconstruct BindingEnv hierarchy.
    uint32_t env_count = 0;
    if (!ReadPod(p, end, &env_count) || env_count == 0)
      return false;
    std::vector<BindingEnv*> envs(env_count, nullptr);
    envs[0] = &state->bindings_;
    for (uint32_t eid = 0; eid < env_count; ++eid) {
      uint32_t parent_id = UINT32_MAX;
      if (!ReadPod(p, end, &parent_id))
        return false;
      if (eid > 0) {
        if (parent_id >= eid)
          return false;
        envs[eid] = new BindingEnv(envs[parent_id]);
      }

      uint32_t b_count = 0;
      if (!ReadPod(p, end, &b_count))
        return false;
      for (uint32_t bi = 0; bi < b_count; ++bi) {
        std::string k, v;
        if (!ReadString(p, end, &k) || !ReadString(p, end, &v))
          return false;
        envs[eid]->AddBinding(k, v);
      }

      uint32_t r_count = 0;
      if (!ReadPod(p, end, &r_count))
        return false;
      for (uint32_t ri = 0; ri < r_count; ++ri) {
        std::string rname;
        uint8_t is_phony = 0;
        uint32_t rb_count = 0;
        if (!ReadString(p, end, &rname) || !ReadPod(p, end, &is_phony) ||
            !ReadPod(p, end, &rb_count)) {
          return false;
        }
        auto rule = std::make_unique<Rule>(rname);
        rule->phony_ = (is_phony != 0);
        for (uint32_t rbi = 0; rbi < rb_count; ++rbi) {
          std::string bk;
          EvalString bv;
          if (!ReadString(p, end, &bk) || !ReadEvalString(p, end, &bv))
            return false;
          rule->AddBinding(bk, bv);
        }
        envs[eid]->AddRule(std::move(rule));
      }
    }

    // Reconstruct Nodes.
    uint32_t node_count = 0;
    if (!ReadPod(p, end, &node_count))
      return false;
    state->paths_.reserve(node_count);
    std::vector<Node*> nodes(node_count, nullptr);
    for (uint32_t nid = 0; nid < node_count; ++nid) {
      std::string npath;
      uint64_t sb = 0;
      if (!ReadString(p, end, &npath) || !ReadPod(p, end, &sb))
        return false;
      nodes[nid] = state->GetNode(npath, sb);
    }

    // Reconstruct Edges.
    uint32_t edge_count = 0;
    if (!ReadPod(p, end, &edge_count))
      return false;
    state->edges_.reserve(edge_count);
    for (uint32_t ei = 0; ei < edge_count; ++ei) {
      uint32_t rule_env_id = 0;
      std::string rule_name;
      std::string pool_name;
      uint32_t env_id = 0;
      uint8_t has_local_bindings = 0;
      int32_t imp_deps = 0, oo_deps = 0, imp_outs = 0;
      if (!ReadPod(p, end, &rule_env_id) || !ReadString(p, end, &rule_name) ||
          !ReadString(p, end, &pool_name) || !ReadPod(p, end, &env_id) ||
          !ReadPod(p, end, &has_local_bindings) ||
          !ReadPod(p, end, &imp_deps) || !ReadPod(p, end, &oo_deps) ||
          !ReadPod(p, end, &imp_outs)) {
        return false;
      }
      if (rule_env_id >= env_count || env_id >= env_count)
        return false;
      const Rule* rule = envs[rule_env_id]->LookupRuleCurrentScope(rule_name);
      if (!rule)
        return false;

      Edge* edge = state->AddEdge(rule);
      edge->env_ = envs[env_id];
      edge->has_local_bindings_ = has_local_bindings != 0;
      edge->pool_ = pool_name.empty() ? &State::kDefaultPool
                                      : state->LookupPool(pool_name);
      if (!edge->pool_)
        edge->pool_ = &State::kDefaultPool;
      edge->implicit_deps_ = imp_deps;
      edge->order_only_deps_ = oo_deps;
      edge->implicit_outs_ = imp_outs;

      uint32_t in_cnt = 0;
      if (!ReadPod(p, end, &in_cnt))
        return false;
      edge->inputs_.reserve(in_cnt);
      for (uint32_t j = 0; j < in_cnt; ++j) {
        uint32_t nid = 0;
        if (!ReadPod(p, end, &nid) || nid >= node_count)
          return false;
        Node* n = nodes[nid];
        n->set_generated_by_dep_loader(false);
        edge->inputs_.push_back(n);
        n->AddOutEdge(edge);
      }

      uint32_t out_cnt = 0;
      if (!ReadPod(p, end, &out_cnt))
        return false;
      edge->outputs_.reserve(out_cnt);
      for (uint32_t j = 0; j < out_cnt; ++j) {
        uint32_t nid = 0;
        if (!ReadPod(p, end, &nid) || nid >= node_count)
          return false;
        Node* n = nodes[nid];
        n->set_generated_by_dep_loader(false);
        edge->outputs_.push_back(n);
        n->set_in_edge(edge);
      }

      uint32_t val_cnt = 0;
      if (!ReadPod(p, end, &val_cnt))
        return false;
      edge->validations_.reserve(val_cnt);
      for (uint32_t j = 0; j < val_cnt; ++j) {
        uint32_t nid = 0;
        if (!ReadPod(p, end, &nid) || nid >= node_count)
          return false;
        Node* n = nodes[nid];
        n->set_generated_by_dep_loader(false);
        edge->validations_.push_back(n);
        n->AddValidationOutEdge(edge);
      }

      uint32_t dyndep_id = UINT32_MAX;
      if (!ReadPod(p, end, &dyndep_id))
        return false;
      if (dyndep_id != UINT32_MAX) {
        if (dyndep_id >= node_count)
          return false;
        edge->dyndep_ = nodes[dyndep_id];
        edge->dyndep_->set_dyndep_pending(true);
      }
    }

    // Reconstruct defaults.
    uint32_t def_count = 0;
    if (!ReadPod(p, end, &def_count))
      return false;
    state->defaults_.reserve(def_count);
    for (uint32_t i = 0; i < def_count; ++i) {
      uint32_t nid = 0;
      if (!ReadPod(p, end, &nid) || nid >= node_count)
        return false;
      state->defaults_.push_back(nodes[nid]);
    }

    if (out_manifest_files)
      *out_manifest_files = std::move(mf_paths);
    (void)err;
    return true;
  }
};

bool SaveGraphSnapshot(const std::string& snapshot_path,
                       const State& state,
                       const std::vector<std::string>& manifest_files,
                       const DiskInterface* disk,
                       std::string* err) {
  return GraphCacheSerializer::Save(snapshot_path, state, manifest_files, disk, err);
}

bool TryLoadGraphSnapshot(const std::string& snapshot_path,
                          State* state,
                          DiskInterface* disk,
                          std::vector<std::string>* out_manifest_files,
                          std::string* err,
                          const std::string& root_manifest) {
  return GraphCacheSerializer::TryLoad(snapshot_path, state, disk,
                                       out_manifest_files, err, root_manifest);
}

}  // namespace shuriken
