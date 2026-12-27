// Shuriken: Built-in Chrome Trace Event Exporter (--trace) & Build Analytics (-t analyze).

#include "shuriken_trace.h"

#include <algorithm>
#include <cstdio>
#include <unordered_map>

#include "build_log.h"
#include "graph.h"
#include "json.h"
#include "state.h"

namespace shuriken {

namespace {

std::string EscapeJsonString(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          snprintf(buf, sizeof(buf), "\\u%04x",
                   static_cast<unsigned char>(c));
          out += buf;
        } else {
          out.push_back(c);
        }
        break;
    }
  }
  return out;
}

}  // namespace

BuildTracer::BuildTracer(std::string output_path)
    : output_path_(std::move(output_path)) {}

int BuildTracer::AssignLane(int64_t start_us, int64_t end_us) {
  for (size_t i = 0; i < lane_free_at_us_.size(); ++i) {
    if (lane_free_at_us_[i] <= start_us) {
      lane_free_at_us_[i] = end_us;
      return static_cast<int>(i + 1);
    }
  }
  lane_free_at_us_.push_back(end_us);
  return static_cast<int>(lane_free_at_us_.size());
}

void BuildTracer::RecordPhase(const std::string& name, int64_t start_ms,
                              int64_t end_ms) {
  if (!enabled())
    return;
  Event ev;
  ev.name = name;
  ev.category = "shuriken.phase";
  ev.start_us = start_ms * 1000;
  ev.dur_us = std::max<int64_t>(1, (end_ms - start_ms) * 1000);
  ev.tid = 0;
  events_.push_back(std::move(ev));
}

void BuildTracer::RecordEdge(const Edge* edge, int64_t start_ms,
                             int64_t end_ms, bool cache_hit) {
  if (!enabled() || !edge)
    return;
  Event ev;
  if (!edge->outputs_.empty()) {
    ev.name = edge->outputs_[0]->path();
  } else {
    ev.name = edge->rule().name();
  }
  ev.category = cache_hit ? "shuriken.cache_hit" : "shuriken.edge";
  ev.start_us = start_ms * 1000;
  ev.dur_us = std::max<int64_t>(1, (end_ms - start_ms) * 1000);
  ev.tid = AssignLane(ev.start_us, ev.start_us + ev.dur_us);
  ev.cache_hit = cache_hit;
  events_.push_back(std::move(ev));
}

bool BuildTracer::Flush(std::string* err) const {
  if (!enabled())
    return true;
  FILE* f = std::fopen(output_path_.c_str(), "wb");
  if (!f) {
    if (err)
      *err = "failed to open trace output: " + output_path_;
    return false;
  }
  std::fputs("{\"traceEvents\":[\n", f);
  for (size_t i = 0; i < events_.size(); ++i) {
    const Event& e = events_[i];
    std::fprintf(
        f,
        "  {\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"X\",\"ts\":%lld,"
        "\"dur\":%lld,\"pid\":1,\"tid\":%d,\"args\":{\"cache_hit\":%s}}%s\n",
        EscapeJsonString(e.name).c_str(),
        EscapeJsonString(e.category).c_str(),
        static_cast<long long>(e.start_us),
        static_cast<long long>(e.dur_us),
        e.tid,
        e.cache_hit ? "true" : "false",
        (i + 1 < events_.size()) ? "," : "");
  }
  std::fputs("]}\n", f);
  std::fclose(f);
  return true;
}

BuildAnalysisReport AnalyzeBuild(const BuildLog& build_log, const State& state,
                                 size_t top_n) {
  BuildAnalysisReport report;
  const auto& entries = build_log.entries();
  report.total_entries = entries.size();
  if (entries.empty())
    return report;

  int64_t min_start = INT64_MAX;
  int64_t max_end = 0;

  std::vector<BuildAnalysisReport::SlowTarget> all;
  all.reserve(entries.size());

  for (const auto& kv : entries) {
    const BuildLog::LogEntry* e = kv.second.get();
    int64_t dur = std::max<int64_t>(0, static_cast<int64_t>(e->end_time) -
                                           static_cast<int64_t>(e->start_time));
    report.total_cpu_ms += dur;
    if (e->start_time < min_start) min_start = e->start_time;
    if (e->end_time > max_end) max_end = e->end_time;
    all.push_back({e->output, dur, e->start_time, e->end_time});
  }

  if (max_end > min_start) {
    report.wall_time_ms = max_end - min_start;
    report.effective_parallelism =
        static_cast<double>(report.total_cpu_ms) /
        static_cast<double>(report.wall_time_ms);
  }

  std::sort(all.begin(), all.end(),
            [](const auto& a, const auto& b) { return a.duration_ms > b.duration_ms; });
  if (all.size() > top_n)
    all.resize(top_n);
  report.slowest_targets = std::move(all);

  // Reconstruct the critical path through the dependency graph using recorded
  // durations from .ninja_log.
  std::unordered_map<const Edge*, int64_t> dp_weight;
  std::unordered_map<const Edge*, const Edge*> dp_prev;

  auto edge_dur = [&](const Edge* edge) -> int64_t {
    if (!edge || edge->is_phony() || edge->outputs_.empty())
      return 0;
    const BuildLog::LogEntry* le = build_log.LookupByOutput(edge->outputs_[0]->path());
    if (!le)
      return 0;
    return std::max<int64_t>(0, static_cast<int64_t>(le->end_time) -
                                    static_cast<int64_t>(le->start_time));
  };

  auto compute_dp = [&](auto& self, const Edge* edge) -> int64_t {
    auto it = dp_weight.find(edge);
    if (it != dp_weight.end())
      return it->second;
    int64_t best_pred_w = 0;
    const Edge* best_pred = nullptr;
    for (const Node* inp : edge->inputs_) {
      if (const Edge* prod = inp->in_edge()) {
        int64_t w = self(self, prod);
        if (w > best_pred_w) {
          best_pred_w = w;
          best_pred = prod;
        }
      }
    }
    int64_t total = best_pred_w + edge_dur(edge);
    dp_weight[edge] = total;
    dp_prev[edge] = best_pred;
    return total;
  };

  const Edge* best_end = nullptr;
  int64_t best_total = 0;
  for (const Edge* e : state.edges_) {
    int64_t w = compute_dp(compute_dp, e);
    if (w > best_total) {
      best_total = w;
      best_end = e;
    }
  }

  report.critical_path_ms = best_total;
  if (best_total > 0) {
    report.amdahls_max_parallelism =
        static_cast<double>(report.total_cpu_ms) / static_cast<double>(best_total);
  }
  for (const Edge* cur = best_end; cur != nullptr; cur = dp_prev[cur]) {
    int64_t dur = edge_dur(cur);
    if (dur > 0 && !cur->outputs_.empty()) {
      const BuildLog::LogEntry* le = build_log.LookupByOutput(cur->outputs_[0]->path());
      report.critical_path.push_back({
          cur->outputs_[0]->path(),
          dur,
          le ? le->start_time : 0,
          le ? le->end_time : 0,
      });
    }
  }
  std::reverse(report.critical_path.begin(), report.critical_path.end());

  // Backward CPM pass: compute exact Latest Finish (LF) and Slack = LF - EF per edge.
  std::unordered_map<const Edge*, int64_t> lf_map;
  lf_map.reserve(state.edges_.size());
  auto compute_lf = [&](auto& self, const Edge* edge) -> int64_t {
    auto it = lf_map.find(edge);
    if (it != lf_map.end())
      return it->second;
    int64_t lf = best_total;
    for (const Node* out : edge->outputs_) {
      for (const Edge* succ : out->out_edges()) {
        int64_t succ_ls = self(self, succ) - edge_dur(succ);
        if (succ_ls < lf)
          lf = succ_ls;
      }
    }
    lf_map[edge] = lf;
    return lf;
  };
  for (const Edge* e : state.edges_) {
    if (edge_dur(e) <= 0)
      continue;
    int64_t ef = dp_weight[e];
    int64_t lf = compute_lf(compute_lf, e);
    int64_t slack = std::max<int64_t>(0, lf - ef);
    if (slack == 0) {
      ++report.zero_slack_edges;
    } else if (slack > report.max_slack_ms) {
      report.max_slack_ms = slack;
    }
  }

  // Per-rule latency breakdown (p50, p95, max, total CPU).
  std::unordered_map<std::string, std::vector<int64_t>> rule_durs;
  for (const Edge* e : state.edges_) {
    if (e->is_phony() || e->outputs_.empty())
      continue;
    const BuildLog::LogEntry* le = build_log.LookupByOutput(e->outputs_[0]->path());
    if (!le)
      continue;
    int64_t dur = std::max<int64_t>(0, static_cast<int64_t>(le->end_time) -
                                           static_cast<int64_t>(le->start_time));
    rule_durs[e->rule().name()].push_back(dur);
  }
  for (auto& kv : rule_durs) {
    auto& durs = kv.second;
    std::sort(durs.begin(), durs.end());
    int64_t total = 0;
    for (int64_t d : durs) total += d;
    BuildAnalysisReport::RuleStats rs;
    rs.rule_name = kv.first;
    rs.count = durs.size();
    rs.total_ms = total;
    rs.p50_ms = durs[durs.size() / 2];
    rs.p95_ms = durs[(durs.size() * 95) / 100];
    rs.max_ms = durs.back();
    report.rule_stats.push_back(std::move(rs));
  }
  std::sort(report.rule_stats.begin(), report.rule_stats.end(),
            [](const auto& a, const auto& b) { return a.total_ms > b.total_ms; });

  return report;
}

void PrintBuildAnalysis(const BuildAnalysisReport& r) {
  std::printf("Shuriken Build Analytics\n");
  std::printf("  Recorded outputs:      %zu\n", r.total_entries);
  std::printf("  Wall time:             %.3fs\n", r.wall_time_ms / 1000.0);
  std::printf("  Total CPU time:        %.3fs\n", r.total_cpu_ms / 1000.0);
  std::printf("  Effective parallelism: %.2fx (Amdahl ceiling: %.2fx)\n",
              r.effective_parallelism, r.amdahls_max_parallelism);
  std::printf("  Critical path (CPM):   %.3fs (%zu chain / %zu zero-slack edges, max slack %.3fs)\n",
              r.critical_path_ms / 1000.0, r.critical_path.size(),
              r.zero_slack_edges, r.max_slack_ms / 1000.0);

  if (!r.rule_stats.empty()) {
    std::printf("\nPer-rule latency breakdown:\n");
    std::printf("  %-20s %6s %9s %8s %8s %8s\n",
                "Rule", "Count", "Total", "p50", "p95", "Max");
    for (const auto& rs : r.rule_stats) {
      std::printf("  %-20s %6zu %8.3fs %7.3fs %7.3fs %7.3fs\n",
                  rs.rule_name.c_str(), rs.count,
                  rs.total_ms / 1000.0, rs.p50_ms / 1000.0,
                  rs.p95_ms / 1000.0, rs.max_ms / 1000.0);
    }
  }

  if (!r.slowest_targets.empty()) {
    std::printf("\nTop slowest targets:\n");
    for (size_t i = 0; i < r.slowest_targets.size(); ++i) {
      const auto& t = r.slowest_targets[i];
      std::printf("  %2zu. %8.3fs  %s\n", i + 1, t.duration_ms / 1000.0,
                  t.output.c_str());
    }
  }

  if (!r.critical_path.empty()) {
    std::printf("\nCritical path chain:\n");
    for (size_t i = 0; i < r.critical_path.size(); ++i) {
      const auto& t = r.critical_path[i];
      std::printf("  %2zu. %8.3fs  %s\n", i + 1, t.duration_ms / 1000.0,
                  t.output.c_str());
    }
  }
}

BuildAuditReport AuditBuildGraph(const State& state, size_t top_n) {
  BuildAuditReport r;
  r.total_nodes = state.paths_.size();
  r.total_edges = state.edges_.size();

  std::unordered_map<const Edge*, size_t> depth_dp;
  auto compute_depth = [&](auto& self, const Edge* e) -> size_t {
    auto it = depth_dp.find(e);
    if (it != depth_dp.end())
      return it->second;
    // Mark in-progress as 0 to remain safe even on malformed cyclic graphs.
    depth_dp[e] = 0;
    size_t best = 0;
    for (const Node* inp : e->inputs_) {
      if (const Edge* prod = inp->in_edge()) {
        size_t d = self(self, prod);
        if (d > best)
          best = d;
      }
    }
    size_t res = best + (e->is_phony() ? 0u : 1u);
    depth_dp[e] = res;
    return res;
  };

  std::unordered_map<std::string, size_t> pool_counts;
  std::vector<BuildAuditReport::FanOutHotspot> hotspots;

  for (const Edge* e : state.edges_) {
    if (e->is_phony()) {
      ++r.phony_edges;
    } else {
      ++r.command_edges;
    }
    size_t d = compute_depth(compute_depth, e);
    if (d > r.longest_chain_edges)
      r.longest_chain_edges = d;

    if (e->pool_ && !e->pool_->name().empty()) {
      ++pool_counts[e->pool_->name()];
    }

    if (!e->is_phony()) {
      bool has_restat = e->GetBindingBool("restat");
      for (const Node* o : e->outputs_) {
        size_t fo = o->out_edges().size();
        if (fo >= 2) {
          BuildAuditReport::FanOutHotspot h{
              o->path(), e->rule().name(), fo, has_restat};
          hotspots.push_back(h);
          if (!has_restat && fo >= 4) {
            r.missing_restat_candidates.push_back(std::move(h));
          }
        }
      }
    }
  }

  if (r.longest_chain_edges > 0) {
    r.amdahls_parallelism_ceiling =
        static_cast<double>(r.command_edges) /
        static_cast<double>(r.longest_chain_edges);
  }

  auto by_fanout = [](const auto& a, const auto& b) {
    return a.fan_out > b.fan_out;
  };
  std::sort(hotspots.begin(), hotspots.end(), by_fanout);
  if (hotspots.size() > top_n)
    hotspots.resize(top_n);
  r.top_fanout_nodes = std::move(hotspots);

  std::sort(r.missing_restat_candidates.begin(),
            r.missing_restat_candidates.end(), by_fanout);
  if (r.missing_restat_candidates.size() > top_n)
    r.missing_restat_candidates.resize(top_n);

  for (const auto& kv : pool_counts) {
    int depth = 0;
    auto pit = state.pools_.find(kv.first);
    if (pit != state.pools_.end() && pit->second)
      depth = pit->second->depth();
    r.pool_usage.push_back({kv.first, depth, kv.second});
  }
  std::sort(r.pool_usage.begin(), r.pool_usage.end(),
            [](const auto& a, const auto& b) { return a.edge_count > b.edge_count; });

  return r;
}

void PrintBuildAudit(const BuildAuditReport& r) {
  std::printf("Shuriken Build Graph Audit\n");
  std::printf("  Nodes:                       %zu\n", r.total_nodes);
  std::printf("  Edges:                       %zu (%zu command, %zu phony)\n",
              r.total_edges, r.command_edges, r.phony_edges);
  std::printf("  Longest dependency chain:    %zu command edges\n",
              r.longest_chain_edges);
  std::printf("  Amdahl parallelism ceiling:  %.2fx\n",
              r.amdahls_parallelism_ceiling);

  if (!r.pool_usage.empty()) {
    std::printf("\nPool contention summary:\n");
    for (const auto& p : r.pool_usage) {
      std::printf("  %-18s depth=%d  edges=%zu\n",
                  p.pool_name.c_str(), p.depth, p.edge_count);
    }
  }

  if (!r.top_fanout_nodes.empty()) {
    std::printf("\nTop fan-out bottleneck outputs:\n");
    for (size_t i = 0; i < r.top_fanout_nodes.size(); ++i) {
      const auto& h = r.top_fanout_nodes[i];
      std::printf("  %2zu. fan-out=%-5zu [%-12s] %s%s\n",
                  i + 1, h.fan_out, h.rule_name.c_str(), h.node_path.c_str(),
                  h.has_restat ? " (restat=1)" : "");
    }
  }

  if (!r.missing_restat_candidates.empty()) {
    std::printf("\nHigh-fan-out outputs missing restat=1 (consider --content-hash or restat=1):\n");
    for (size_t i = 0; i < r.missing_restat_candidates.size(); ++i) {
      const auto& h = r.missing_restat_candidates[i];
      std::printf("  %2zu. fan-out=%-5zu [%-12s] %s\n",
                  i + 1, h.fan_out, h.rule_name.c_str(), h.node_path.c_str());
    }
  }
}

}  // namespace shuriken
