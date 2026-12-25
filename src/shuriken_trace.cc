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

  return report;
}

void PrintBuildAnalysis(const BuildAnalysisReport& r) {
  std::printf("Shuriken Build Analytics\n");
  std::printf("  Recorded outputs:      %zu\n", r.total_entries);
  std::printf("  Wall time:             %.3fs\n", r.wall_time_ms / 1000.0);
  std::printf("  Total CPU time:        %.3fs\n", r.total_cpu_ms / 1000.0);
  std::printf("  Effective parallelism: %.2fx\n", r.effective_parallelism);
  std::printf("  Critical path:         %.3fs (%zu edges)\n",
              r.critical_path_ms / 1000.0, r.critical_path.size());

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

}  // namespace shuriken
