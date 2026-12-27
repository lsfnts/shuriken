// Shuriken: Built-in Chrome Trace Event Exporter (--trace) & Build Analytics (-t analyze).

#ifndef SHURIKEN_TRACE_H_
#define SHURIKEN_TRACE_H_

#include <cstdint>
#include <string>
#include <vector>

struct BuildLog;
struct Edge;
struct State;

namespace shuriken {

/// Zero-dependency Perfetto / chrome://tracing JSON exporter.
class BuildTracer {
 public:
  struct Event {
    std::string name;
    std::string category;
    int64_t start_us = 0;
    int64_t dur_us = 0;
    int tid = 0;
    bool cache_hit = false;
  };

  explicit BuildTracer(std::string output_path = {});

  bool enabled() const { return !output_path_.empty(); }

  void RecordPhase(const std::string& name, int64_t start_ms, int64_t end_ms);
  void RecordEdge(const Edge* edge, int64_t start_ms, int64_t end_ms,
                  bool cache_hit);

  bool Flush(std::string* err) const;

  const std::vector<Event>& events() const { return events_; }

 private:
  int AssignLane(int64_t start_us, int64_t end_us);

  std::string output_path_;
  std::vector<Event> events_;
  std::vector<int64_t> lane_free_at_us_;
};

struct BuildAnalysisReport {
  size_t total_entries = 0;
  int64_t wall_time_ms = 0;
  int64_t total_cpu_ms = 0;
  double effective_parallelism = 0.0;

  struct SlowTarget {
    std::string output;
    int64_t duration_ms = 0;
    int64_t start_ms = 0;
    int64_t end_ms = 0;
  };
  struct RuleStats {
    std::string rule_name;
    size_t count = 0;
    int64_t total_ms = 0;
    int64_t p50_ms = 0;
    int64_t p95_ms = 0;
    int64_t max_ms = 0;
  };
  std::vector<RuleStats> rule_stats;
  std::vector<SlowTarget> slowest_targets;
  std::vector<SlowTarget> critical_path;
  int64_t critical_path_ms = 0;

  // Exact Forward/Backward CPM (Critical Path Method) slack analytics.
  size_t zero_slack_edges = 0;
  int64_t max_slack_ms = 0;
  double amdahls_max_parallelism = 0.0;
};

/// Compute build analytics (wall time, CPU time, parallelism efficiency,
/// per-rule latency percentiles, slowest targets, and critical path chain)
/// from a loaded BuildLog + State.
BuildAnalysisReport AnalyzeBuild(const BuildLog& build_log, const State& state,
                                 size_t top_n = 15);

/// Print formatted human-readable build analytics to stdout.
void PrintBuildAnalysis(const BuildAnalysisReport& report);

/// Structural build graph audit report (-t audit).
struct BuildAuditReport {
  size_t total_nodes = 0;
  size_t total_edges = 0;
  size_t command_edges = 0;
  size_t phony_edges = 0;
  size_t longest_chain_edges = 0;
  double amdahls_parallelism_ceiling = 0.0;

  struct FanOutHotspot {
    std::string node_path;
    std::string rule_name;
    size_t fan_out = 0;
    bool has_restat = false;
  };
  std::vector<FanOutHotspot> top_fanout_nodes;
  std::vector<FanOutHotspot> missing_restat_candidates;

  struct PoolUsage {
    std::string pool_name;
    int depth = 0;
    size_t edge_count = 0;
  };
  std::vector<PoolUsage> pool_usage;
};

/// Audit the parsed build graph for Amdahl's Law parallelism ceiling,
/// high-fan-out bottleneck nodes, missing restat=1 opportunities, and pool hotspots.
BuildAuditReport AuditBuildGraph(const State& state, size_t top_n = 15);

/// Print formatted human-readable build graph audit to stdout.
void PrintBuildAudit(const BuildAuditReport& report);

}  // namespace shuriken

#endif  // SHURIKEN_TRACE_H_
