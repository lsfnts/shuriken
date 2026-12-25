// Copyright 2011 Google Inc. All Rights Reserved.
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

#include "build.h"

#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <functional>
#include <sstream>
#include <unordered_set>

#if defined(__SVR4) && defined(__sun)
#include <sys/termios.h>
#endif

#include "build_log.h"
#include "clparser.h"
#include "debug_flags.h"
#include "depfile_parser.h"
#include "deps_log.h"
#include "disk_interface.h"
#include "env_dep.h"
#include "exit_status.h"
#include "explanations.h"
#include "graph.h"
#include "jobserver.h"
#include "metrics.h"
#include "shuriken_cas.h"
#include "shuriken_scheduler.h"
#include "shuriken_trace.h"
#include "state.h"
#include "status.h"
#include "util.h"

using namespace std;

namespace {

/// A CommandRunner that doesn't actually run the commands.
struct DryRunCommandRunner : public CommandRunner {
  // Overridden from CommandRunner:
  size_t CanRunMore() const override;
  bool StartCommand(Edge* edge) override;
  BuildResult WaitForCommand() override;

 private:
  queue<Edge*> finished_;
};

size_t DryRunCommandRunner::CanRunMore() const {
  return SIZE_MAX;
}

bool DryRunCommandRunner::StartCommand(Edge* edge) {
  finished_.push(edge);
  return true;
}

BuildResult DryRunCommandRunner::WaitForCommand() {
  if (finished_.empty())
    return BuildResult::Finished{};

  auto status = ExitSuccess;
  auto edge = finished_.front();
  finished_.pop();

  return BuildResult::CommandCompleted{ edge, status };
}

// RAII helper that marks a node as "on the current path" for the lifetime
// of the guard. The flag is cleared again on every exit from the scope, which
// turns the node from "in progress" into "fully explored".
class SafePathGuard {
 public:
  explicit SafePathGuard(bool& on_path) : on_path_(on_path) { on_path_ = true; }
  ~SafePathGuard() { on_path_ = false; }

  SafePathGuard(const SafePathGuard&) = delete;
  SafePathGuard& operator=(const SafePathGuard&) = delete;

 private:
  bool& on_path_;
};

class CycleDetection {
 public:
  /// Searches the graph reachable from `input` for a cycle.
  ///
  /// @param input Ranges of start nodes. The search begins at every node in
  ///              these ranges and follows each node's outgoing edges.
  /// @return The nodes of the first cycle found, in reverse traversal order.
  ///         Empty if the sub-graph is acyclic.
  static std::vector<const Node*> GetCycle(
      const std::vector<EdgeInputsRange>& input);

 private:
  explicit CycleDetection(const std::vector<EdgeInputsRange>& input)
      : root_(input) {}

  void Start();
  void Iterate(const Node* node);
  bool CycleFound() const;

  const std::vector<EdgeInputsRange>& root_;

  // State of nodes: absent = unvisited, true = on the current path,
  // false = fully explored. Meeting a `true` node twice means a cycle.
  // Fully explored nodes are skipped so each path is checked only once.
  std::unordered_map<const Node*, bool> node_state_;
  std::vector<const Node*> cycle_;
  const Node* cycle_start_ = nullptr;
  bool cycle_complete_ = false;
};

std::vector<const Node*> CycleDetection::GetCycle(
    const std::vector<EdgeInputsRange>& input) {
  CycleDetection cycle(input);
  cycle.Start();
  return cycle.cycle_;
}

void CycleDetection::Start() {
  for (const auto& range : root_) {
    for (size_t i = 0; i < range.size(); ++i) {
      Iterate(range[i]);
      if (CycleFound())
        return;
    }
  }
}

bool CycleDetection::CycleFound() const {
  return cycle_start_ != nullptr;
}

void CycleDetection::Iterate(const Node* node) {
  auto iter = node_state_.try_emplace(node);

  if (!iter.second) {
    // node already exist

    if (iter.first->second) {
      // Node is already on the current path, cycle detected.
      cycle_start_ = node;
      cycle_.push_back(node);
      return;
    } else {
      // Skip nodes already fully explored via another path. If no cycle was
      // found before, none will be found now.
      return;
    }
  }

  // Mark the node as "on the path". The guard resets the flag when this
  // function returns, marking the node as fully explored.
  SafePathGuard path_guard(iter.first->second);

  for (const Edge* edge : node->out_edges()) {
    for (const Node* next : edge->outputs_) {
      Iterate(next);
      if (CycleFound()) {
        if (cycle_complete_)
          return; // The cycle is already complete.

        if (node == cycle_start_) {
          // Reached the node that closes the cycle.
          cycle_complete_ = true;
          return;
        }

        // `node` lies on the path between the cycle start and the detection
        // point, so it belongs to the cycle.
        cycle_.push_back(node);
        return;
      }
    }
  }
}

}  // namespace

Plan::Plan(Builder* builder)
  : builder_(builder)
  , command_edges_(0)
  , wanted_edges_(0)
{}

void Plan::Reset() {
  command_edges_ = 0;
  wanted_edges_ = 0;
  ready_.clear();
  want_.clear();
}

bool Plan::AddTarget(const Node* target, string* err) {
  targets_.push_back(target);
  return AddSubTarget(target, NULL, err, NULL);
}

bool Plan::AddSubTarget(const Node* node, const Node* dependent, string* err,
                        set<Edge*>* added_edges) {
  Edge* edge = node->in_edge();
  if (!edge) {
     // Leaf node, this can be either a regular input from the manifest
     // (e.g. a source file), or an implicit input from a depfile or dyndep
     // file. In the first case, a dirty flag means the file is missing,
     // and the build should stop. In the second, do not do anything here
     // since there is no producing edge to add to the plan.
     if (node->dirty() && !node->generated_by_dep_loader()) {
       string referenced;
       if (dependent)
         referenced = ", needed by '" + dependent->path() + "',";
       *err = "'" + node->path() + "'" + referenced +
              " missing and no known rule to make it";
     }
     return false;
  }

  if (edge->outputs_ready())
    return false;  // Don't need to do anything.

  // If an entry in want_ does not already exist for edge, create an entry which
  // maps to kWantNothing, indicating that we do not want to build this entry itself.
  auto want_ins = want_.emplace(edge, kWantNothing);
  Want& want = want_ins.first->second;

  if (added_edges && want == kWantToFinish)
    return false;  // Don't need to do anything with already-scheduled edge.

  // If we do need to build edge and we haven't already marked it as wanted,
  // mark it now.
  if (node->dirty() && want == kWantNothing) {
    want = kWantToStart;
    EdgeWanted(edge);
  }

  if (added_edges)
    added_edges->insert(edge);

  if (!want_ins.second)
    return true;  // We've already processed the inputs.

  for (vector<Node*>::iterator i = edge->inputs_.begin();
       i != edge->inputs_.end(); ++i) {
    if (!AddSubTarget(*i, node, err, added_edges) && !err->empty())
      return false;
  }

  return true;
}

void Plan::EdgeWanted(const Edge* edge) {
  ++wanted_edges_;
  if (!edge->is_phony()) {
    ++command_edges_;
    if (builder_)
      builder_->status_->EdgeAddedToPlan(edge);
  }
}

Edge* Plan::FindWork() {
  if (ready_.empty())
    return NULL;

  Edge* work = ready_.top();

  // If jobserver mode is enabled, try to acquire a token first,
  // and return null in case of failure.
  if (builder_ && builder_->jobserver_.get()) {
    work->job_slot_ = builder_->jobserver_->TryAcquire();
    if (!work->job_slot_.IsValid())
      return nullptr;
  }

  ready_.pop();
  return work;
}

void Plan::ScheduleWork(WantMap::iterator want_e) {
  if (want_e->second == kWantToFinish) {
    // This edge has already been scheduled.  We can get here again if an edge
    // and one of its dependencies share an order-only input, or if a node
    // duplicates an out edge (see https://github.com/ninja-build/ninja/pull/519).
    // Avoid scheduling the work again.
    return;
  }
  assert(want_e->second == kWantToStart);
  want_e->second = kWantToFinish;

  Edge* edge = want_e->first;
  Pool* pool = edge->pool();
  if (pool->ShouldDelayEdge()) {
    pool->DelayEdge(edge);
    pool->RetrieveReadyEdges(&ready_);
  } else {
    pool->EdgeScheduled(*edge);
    ready_.push(edge);
  }
}

bool Plan::EdgeFinished(Edge* edge, EdgeResult result, string* err) {
  WantMap::iterator e = want_.find(edge);
  assert(e != want_.end());
  bool directly_wanted = e->second != kWantNothing;

  // See if this job frees up any delayed jobs.
  if (directly_wanted)
    edge->pool()->EdgeFinished(*edge);
  edge->pool()->RetrieveReadyEdges(&ready_);

  // Release job slot if needed.
  if (builder_ && builder_->jobserver_.get())
    builder_->jobserver_->Release(std::move(edge->job_slot_));

  // The rest of this function only applies to successful commands.
  if (result != kEdgeSucceeded)
    return true;

  if (directly_wanted)
    --wanted_edges_;
  want_.erase(e);
  edge->outputs_ready_ = true;

  // Load dyndep info provided by this edge's outputs.
  if (builder_ && !builder_->LoadDyndeps(edge, err)) {
    return false;
  }

  // Check off any nodes we were waiting for with this edge.
  for (vector<Node*>::iterator o = edge->outputs_.begin();
       o != edge->outputs_.end(); ++o) {
    if (!NodeFinished(*o, err))
      return false;
  }
  return true;
}

bool Plan::NodeFinished(Node* node, string* err) {
  // See if we we want any edges from this node.
  for (vector<Edge*>::const_iterator oe = node->out_edges().begin();
       oe != node->out_edges().end(); ++oe) {
    WantMap::iterator want_e = want_.find(*oe);
    if (want_e == want_.end())
      continue;

    // See if the edge is now ready.
    if (!EdgeMaybeReady(want_e, err))
      return false;
  }
  return true;
}

bool Plan::EdgeMaybeReady(WantMap::iterator want_e, string* err) {
  Edge* edge = want_e->first;
  if (edge->AllInputsReady()) {
    if (want_e->second != kWantNothing) {
      ScheduleWork(want_e);
    } else {
      // We do not need to build this edge, but we might need to build one of
      // its dependents.
      if (!EdgeFinished(edge, kEdgeSucceeded, err))
        return false;
    }
  }
  return true;
}

bool Plan::CleanNode(DependencyScan* scan, Node* node,
                     std::vector<Node*>* validation_nodes,
                     std::vector<EdgeInputsRange>* cycle_detection_nodes,
                     string* err) {
  using SkipEdge = DependencyScan::SkipEdge;
  using CleanEdge = DependencyScan::CleanEdge;
  using DirtyEdge = DependencyScan::DirtyEdge;
  const bool dirty_init = node->dirty();
  node->set_dirty(false);

  // Index access used: iterators may be invalidated.
  const size_t size = node->out_edges().size();
  for (size_t out_index = 0; out_index < size; ++out_index) {
    Edge* out_edge = node->out_edges()[out_index];

    // explanations for nodes' outputs are obsolete
    scan->RemoveExplanations(out_edge);

    // Don't process edges that we don't actually want.
    WantMap::iterator want_e = want_.find(out_edge);
    if (want_e == want_.end() || want_e->second == kWantNothing)
      continue;

    // Don't attempt to clean an edge if it failed to load deps.
    if (out_edge->deps_missing_)
      continue;

    // If all non-order-only inputs for this edge are now clean,
    // we might have changed the dirty state of the outputs.
    vector<Node*>::iterator
        begin = out_edge->inputs_.begin(),
        end = out_edge->inputs_.end() - out_edge->order_only_deps_;
    if (none_of(begin, end, [](const Node* i) { return i->dirty(); })) {
      // Recompute most_recent_input.
      const Node* most_recent_input = nullptr;
      for (vector<Node*>::iterator i = begin; i != end; ++i) {
        if (!most_recent_input || (*i)->mtime() > most_recent_input->mtime())
          most_recent_input = *i;
      }

      auto dirty_state = scan->RecomputeDirtyRestatInput(
          out_edge, most_recent_input, validation_nodes, cycle_detection_nodes,
          err);
      if (!dirty_state)
        return false;

      // Failed to load dependency info
      // Don't attempt to clean an edge if it failed to load deps.
      if (std::holds_alternative<SkipEdge>(*dirty_state))
        continue;

      // Now, this edge is dirty if any of the outputs or newly added inputs are
      // dirty. If the edge isn't dirty, clean the outputs and mark the edge as
      // not wanted.
      if (std::holds_alternative<CleanEdge>(*dirty_state)) {
        // remove 'out_edge' and its input edges from build plan

        for (auto o : out_edge->outputs_) {
          if (!CleanNode(scan, o, validation_nodes, cycle_detection_nodes, err))
            return false;
        }

        want_e = want_.find(out_edge);
        if (want_e != want_.end())
          want_e->second = kWantNothing;
        --wanted_edges_;
        if (!out_edge->is_phony()) {
          --command_edges_;
          if (builder_)
            builder_->status_->EdgeRemovedFromPlan(out_edge);
        }
      } else {
        assert(std::holds_alternative<DirtyEdge>(*dirty_state));

        // 'out_edge' is not removed, preserve dirty state of node
        node->set_dirty(dirty_init);

        // add newly added input edges of 'out_egde' to build-plan.
        const EdgeInputsRange& new_deps =
            std::get<DirtyEdge>(*dirty_state).edge_inputs_range_;
        if (!AddInputTargets(new_deps, err))
          return false;
      }
    }
  }
  return true;
}

bool Plan::AddInputTargets(const EdgeInputsRange& new_inputs,
                           std::string* err) {
  std::set<Edge*> inputs_walk;
  for (size_t i = 0; i < new_inputs.size(); ++i) {
    if (!AddSubTarget(new_inputs[i], nullptr, err, &inputs_walk) &&
        !err->empty())
      return false;
  }

  // See if any encountered edges are now ready.
  for (auto dep : inputs_walk) {
    WantMap::iterator want_e = want_.find(dep);
    if (want_e == want_.end())
      continue;
    if (!EdgeMaybeReady(want_e, err))
      return false;
  }
  return true;
}

bool Plan::CleanNode(DependencyScan* scan, Node* node, string* err) {
  std::vector<Node*> validation_nodes;
  std::vector<EdgeInputsRange> cycle_detection_nodes;
  if (!CleanNode(scan, node, &validation_nodes, &cycle_detection_nodes, err))
    return false;

  // check for a cycle.
  const std::vector<const Node*> cycle =
      CycleDetection::GetCycle(cycle_detection_nodes);
  if (!cycle.empty()) {
    // cycle detected

    std::string_view output_node = [node]() -> std::string_view {
      if (!node->out_edges().empty() &&
          !node->out_edges().front()->outputs_.empty())
        return node->out_edges().front()->outputs_.front()->path();
      else
        return "internal error";  // should never apply
    }();

    // prepare error message
    std::stringstream err_stream(*err);
    err_stream << "dependency cycle: ";

    for (auto it = cycle.begin(); it != cycle.end(); ++it) {
      err_stream << "'" << (*it)->path() << "' -> ";
    }
    err_stream << "'" << cycle.front()->path() << "'"
               << "\nDetected after loading depfile for output '" << output_node
               << "' due to restat input '" << node->path() << "'";

    *err = err_stream.str();

    return false;
  }

  // Add any validation nodes as new top level targets.
  return AddValidationNodes(validation_nodes, err);
}

bool Plan::AddValidationNodes(std::vector<Node*>& validation_nodes,
                              std::string* err) {
  for (auto v : validation_nodes) {
    if (Edge* in_edge = v->in_edge()) {
      if (!in_edge->outputs_ready() && !AddTarget(v, err)) {
        return false;
      }
    }
  }
  return true;
}

bool Plan::DyndepsLoaded(DependencyScan* scan,
                         const std::vector<Node*>& dyndep_nodes,
                         const std::unordered_map<Edge*, Dyndeps>& dyndep_edges,
                         std::string* err) {
  // Recompute the dirty state of all our direct and indirect dependents now
  // that our dyndep information has been loaded.
  if (!RefreshDyndepDependents(scan, dyndep_nodes, err))
    return false;

  // We loaded dyndep information for those out_edges of the dyndep nodes that
  // specify one of them in a dyndep binding, but they may not be in the plan.
  // Starting with those already in the plan, walk newly-reachable portion
  // of the graph through the dyndep-discovered dependencies.

  // Find edges in the the build plan for which we have new dyndep info.
  std::vector<std::unordered_map<Edge*, Dyndeps>::const_iterator> dyndep_roots;
  for (std::unordered_map<Edge*, Dyndeps>::const_iterator oe =
           dyndep_edges.begin();
       oe != dyndep_edges.end(); ++oe) {
    Edge* edge = oe->first;

    // If the edge outputs are ready we do not need to consider it here.
    if (edge->outputs_ready())
      continue;

    WantMap::iterator want_e = want_.find(edge);

    // If the edge has not been encountered before then nothing already in the
    // plan depends on it so we do not need to consider the edge yet either.
    if (want_e == want_.end())
      continue;

    // This edge is already in the plan so queue it for the walk.
    dyndep_roots.push_back(oe);
  }

  // Walk dyndep-discovered portion of the graph to add it to the build plan.
  std::set<Edge*> dyndep_walk;
  for (std::vector<std::unordered_map<Edge*, Dyndeps>::const_iterator>::iterator
           oei = dyndep_roots.begin();
       oei != dyndep_roots.end(); ++oei) {
    std::unordered_map<Edge*, Dyndeps>::const_iterator oe = *oei;
    for (vector<Node*>::const_iterator i = oe->second.implicit_inputs_.begin();
         i != oe->second.implicit_inputs_.end(); ++i) {
      if (!AddSubTarget(*i, oe->first->outputs_[0], err, &dyndep_walk) &&
          !err->empty())
        return false;
    }
  }

  // Add dyndep node out edges that are in the plan (just as
  // Plan::NodeFinished would have without taking the dyndep code path).
  for (Node* node : dyndep_nodes) {
    for (vector<Edge*>::const_iterator oe = node->out_edges().begin();
         oe != node->out_edges().end(); ++oe) {
      WantMap::iterator want_e = want_.find(*oe);
      if (want_e == want_.end())
        continue;
      dyndep_walk.insert(want_e->first);
    }
  }

  // See if any encountered edges are now ready.
  for (set<Edge*>::iterator wi = dyndep_walk.begin();
       wi != dyndep_walk.end(); ++wi) {
    WantMap::iterator want_e = want_.find(*wi);
    if (want_e == want_.end())
      continue;
    if (!EdgeMaybeReady(want_e, err))
      return false;
  }

  return true;
}

bool Plan::RefreshDyndepDependents(DependencyScan* scan,
                                   const std::vector<Node*>& dyndep_nodes,
                                   string* err) {
  // Collect the transitive closure of dependents and mark their edges
  // as not yet visited by RecomputeDirty.
  set<Node*> dependents;
  for (Node* node : dyndep_nodes) {
    UnmarkDependents(node, &dependents);
  }

  // Update the dirty state of all dependents and check if their edges
  // have become wanted.
  for (set<Node*>::iterator i = dependents.begin();
       i != dependents.end(); ++i) {
    Node* n = *i;

    // Check if this dependent node is now dirty.  Also checks for new cycles.
    std::vector<Node*> validation_nodes;
    if (!scan->RecomputeDirty(n, &validation_nodes, err))
      return false;

    // Add any validation nodes found during RecomputeDirty as new top level
    // targets.
    if (!AddValidationNodes(validation_nodes, err))
      return false;

    if (!n->dirty())
      continue;

    // This edge was encountered before.  However, we may not have wanted to
    // build it if the outputs were not known to be dirty.  With dyndep
    // information an output is now known to be dirty, so we want the edge.
    Edge* edge = n->in_edge();
    assert(edge && !edge->outputs_ready());
    WantMap::iterator want_e = want_.find(edge);
    assert(want_e != want_.end());
    if (want_e->second == kWantNothing) {
      want_e->second = kWantToStart;
      EdgeWanted(edge);
    }
  }
  return true;
}

void Plan::UnmarkDependents(const Node* node, set<Node*>* dependents) {
  for (vector<Edge*>::const_iterator oe = node->out_edges().begin();
       oe != node->out_edges().end(); ++oe) {
    Edge* edge = *oe;

    WantMap::iterator want_e = want_.find(edge);
    if (want_e == want_.end())
      continue;

    if (edge->mark_ != Edge::VisitNone) {
      edge->mark_ = Edge::VisitNone;
      for (vector<Node*>::iterator o = edge->outputs_.begin();
           o != edge->outputs_.end(); ++o) {
        if (dependents->insert(*o).second)
          UnmarkDependents(*o, dependents);
      }
    }
  }
}

namespace {

// Heuristic for edge priority weighting.
// Phony edges are free (0 cost), all other edges are weighted by their
// previous elapsed time if available
int64_t EdgeWeightHeuristic(Edge *edge) {
  int64_t prev_elapsed_time_millis =
    edge->prev_elapsed_time_millis < 0 ? 1 : edge->prev_elapsed_time_millis;
  return edge->is_phony() ? 0 : prev_elapsed_time_millis;
}

}  // namespace

void Plan::ComputeCriticalPath() {
  METRIC_RECORD("ComputeCriticalPath");

  // Convenience class to perform a topological sort of all edges
  // reachable from a set of unique targets. Usage is:
  //
  // 1) Create instance.
  //
  // 2) Call VisitTarget() as many times as necessary.
  //    Note that duplicate targets are properly ignored.
  //
  // 3) Call result() to get a sorted list of edges,
  //    where each edge appears _after_ its parents,
  //    i.e. the edges producing its inputs, in the list.
  //
  struct TopoSort {
    void VisitTarget(const Node* target) {
      Edge* producer = target->in_edge();
      if (producer && !producer->outputs_ready())
        Visit(producer);
    }

    const std::vector<Edge*>& result() const { return sorted_edges_; }

   private:
    // Implementation note:
    //
    // This is the regular depth-first-search algorithm described
    // at https://en.wikipedia.org/wiki/Topological_sorting, except
    // that:
    //
    // - Edges are appended to the end of the list, for performance
    //   reasons. Hence the order used in result().
    //
    // - Since the graph cannot have any cycles, temporary marks
    //   are not necessary, and a simple set is used to record
    //   which edges have already been visited.
    //
    // - Edges whose outputs are ready are skipped. Since an edge is only ready
    //   if all of its inputs are, none of them are scheduled by default (and
    //   while dyndeps could change the state of a ready edge during the build,
    //   this doesn't matter for computing the weights). This avoids walking the
    //   clean parts of the graph, including any inputs loaded from the deps
    //   log.
    //
    void Visit(Edge* edge) {
      auto insertion = visited_set_.emplace(edge);
      if (!insertion.second)
        return;

      for (const Node* input : edge->inputs_) {
        Edge* producer = input->in_edge();
        if (producer && !producer->outputs_ready())
          Visit(producer);
      }
      sorted_edges_.push_back(edge);
    }

    std::unordered_set<Edge*> visited_set_;
    std::vector<Edge*> sorted_edges_;
  };

  TopoSort topo_sort;
  for (const Node* target : targets_) {
    topo_sort.VisitTarget(target);
  }

  const auto& sorted_edges = topo_sort.result();

  // First, reset all weights to 1.
  for (Edge* edge : sorted_edges)
    edge->set_critical_path_weight(EdgeWeightHeuristic(edge));

  // Second propagate / increment weights from
  // children to parents. Scan the list
  // in reverse order to do so.
  for (auto reverse_it = sorted_edges.rbegin();
       reverse_it != sorted_edges.rend(); ++reverse_it) {
    Edge* edge = *reverse_it;
    int64_t edge_weight = edge->critical_path_weight();

    for (const Node* input : edge->inputs_) {
      Edge* producer = input->in_edge();
      if (!producer || producer->outputs_ready())
        continue;

      int64_t producer_weight = producer->critical_path_weight();
      int64_t candidate_weight = edge_weight + EdgeWeightHeuristic(producer);
      if (candidate_weight > producer_weight)
        producer->set_critical_path_weight(candidate_weight);
    }
  }
}

void Plan::ScheduleInitialEdges() {
  // Add ready edges to queue.
  assert(ready_.empty());
  std::set<Pool*> pools;

  for (WantMap::iterator it = want_.begin(), end = want_.end(); it != end; ++it) {
    Edge* edge = it->first;
    Plan::Want want = it->second;
    if (want == kWantToStart && edge->AllInputsReady()) {
      Pool* pool = edge->pool();
      if (pool->ShouldDelayEdge()) {
        pool->DelayEdge(edge);
        pools.insert(pool);
      } else {
        ScheduleWork(it);
      }
    }
  }

  // Call RetrieveReadyEdges only once at the end so higher priority
  // edges are retrieved first, not the ones that happen to be first
  // in the want_ map.
  for (std::set<Pool*>::iterator it=pools.begin(),
           end = pools.end(); it != end; ++it) {
    (*it)->RetrieveReadyEdges(&ready_);
  }
}

void Plan::PrepareQueue() {
  ComputeCriticalPath();
  ScheduleInitialEdges();
}

void Plan::Dump() const {
  printf("pending: %d\n", (int)want_.size());
  for (WantMap::const_iterator e = want_.begin(); e != want_.end(); ++e) {
    if (e->second != kWantNothing)
      printf("want ");
    e->first->Dump();
  }
  printf("ready: %d\n", (int)ready_.size());
}

Builder::Builder(State* state, const BuildConfig& config, BuildLog* build_log,
                 DepsLog* deps_log, DiskInterface* disk_interface,
                 Status* status, int64_t start_time_millis)
    : state_(state), config_(config), plan_(this), status_(status),
      start_time_millis_(start_time_millis), disk_interface_(disk_interface),
      explanations_(g_explaining ? new Explanations(status) : nullptr),
      scan_(state, build_log, deps_log, disk_interface,
            &config_.depfile_parser_options, explanations_.get()) {
  lock_file_path_ = config.ninja_names ? ".ninja_lock" : ".shuriken_lock";
  string build_dir = state_->bindings_.LookupVariable("builddir");
  if (!build_dir.empty())
    lock_file_path_ = build_dir + "/" + lock_file_path_;
  status_->SetExplanations(explanations_.get());
}

Builder::~Builder() {
  Cleanup();
  status_->SetExplanations(nullptr);
}

void Builder::Cleanup() {
  if (command_runner_.get()) {
    vector<Edge*> active_edges = command_runner_->GetActiveEdges();
    command_runner_->Abort();

    for (vector<Edge*>::iterator e = active_edges.begin();
         e != active_edges.end(); ++e) {
      string depfile = (*e)->GetUnescapedDepfile();
      for (vector<Node*>::iterator o = (*e)->outputs_.begin();
           o != (*e)->outputs_.end(); ++o) {
        // Only delete this output if it was actually modified.  This is
        // important for things like the generator where we don't want to
        // delete the manifest file if we can avoid it.  But if the rule
        // uses a depfile, always delete.  (Consider the case where we
        // need to rebuild an output because of a modified header file
        // mentioned in a depfile, and the command touches its depfile
        // but is interrupted before it touches its output file.)
        string err;
        TimeStamp new_mtime = disk_interface_->Stat((*o)->path(), &err);
        if (new_mtime == -1)  // Log and ignore Stat() errors.
          status_->Error("%s", err.c_str());
        if (!depfile.empty() || (*o)->mtime() != new_mtime)
          disk_interface_->RemoveFile((*o)->path());
      }
      if (!depfile.empty())
        disk_interface_->RemoveFile(depfile);
    }
  }

  string err;
  if (disk_interface_->Stat(lock_file_path_, &err) > 0)
    disk_interface_->RemoveFile(lock_file_path_);
}

bool Builder::PreStatTargets(const std::vector<Node*>& targets, string* err) {
  if (!config_.parallel_stat)
    return true;
  return scan_.PreStatTargets(targets, err);
}

bool Builder::TryCacheHit(Edge* edge, bool* fatal_err, string* err) {
  *fatal_err = false;
  if (!action_cache_ || !action_cache_->enabled() || config_.dry_run)
    return false;
  if (!shuriken::LocalActionCache::IsEdgeCacheable(edge))
    return false;

  // Taken before looking at any input, so that later edits are noticed by the
  // next build even though they are older than the restored outputs.
  std::string now_err;
  const TimeStamp lookup_time = FilesystemNow(&now_err);
  if (lookup_time == 0)
    return false;

  std::string cmd = edge->EvaluateCommand(true);
  uint64_t cmd_hash = BuildLog::LogEntry::HashCommand(cmd);
  shuriken::simd::Digest128 action_key;
  std::string key_err;
  if (!action_cache_->ComputeActionKey(edge, cmd_hash, content_digest_log_,
                                       disk_interface_, &action_key, &key_err)) {
    return false;
  }

  int64_t start_ms = GetTimeMillis() - start_time_millis_;
  std::vector<shuriken::LocalActionCache::FileState> restored_deps;
  std::string output;
  int64_t saved_ms = 0;
  std::string restore_err;
  if (!action_cache_->LookupAndRestore(edge, action_key, disk_interface_,
                                       content_digest_log_, &restored_deps,
                                       &output, &saved_ms, &restore_err)) {
    return false;
  }

  int64_t end_ms = GetTimeMillis() - start_time_millis_;
  status_->BuildEdgeStarted(edge, start_ms);
  status_->BuildEdgeFinished(edge, start_ms, end_ms, ExitSuccess, output);
  if (tracer_)
    tracer_->RecordEdge(edge, start_ms, end_ms, /*cache_hit=*/true);

  if (!plan_.EdgeFinished(edge, Plan::kEdgeSucceeded, err)) {
    *fatal_err = true;
    return false;
  }

  if (scan_.build_log()) {
    if (!scan_.build_log()->RecordCommand(edge, static_cast<int>(start_ms),
                                          static_cast<int>(end_ms),
                                          lookup_time)) {
      *err = string("Error writing to build log: ") + strerror(errno);
      *fatal_err = true;
      return false;
    }
  }

  std::vector<Node*> dep_nodes;
  std::vector<TimeStamp> dep_mtimes;
  dep_nodes.reserve(restored_deps.size());
  dep_mtimes.reserve(restored_deps.size());
  for (const auto& dep : restored_deps) {
    dep_nodes.push_back(state_->GetNode(dep.path, 0));
    dep_mtimes.push_back(dep.mtime);
  }
  if (!edge->GetBinding("deps").empty() && scan_.deps_log()) {
    for (Node* o : edge->outputs_) {
      TimeStamp dm = disk_interface_->Stat(o->path(), err);
      if (dm == -1) {
        *fatal_err = true;
        return false;
      }
      if (!scan_.deps_log()->RecordDeps(o, dm, dep_nodes)) {
        *err = string("Error writing to deps log: ") + strerror(errno);
        *fatal_err = true;
        return false;
      }
    }
  }
  RecordContents(edge, dep_nodes, &dep_mtimes, lookup_time, nullptr, 0);
  return true;
}

TimeStamp Builder::FilesystemNow(string* err) {
  disk_interface_->WriteFile(lock_file_path_, ".", false);
  // It's necessary to write at least one byte to the lock file because
  // otherwise, certain filesystems (e.g. tmpfs on macOS; AWS FSx mounted
  // via NFS) expose a bug in their fopen() implementations where they
  // fail to update the lock file's mtime. (POSIX requires that fopen()
  // update the file's mtime when the mode is "wb".)
  TimeStamp now = disk_interface_->Stat(lock_file_path_, err);
  return now == -1 ? 0 : now;
}

void Builder::RecordContents(const Edge* edge,
                             const std::vector<Node*>& deps_nodes,
                             const std::vector<TimeStamp>* deps_mtimes,
                             TimeStamp start, const std::string* store_output,
                             int64_t elapsed_ms) {
  const bool store = store_output && action_cache_ &&
                     action_cache_->enabled() && !action_cache_->read_only() &&
                     shuriken::LocalActionCache::IsEdgeCacheable(edge);
  if (!store && !content_digest_log_)
    return;

  typedef std::vector<shuriken::ContentDigestLog::FileState> FileStates;
  // Fails if a file is missing or may have changed after the command read it.
  auto add_input = [&](const Node* node, TimeStamp mtime, FileStates* states) {
    if (mtime <= 0 || mtime >= start)
      return false;
    states->push_back({ node->path(), mtime });
    return true;
  };
  auto stat = [&](const Node* node) {
    std::string stat_err;
    return disk_interface_->Stat(node->path(), &stat_err);
  };

  FileStates manifest_inputs;
  bool manifest_known = true;
  const size_t manifest_input_count = edge->inputs_.size() -
                                      edge->order_only_deps_ -
                                      edge->loaded_deps_;
  for (size_t i = 0; manifest_known && i < manifest_input_count; ++i) {
    manifest_known = add_input(edge->inputs_[i], stat(edge->inputs_[i]),
                               &manifest_inputs);
  }

  // Headers in a depfile without `deps` are only read by the next build.
  bool all_known = manifest_known && (!edge->GetBinding("deps").empty() ||
                                      edge->GetUnescapedDepfile().empty());
  FileStates deps;
  for (size_t i = 0; all_known && i < deps_nodes.size(); ++i) {
    all_known = add_input(deps_nodes[i],
                          deps_mtimes ? (*deps_mtimes)[i] : stat(deps_nodes[i]),
                          &deps);
  }

  if (content_digest_log_) {
    FileStates outputs;
    for (const Node* o : edge->outputs_)
      outputs.push_back({ o->path(), stat(o) });
    FileStates all_inputs = manifest_inputs;
    all_inputs.insert(all_inputs.end(), deps.begin(), deps.end());
    content_digest_log_->RecordEdgeInputs(
        outputs, manifest_known ? &manifest_inputs : nullptr,
        all_known ? &all_inputs : nullptr);
  }

  if (!store || !all_known)
    return;
  // Failing to store is not an error; the edge is simply not cached.
  std::string store_err;
  shuriken::simd::Digest128 key;
  const uint64_t cmd_hash =
      BuildLog::LogEntry::HashCommand(edge->EvaluateCommand(true));
  if (action_cache_->ComputeActionKey(edge, cmd_hash, content_digest_log_,
                                      disk_interface_, &key, &store_err)) {
    action_cache_->Store(edge, key, deps, *store_output, elapsed_ms,
                         content_digest_log_, &store_err);
  }
}

Node* Builder::AddTarget(const string& name, string* err) {
  Node* node = state_->LookupNode(name);
  if (!node) {
    *err = "unknown target: '" + name + "'";
    return NULL;
  }
  if (!AddTarget(node, err))
    return NULL;
  return node;
}

bool Builder::AddTarget(Node* target, string* err) {
  std::vector<Node*> validation_nodes;
  if (!scan_.RecomputeDirty(target, &validation_nodes, err))
    return false;

  Edge* in_edge = target->in_edge();
  if (!in_edge || !in_edge->outputs_ready()) {
    if (!plan_.AddTarget(target, err)) {
      return false;
    }
  }

  // Also add any validation nodes found during RecomputeDirty as top level
  // targets.
  for (std::vector<Node*>::iterator n = validation_nodes.begin();
       n != validation_nodes.end(); ++n) {
    if (Edge* validation_in_edge = (*n)->in_edge()) {
      if (!validation_in_edge->outputs_ready() &&
          !plan_.AddTarget(*n, err)) {
        return false;
      }
    }
  }

  return true;
}

bool Builder::AlreadyUpToDate() const {
  return !plan_.more_to_do();
}

ExitStatus Builder::Build(string* err) {
  assert(!AlreadyUpToDate());
  plan_.PrepareQueue();

  int pending_commands = 0;
  int failures_allowed = config_.failures_allowed;

  // Set up the command runner if we haven't done so already.
  if (!command_runner_.get()) {
    if (config_.dry_run)
      command_runner_.reset(new DryRunCommandRunner);
    else
      command_runner_.reset(CommandRunner::factory(config_, jobserver_.get()));
    ;
  }

  // We are about to start the build process.
  status_->BuildStarted();

  // This main loop runs the entire build process.
  // It is structured like this:
  // First, we attempt to start as many commands as allowed by the
  // command runner.
  // Second, we attempt to wait for / reap the next finished command.
  while (plan_.more_to_do()) {
    // See if we can start any more commands.
    if (failures_allowed) {
      size_t capacity = shuriken::ApplyMemoryPressureCap(
          command_runner_->CanRunMore(), pending_commands,
          config_.min_free_mem_bytes);
      while (capacity > 0) {
        Edge* edge = plan_.FindWork();
        if (!edge)
          break;

        if (edge->GetBindingBool("generator")) {
          scan_.build_log()->Close();
        }

        // Shuriken: Attempt Local CAS Action Cache hit before spawning process.
        if (!edge->is_phony()) {
          bool cache_fatal = false;
          if (TryCacheHit(edge, &cache_fatal, err)) {
            continue;
          }
          if (cache_fatal) {
            Cleanup();
            status_->BuildFinished();
            return ExitFailure;
          }
        }

        if (!StartEdge(edge, err)) {
          Cleanup();
          status_->BuildFinished();
          return ExitFailure;
        }

        if (edge->is_phony()) {
          if (!plan_.EdgeFinished(edge, Plan::kEdgeSucceeded, err)) {
            Cleanup();
            status_->BuildFinished();
            return ExitFailure;
          }
        } else {
          ++pending_commands;

          --capacity;

          // Re-evaluate capacity (including live memory pressure).
          size_t current_capacity = shuriken::ApplyMemoryPressureCap(
              command_runner_->CanRunMore(), pending_commands,
              config_.min_free_mem_bytes);
          if (current_capacity < capacity)
            capacity = current_capacity;
        }
      }

       // We are finished with all work items and have no pending
       // commands. Therefore, break out of the main loop.
       if (pending_commands == 0 && !plan_.more_to_do()) break;
    }

    // See if we can reap any finished commands.
    if (pending_commands) {
      // Tell command runner that if jobserver tokens become available while
      // waiting, it should notify us - but only if we have more work to do.
      const bool watch_jobserver = plan_.work_ready();
      BuildResult result =
          command_runner_->WaitForCommandOrJobserverToken(watch_jobserver);

      if (result.finished()) {
        // Shouldn't be possible, since we assumed that there
        // are still pending commands
        Fatal("internal error");
      }

      if (result.interrupted() || result.exit_status() == ExitInterrupted) {
        Cleanup();
        status_->BuildFinished();
        *err = "interrupted by user";
        return result.exit_status();
      } else if (result.command_completed()) {
        // We know that the result is from a completed command
        BuildResult::CommandCompleted& cc = result.GetCommandCompleted();
        --pending_commands;
        bool command_finished = FinishCommand(cc, err);
        SetFailureCode(result.exit_status());
        if (!command_finished) {
          Cleanup();
          status_->BuildFinished();
          if (result.success()) {
            // If the command pretend succeeded, the status wasn't set to a
            // proper exit code, so we set it to ExitFailure.
            cc.status = ExitFailure;
            SetFailureCode(result.exit_status());
          }
          return result.exit_status();
        }

        if (!result.success()) {
          if (failures_allowed)
            failures_allowed--;
        }
      } else if (result.jobserver_token_available()) {
        // Note: currently we only react to jobserver tokens availability
        // on non-Windows platforms.

        // Jobserver token is available; start main loop over to try to
        // acquire jobserver token.
        continue;
      } else {
        // Should be unreachable
        Fatal("internal bug: unexpected BuildResult state");
      }

      // We made some progress; start the main loop over.
      continue;
    }

    // If we get here, we cannot make any more progress.
    status_->BuildFinished();
    if (failures_allowed == 0) {
      if (config_.failures_allowed > 1)
        *err = "subcommands failed";
      else
        *err = "subcommand failed";
    } else if (failures_allowed < config_.failures_allowed)
      *err = "cannot make progress due to previous errors";
    else
      *err = "stuck [this is a bug]";

    return GetExitCode();
  }

  status_->BuildFinished();
  return ExitSuccess;
}

bool Builder::StartEdge(Edge* edge, string* err) {
  METRIC_RECORD("StartEdge");
  if (edge->is_phony())
    return true;

  int64_t start_time_millis = GetTimeMillis() - start_time_millis_;
  running_edges_.insert(make_pair(edge, start_time_millis));

  status_->BuildEdgeStarted(edge, start_time_millis);

  TimeStamp build_start = config_.dry_run ? 0 : -1;

  // Create directories necessary for outputs and remember the current
  // filesystem mtime to record later
  // XXX: this will block; do we care?
  for (vector<Node*>::iterator o = edge->outputs_.begin();
       o != edge->outputs_.end(); ++o) {
    if (!disk_interface_->MakeDirs((*o)->path()))
      return false;
    if (build_start == -1)
      build_start = FilesystemNow(err);
  }

  edge->command_start_time_ = build_start;

  if (action_cache_ && action_cache_->allow_hardlink() && !config_.dry_run) {
    for (const Node* o : edge->outputs_)
      shuriken::LocalActionCache::DetachHardlink(o->path());
  }

  // Create depfile directory if needed.
  // XXX: this may also block; do we care?
  std::string depfile = edge->GetUnescapedDepfile();
  if (!depfile.empty() && !disk_interface_->MakeDirs(depfile))
    return false;

  // Create response file, if needed
  // XXX: this may also block; do we care?
  string rspfile = edge->GetUnescapedRspfile();
  if (!rspfile.empty()) {
    string content = edge->GetBinding("rspfile_content");
    if (!disk_interface_->WriteFile(rspfile, content, true))
      return false;
  }

  // start command computing and run it
  if (!command_runner_->StartCommand(edge)) {
    err->assign("command '" + edge->EvaluateCommand() + "' failed.");
    return false;
  }

  return true;
}

bool Builder::FinishCommand(BuildResult::CommandCompleted& result,
                            string* err) {
  METRIC_RECORD("FinishCommand");

  Edge* edge = result.edge;

  // First try to extract dependencies from the result, if any.
  // This must happen first as it filters the command output (we want
  // to filter /showIncludes output, even on compile failure) and
  // extraction itself can fail, which makes the command fail from a
  // build perspective.
  vector<Node*> deps_nodes;
  string deps_type = edge->GetBinding("deps");
  const string deps_prefix = edge->GetBinding("msvc_deps_prefix");
  if (!deps_type.empty()) {
    string extract_err;
    if (!ExtractDeps(result, deps_type, deps_prefix, &deps_nodes,
                     &extract_err) &&
        result.success()) {
      if (!result.output.empty())
        result.output.append("\n");
      result.output.append(extract_err);
      result.status = ExitFailure;
    }
  }

  int64_t start_time_millis, end_time_millis;
  RunningEdgeMap::iterator it = running_edges_.find(edge);
  start_time_millis = it->second;
  end_time_millis = GetTimeMillis() - start_time_millis_;
  running_edges_.erase(it);

  status_->BuildEdgeFinished(edge, start_time_millis, end_time_millis,
                             result.status, result.output);
  if (tracer_)
    tracer_->RecordEdge(edge, start_time_millis, end_time_millis, /*cache_hit=*/false);

  // The rest of this function only applies to successful commands.
  if (!result.success()) {
    return plan_.EdgeFinished(edge, Plan::kEdgeFailed, err);
  }

  // Restat the edge outputs (and Shuriken automatic content-hash early cutoff).
  TimeStamp record_mtime = 0;
  if (!config_.dry_run) {
    const bool restat = edge->GetBindingBool("restat");
    const bool generator = edge->GetBindingBool("generator");
    const bool use_content_cutoff = (content_digest_log_ != nullptr);
    bool node_cleaned = false;
    record_mtime = edge->command_start_time_;

    // restat and generator rules must restat the outputs after the build
    // has finished. if record_mtime == 0, then there was an error while
    // attempting to touch/stat the temp file when the edge started and
    // we should fall back to recording the outputs' current mtime in the
    // log.
    const bool record_output_mtime = record_mtime == 0 || restat || generator;
    if (record_output_mtime || use_content_cutoff) {
      // Index access used: iterators may be invalidated.
      const size_t size = edge->outputs_.size();
      for (size_t i = 0; i < size; ++i) {
        Node* out_node = edge->outputs_[i];
        TimeStamp new_mtime = disk_interface_->Stat(out_node->path(), err);
        if (new_mtime == -1)
          return false;
        if (record_output_mtime && new_mtime > record_mtime)
          record_mtime = new_mtime;

        bool unchanged = (out_node->mtime() == new_mtime && restat);
        if (use_content_cutoff && new_mtime > 0) {
          // The recorded digest only describes the output as it was before this
          // command if it is for the version seen by the initial scan.
          shuriken::ContentDigestLog::Entry before;
          const bool known_before =
              content_digest_log_->LookupPrevious(out_node->path(), &before) &&
              before.mtime > 0 && before.mtime == out_node->mtime();
          shuriken::simd::Digest128 fresh;
          if (content_digest_log_->GetOrComputeDigest(out_node->path(),
                                                      new_mtime, &fresh) &&
              known_before && fresh == before.digest) {
            unchanged = true;
          }
        }
        if (unchanged) {
          // Output content (or restat mtime) is identical; propagate early cutoff!
          if (!plan_.CleanNode(&scan_, out_node, err))
            return false;
          node_cleaned = true;
        }
      }
    }
    if (node_cleaned) {
      record_mtime = edge->command_start_time_;
    }
  }

  if (!plan_.EdgeFinished(edge, Plan::kEdgeSucceeded, err))
    return false;

  // Delete any left over response file.
  string rspfile = edge->GetUnescapedRspfile();
  if (!rspfile.empty() && !g_keep_rsp)
    disk_interface_->RemoveFile(rspfile);

  if (scan_.build_log()) {
    if (!scan_.build_log()->RecordCommand(
            edge, static_cast<int>(start_time_millis),
            static_cast<int>(end_time_millis), record_mtime)) {
      *err = string("Error writing to build log: ") + strerror(errno);
      return false;
    }
  }

  if (!deps_type.empty() && !config_.dry_run) {
    assert(!edge->outputs_.empty() && "should have been rejected by parser");
    for (std::vector<Node*>::const_iterator o = edge->outputs_.begin();
         o != edge->outputs_.end(); ++o) {
      TimeStamp deps_mtime = disk_interface_->Stat((*o)->path(), err);
      if (deps_mtime == -1)
        return false;
      if (!scan_.deps_log()->RecordDeps(*o, deps_mtime, deps_nodes)) {
        *err = std::string("Error writing to deps log: ") + strerror(errno);
        return false;
      }
    }
  }

  if (!config_.dry_run) {
    RecordContents(edge, deps_nodes, nullptr, edge->command_start_time_,
                   &result.output, end_time_millis - start_time_millis);
  }

  return true;
}

bool Builder::ExtractDeps(BuildResult::CommandCompleted& result,
                          const string& deps_type, const string& deps_prefix,
                          vector<Node*>* deps_nodes, string* err) {
  if (deps_type == "msvc") {
    CLParser parser;
    string output;
    if (!parser.Parse(result.output, deps_prefix, &output, err))
      return false;
    result.output = output;
    for (set<string>::iterator i = parser.includes_.begin();
         i != parser.includes_.end(); ++i) {
      // ~0 is assuming that with MSVC-parsed headers, it's ok to always make
      // all backslashes (as some of the slashes will certainly be backslashes
      // anyway). This could be fixed if necessary with some additional
      // complexity in IncludesNormalize::Relativize.
      deps_nodes->push_back(state_->GetNode(*i, ~0u));
    }
  } else if (deps_type == "gcc" || deps_type == "zero") {
    string depfile = result.edge->GetUnescapedDepfile();
    if (depfile.empty()) {
      *err = string("edge with deps=") + deps_type + string(" but no depfile makes no sense");
      return false;
    }

    // Read depfile content.  Treat a missing depfile as empty.
    string content;
    switch (disk_interface_->ReadFile(depfile, &content, err)) {
    case DiskInterface::Okay:
      break;
    case DiskInterface::NotFound:
      err->clear();
      break;
    case DiskInterface::OtherError:
      return false;
    }
    if (content.empty())
      return true;

    auto add_dep = [&](StringPiece path) {
      if (IsEnvDep(path)) {
        deps_nodes->push_back(state_->GetNode(RecordEnvDep(path), 0));
        return;
      }
      uint64_t slash_bits;
      CanonicalizePath(const_cast<char*>(path.str_), &path.len_, &slash_bits);
      deps_nodes->push_back(state_->GetNode(path, slash_bits));
    };

    if (deps_type == "gcc") {
      // rustc names the variables that a crate reads while it's compiled in
      // comments: `# env-dep:NAME=value`, or without a value if it isn't set.
      const StringPiece kEnvDep("\n# env-dep:");
      for (size_t at = content.find(kEnvDep.str_, 0, kEnvDep.len_);
           at != string::npos;
           at = content.find(kEnvDep.str_, at + 1, kEnvDep.len_)) {
        const size_t start = at + kEnvDep.len_;
        const size_t end = content.find_first_of("=\r\n", start);
        add_dep("env:" + content.substr(start, end - start));
      }
      DepfileParser deps(config_.depfile_parser_options);
      if (!deps.Parse(&content, err))
        return false;

      // XXX check depfile matches expected output.
      deps_nodes->reserve(deps.ins_.size());
      for (vector<StringPiece>::iterator i = deps.ins_.begin();
           i != deps.ins_.end(); ++i)
        add_dep(*i);
    } else {
      /* deps_type == "zero" */
      const char* ptr = content.c_str();
      const char* const end = &content.back() + 1;
      while (ptr < end) {
        StringPiece piece = ptr;
        ptr += piece.size() + 1;
        add_dep(piece);
      }
    }

    if (!g_keep_depfile) {
      if (disk_interface_->RemoveFile(depfile) < 0) {
        *err = string("deleting depfile: ") + strerror(errno) + string("\n");
        return false;
      }
    }
  } else {
    Fatal("unknown deps type '%s'", deps_type.c_str());
  }

  return true;
}

bool Builder::LoadDyndeps(Edge* edge, string* err) {
  // Load the dyndep information provided by this edge's outputs.
  std::vector<Node*> dyndep_nodes;
  std::unordered_map<Edge*, Dyndeps> dyndep_edges;
  for (Node* node : edge->outputs_) {
    if (node->dyndep_pending()) {
      // Load the dyndep information provided by this now-clean node.
      DyndepFile ddf;
      if (!scan_.LoadDyndeps(node, &ddf, err)) {
        return false;
      }
      dyndep_nodes.emplace_back(node);
      dyndep_edges.insert(std::make_move_iterator(ddf.begin()),
                          std::make_move_iterator(ddf.end()));
    }
  }

  // Update the build plan to account for dyndep modifications to the graph.
  return plan_.DyndepsLoaded(&scan_, dyndep_nodes, dyndep_edges, err);
}

void Builder::SetFailureCode(ExitStatus code) {
  // ExitSuccess should not overwrite any error
  if (code != ExitSuccess) {
    exit_code_ = code;
  }
}

const Explanations* Builder::getExplanations() const {
  return explanations_.get();
}

void Builder::ClearExplanations() {
  if (explanations_)
    explanations_->clear();
}
