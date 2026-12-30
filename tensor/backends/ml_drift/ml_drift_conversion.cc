/* Copyright 2025 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include "tensor/backends/ml_drift/ml_drift_conversion.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {

namespace {

using ::ml_drift::GpuModelBuilder;

// `LRT_DECODE_DAG_AUDIT=1`: logs how much of the execution plan could run
// without an inter-op barrier. For each op, its dependency level is
// `1 + max(level of the ops producing its inputs)`. An op is barrier-free when
// it does not read any output of the op immediately before it. Reported for
// the current order and for a stable sort by level. Only read-after-write
// edges between graph ops are considered (no backend memory aliasing or
// in-place writes), so the result is an upper bound on what a concurrent
// encoder with level-boundary barriers could overlap.
void MaybeLogDagAudit(absl::Span<const graph::Operation* const> plan) {
  const char* env = std::getenv("LRT_DECODE_DAG_AUDIT");
  if (env == nullptr || env[0] == '\0' || env[0] == '0') return;
  absl::flat_hash_map<graph::Tensor, int> producer;
  std::vector<int> level(plan.size(), 0);
  std::vector<std::vector<int>> deps(plan.size());
  for (int i = 0; i < static_cast<int>(plan.size()); ++i) {
    int lvl = 0;
    for (const graph::Tensor& in : plan[i]->inputs) {
      auto it = producer.find(in);
      if (it == producer.end()) continue;
      deps[i].push_back(it->second);
      lvl = std::max(lvl, level[it->second] + 1);
    }
    level[i] = lvl;
    absl::StatusOr<std::vector<graph::Tensor>> outs =
        graph::GetOutputs(*plan[i]);
    if (!outs.ok()) continue;
    for (const graph::Tensor& out : *outs) producer[out] = i;
  }
  auto count_barrier_free = [&](const std::vector<int>& order) {
    // Track concurrent wave boundaries: an op needs a barrier iff any of its
    // dependencies was issued in the current wave (`pos[dep] >= wave_start`).
    std::vector<int> pos(plan.size(), -1);
    int free_count = 0;
    int wave_start = 0;
    for (int k = 0; k < static_cast<int>(order.size()); ++k) {
      const int op_idx = order[k];
      if (k > 0) {
        const bool needs_barrier = absl::c_any_of(
            deps[op_idx], [&](int dep) { return pos[dep] >= wave_start; });
        if (needs_barrier) {
          wave_start = k;
        } else {
          ++free_count;
        }
      }
      pos[op_idx] = k;
    }
    return free_count;
  };
  std::vector<int> order(plan.size());
  for (int i = 0; i < static_cast<int>(order.size()); ++i) order[i] = i;
  const int free_current = count_barrier_free(order);
  absl::c_stable_sort(order, [&](int a, int b) { return level[a] < level[b]; });
  int free_sorted = 0;
  int level_boundaries = 0;
  for (size_t k = 1; k < order.size(); ++k) {
    if (level[order[k]] != level[order[k - 1]]) {
      ++level_boundaries;
    } else {
      ++free_sorted;
    }
  }
  const int num_levels = plan.empty() ? 0 : *absl::c_max_element(level) + 1;
  const double denom = plan.size() > 1 ? plan.size() - 1 : 1;
  ABSL_LOG(INFO) << "LRT_DECODE_DAG_AUDIT ops=" << plan.size()
                 << " levels=" << num_levels
                 << " barrier_free_current=" << free_current << " ("
                 << 100.0 * free_current / denom << "%)"
                 << " barrier_free_level_sorted=" << free_sorted << " ("
                 << 100.0 * free_sorted / denom << "%)"
                 << " level_boundary_barriers=" << level_boundaries;
}

// Returns true when `op` is a 2-input commutative elementwise op (`Add`/`Mul`)
// whose input 0 is broadcast to the output shape while input 1 already matches
// the output shape. Visiting input 0 (broadcast) before input 1 (full-shape)
// ensures the broadcast operand is already ready when lowering swaps the
// full-shape operand into input 0 for `LinkNodes` epilogue fusion.
bool ShouldVisitInput0FirstForFusion(const graph::Operation& op) {
  if (op.inputs.size() != 2) return false;
  const absl::string_view name = op.GetName();
  if (name != "Add" && name != "Mul") return false;
  auto info0 = graph::GetInfo(op.inputs[0]);
  auto info1 = graph::GetInfo(op.inputs[1]);
  auto outs = graph::GetOutputs(op);
  if (!info0.ok() || !info1.ok() || !outs.ok() || outs->size() != 1) {
    return false;
  }
  auto out_info = graph::GetInfo((*outs)[0]);
  if (!out_info.ok()) return false;
  auto bhwc0 = ShapeToBHWC(info0->shape);
  auto bhwc1 = ShapeToBHWC(info1->shape);
  auto bhwc_out = ShapeToBHWC(out_info->shape);
  if (bhwc0.ok() && bhwc1.ok() && bhwc_out.ok()) {
    return *bhwc0 != *bhwc_out && *bhwc1 == *bhwc_out;
  }
  return info0->shape != out_info->shape && info1->shape == out_info->shape;
}

// Post-order DFS helper for `BuildMlDriftExecutionPlan`. Visits `op`'s inputs
// forward when `ShouldVisitInput0FirstForFusion` is true (and in reverse
// otherwise) so the full-shape primary operand is emitted later for `LinkNodes`
// fusion, appending `op` to `plan` once its producers are visited. Returns true
// if a cycle is encountered via `recursion_stack`.
bool VisitForMlDriftPlan(
    const graph::Operation* op,
    absl::flat_hash_set<const graph::Operation*>& visited,
    absl::flat_hash_set<const graph::Operation*>& recursion_stack,
    std::vector<const graph::Operation*>& plan) {
  if (recursion_stack.contains(op)) return true;
  if (!visited.insert(op).second) return false;
  recursion_stack.insert(op);
  const bool visit_forward = ShouldVisitInput0FirstForFusion(*op);
  const size_t n = op->inputs.size();
  for (size_t i = 0; i < n; ++i) {
    const size_t idx = visit_forward ? i : (n - 1 - i);
    auto producer = graph::GetProducer(op->inputs[idx]);
    if (producer.ok() && *producer != nullptr &&
        VisitForMlDriftPlan(producer->get(), visited, recursion_stack, plan)) {
      return true;
    }
  }
  plan.push_back(op);
  recursion_stack.erase(op);
  return false;
}

// Builds a topologically ordered execution plan covering the transitive
// producers of `outputs`, ordered for ML Drift `LinkNodes` fusion (see
// `VisitForMlDriftPlan`). Propagates any error status already attached to an
// output handle and returns `InternalError` if the graph contains a cycle.
absl::StatusOr<std::vector<const graph::Operation*>> BuildMlDriftExecutionPlan(
    absl::Span<const TensorHandle> outputs) {
  // Fail fast if any output handle already carries an error status.
  for (const TensorHandle& out : outputs) {
    LRT_TENSOR_RETURN_IF_ERROR(out.GetStatus());
  }
  absl::flat_hash_set<const graph::Operation*> visited;
  absl::flat_hash_set<const graph::Operation*> recursion_stack;
  std::vector<const graph::Operation*> plan;
  for (const TensorHandle& out : outputs) {
    auto producer = graph::GetProducer(out.GetRaw());
    if (producer.ok() && *producer != nullptr &&
        VisitForMlDriftPlan(producer->get(), visited, recursion_stack, plan)) {
      return absl::InternalError(
          "Cycle detected in Tensor API graph during ML Drift conversion.");
    }
  }
  return plan;
}

}  // namespace

absl::StatusOr<
    absl::flat_hash_map<graph::Tensor, GpuModelBuilder::TensorHandle>>
AppendGpuModelBuilder(MlDriftBuildContext& ctx,
                      std::vector<TensorHandle> outputs) {
  // Visit secondary inputs (`inputs[1..]`) before `inputs[0]` so ML Drift's
  // `LinkNodes` sees secondary inputs ready when visiting `inputs[0]`'s
  // producer, enabling epilogue fusion on multi-input linkable ops (e.g.
  // layer-0 `ple_gate_slice_mul(fc_gate, ple_all)` into `fc_gate`). For
  // commutative `Add`/`Mul` where input 0 is broadcast and input 1 is
  // full-shape, visit input 0 first so the swapped full-shape operand can fuse.
  LRT_TENSOR_ASSIGN_OR_RETURN(
      std::vector<const graph::Operation*> execution_plan,
      BuildMlDriftExecutionPlan(outputs));
  MaybeLogDagAudit(execution_plan);

  // `LRT_COMPILE_TIMING=1`: logs the conversion time per op type.
  const bool timing = std::getenv("LRT_COMPILE_TIMING") != nullptr;
  absl::flat_hash_map<std::string, std::pair<int, absl::Duration>> op_times;
  for (const graph::Operation* op : execution_plan) {
    auto mld_op = op->GetExtension<MlDriftOperation>();
    if (mld_op == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Operation ", op->GetName(),
                       " does not implement MlDriftOperation."));
    }
    const absl::Time start = timing ? absl::Now() : absl::InfinitePast();
    LRT_TENSOR_RETURN_IF_ERROR(mld_op->ToMlDrift(*op, ctx));
    if (auto op_outputs = graph::GetOutputs(*op); op_outputs.ok()) {
      // Skip no-op ops that alias an input handle so they neither mark an
      // unproduced input as produced nor bump an earlier producer's order past
      // a more recent sibling (which would break downstream `LinkNodes` fusion).
      auto aliases_input = [&](GpuModelBuilder::ValueId out_id) {
        for (const graph::Tensor& in_t : op->inputs) {
          if (auto in_it = ctx.graph_tensor_to_handle.find(in_t);
              in_it != ctx.graph_tensor_to_handle.end() &&
              in_it->second.id == out_id) {
            return true;
          }
        }
        return false;
      };
      size_t order = 0;
      for (const graph::Tensor& out_t : *op_outputs) {
        if (auto it = ctx.graph_tensor_to_handle.find(out_t);
            it != ctx.graph_tensor_to_handle.end() &&
            !aliases_input(it->second.id)) {
          if (order == 0) order = ctx.next_producer_order++;
          ctx.producer_order[it->second.id] = order;
        }
      }
    }
    if (timing) {
      auto& entry = op_times[op->GetName()];
      ++entry.first;
      entry.second += absl::Now() - start;
    }
  }
  for (const auto& [name, entry] : op_times) {
    ABSL_LOG(INFO) << "LRT_COMPILE_OP " << name << " n=" << entry.first
                   << " ms=" << absl::ToDoubleMilliseconds(entry.second);
  }
  return std::move(ctx.graph_tensor_to_handle);
}

}  // namespace litert::tensor
