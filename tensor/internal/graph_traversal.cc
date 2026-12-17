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

#include "tensor/internal/graph_traversal.h"

#include <cstddef>
#include <memory>
#include <queue>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/internal/graph.h"
#include "tensor/tensor.h"

namespace litert {
namespace tensor {
namespace {

bool VisitOperation(
    const graph::Operation* op, ExecutionPlanInputOrder input_order,
    absl::flat_hash_set<const graph::Operation*>& visited,
    absl::flat_hash_set<const graph::Operation*>& recursion_stack,
    std::vector<const graph::Operation*>& execution_plan) {
  if (recursion_stack.count(op)) {
    return true;
  }
  if (visited.count(op)) {
    return false;
  }

  recursion_stack.insert(op);
  visited.insert(op);

  const size_t num_inputs = op->inputs.size();
  for (size_t i = 0; i < num_inputs; ++i) {
    const size_t idx = input_order == ExecutionPlanInputOrder::kReverse
                           ? (num_inputs - 1 - i)
                           : i;
    auto producer = graph::GetProducer(op->inputs[idx]);
    if (producer.ok() && *producer != nullptr &&
        VisitOperation(producer->get(), input_order, visited, recursion_stack,
                       execution_plan)) {
      return true;
    }
  }

  execution_plan.push_back(op);
  recursion_stack.erase(op);
  return false;
}

// Reorders a reachable DAG (already in post-order DFS topological order) by
// ascending Operation::id() using Kahn's algorithm.
std::vector<const graph::Operation*> SortByCreationOrder(
    absl::Span<const graph::Operation* const> ops) {
  struct NodeState {
    int in_degree = 0;
    std::vector<const graph::Operation*> consumers;
  };
  absl::flat_hash_map<const graph::Operation*, NodeState> nodes;
  nodes.reserve(ops.size());

  absl::flat_hash_set<const graph::Operation*> unique_producers;
  for (const graph::Operation* op : ops) {
    NodeState& op_state = nodes[op];
    unique_producers.clear();
    for (const graph::Tensor& input : op->inputs) {
      if (const absl::StatusOr<std::shared_ptr<graph::Operation>&> producer =
              graph::GetProducer(input);
          producer.ok()) {
        if (auto producer_it = nodes.find(producer->get());
            producer_it != nodes.end() &&
            unique_producers.insert(producer_it->first).second) {
          producer_it->second.consumers.push_back(op);
          ++op_state.in_degree;
        }
      }
    }
  }

  struct GreaterId {
    bool operator()(const graph::Operation* a,
                    const graph::Operation* b) const {
      return a->id() > b->id();
    }
  };
  std::priority_queue<const graph::Operation*,
                      std::vector<const graph::Operation*>, GreaterId>
      ready;
  for (const graph::Operation* op : ops) {
    if (nodes[op].in_degree == 0) {
      ready.push(op);
    }
  }

  std::vector<const graph::Operation*> sorted;
  sorted.reserve(ops.size());
  while (!ready.empty()) {
    const graph::Operation* op = ready.top();
    ready.pop();
    sorted.push_back(op);
    for (const graph::Operation* consumer : nodes[op].consumers) {
      if (--nodes[consumer].in_degree == 0) {
        ready.push(consumer);
      }
    }
  }
  return sorted;
}

}  // namespace

absl::StatusOr<std::vector<const graph::Operation*>> GetExecutionPlan(
    absl::Span<const TensorHandle> outputs, ExecutionPlanInputOrder input_order,
    ExecutionPlanOrder order) {
  absl::flat_hash_set<const graph::Operation*> visited;
  absl::flat_hash_set<const graph::Operation*> recursion_stack;
  std::vector<const graph::Operation*> execution_plan;

  for (const auto& output : outputs) {
    auto producer = graph::GetProducer(output.GetRaw());
    if (producer.ok() && *producer != nullptr &&
        VisitOperation(producer->get(), input_order, visited, recursion_stack,
                       execution_plan)) {
      return absl::InternalError("Cycle detected in the graph.");
    }
  }

  if (order == ExecutionPlanOrder::kCreationOrder) {
    return SortByCreationOrder(execution_plan);
  }
  return execution_plan;
}

}  // namespace tensor
}  // namespace litert
