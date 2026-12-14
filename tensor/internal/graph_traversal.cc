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
#include <vector>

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

}  // namespace

absl::StatusOr<std::vector<const graph::Operation*>> GetExecutionPlan(
    absl::Span<const TensorHandle> outputs,
    ExecutionPlanInputOrder input_order) {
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

  return execution_plan;
}

}  // namespace tensor
}  // namespace litert
