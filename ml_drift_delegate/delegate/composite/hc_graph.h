// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_HC_GRAPH_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_HC_GRAPH_H_

#include <any>

#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift

namespace litert::ml_drift::hc {
using ::ml_drift::DataType;
using ::ml_drift::ElementwiseAttributes;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::Value;
using ::ml_drift::ValueId;

// A reshape with one input and one output whose new_shape is its output's
// shape.
inline bool IsPlainReshape(const GraphFloat32& graph, const Node* node) {
  if (node == nullptr ||
      node->operation.type != ToString(OperationType::kReshape)) {
    return false;
  }
  const auto* attr =
      std::any_cast<ReshapeAttributes>(&node->operation.attributes);
  if (attr == nullptr || graph.FindInputs(node->id).size() != 1) return false;
  const auto outputs = graph.FindOutputs(node->id);
  return outputs.size() == 1 && attr->new_shape == outputs[0]->tensor.shape;
}

inline bool IsPlainFloat(const Value* value, DataType type) {
  return value->tensor.type == type && !value->quant_params.has_value() &&
         (type == DataType::kFloat32 || type == DataType::kFloat16);
}

// An elementwise op of `type` on two graph values (no constant operand).
inline bool IsTwoValueOp(const GraphFloat32& graph, const Node* node,
                         OperationType type) {
  if (node == nullptr || node->operation.type != ToString(type)) return false;
  if (graph.FindInputs(node->id).size() != 2 ||
      graph.FindOutputs(node->id).size() != 1) {
    return false;
  }
  const std::any& attributes = node->operation.attributes;
  if (!attributes.has_value()) return true;
  const auto* attr = std::any_cast<ElementwiseAttributes>(&attributes);
  return attr != nullptr && std::holds_alternative<std::monostate>(attr->param);
}

// A value copied into private scratch can no longer publish a store to
// another graph value backed by the same upstream tensor.
inline bool HasSharedReference(const GraphFloat32& graph, ValueId id) {
  auto* value = graph.GetValue(id);
  if (!value || value->tensor.ref < 0) return false;
  for (auto* other : graph.values())
    if (other->id != id && other->tensor.ref == value->tensor.ref) return true;
  return false;
}

inline bool IsObservable(const GraphFloat32& graph, const Value* value) {
  return graph.IsGraphOutput(value->id) || value->tensor.is_variable_input ||
         HasSharedReference(graph, value->id);
}

inline bool IsPrivateIntermediate(const GraphFloat32& graph,
                                  const Value* value) {
  return value && !IsObservable(graph, value) &&
         graph.FindConsumers(value->id).size() == 1;
}
}  // namespace litert::ml_drift::hc
#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_HC_GRAPH_H_
