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

#include "ml_drift_delegate/delegate/composite/merge_reshapes_around_channelwise_op.h"

#include <any>
#include <string>
#include <variant>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::ElementwiseAttributes;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::ScalarValue;
using ::ml_drift::Tensor;
using ::ml_drift::Value;

// A reshape with one input and one output whose new_shape is its output's
// shape.
bool IsPlainReshape(const GraphFloat32& graph, const Node* node) {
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

// A graph output or a variable input (which the GPU model also exports).
bool IsExported(const GraphFloat32& graph, const Value* value) {
  return graph.IsGraphOutput(value->id) || value->tensor.is_variable_input;
}

// A value with one consumer that is not exported, so the rewrite can remove it.
bool IsInternal(const GraphFloat32& graph, const Value* value) {
  return !IsExported(graph, value) &&
         graph.FindConsumers(value->id).size() == 1;
}

// True if `node` is ADD, SUB, MUL or DIV with one runtime input and a constant
// that is a scalar or broadcasts along the channel axis only, so its result
// for an element depends only on that element's value and channel index.
bool IsChannelwiseBinaryOp(const Node* node, int channels) {
  if (node == nullptr) return false;
  const std::string& type = node->operation.type;
  if (type != ToString(OperationType::kAdd) &&
      type != ToString(OperationType::kSub) &&
      type != ToString(OperationType::kMul) &&
      type != ToString(OperationType::kDiv)) {
    return false;
  }
  const auto* attr =
      std::any_cast<ElementwiseAttributes>(&node->operation.attributes);
  if (attr == nullptr) return false;
  if (std::holds_alternative<ScalarValue>(attr->param)) return true;
  if (const auto* linear =
          std::get_if<Tensor<Linear, ::ml_drift::DataType::kFloat32>>(
              &attr->param)) {
    return linear->shape.v == channels;
  }
  if (const auto* bhwc =
          std::get_if<Tensor<BHWC, ::ml_drift::DataType::kFloat32>>(
              &attr->param)) {
    return bhwc->shape.b == 1 && bhwc->shape.h == 1 && bhwc->shape.w == 1 &&
           bhwc->shape.c == channels;
  }
  return false;
}

}  // namespace

absl::Status MergeReshapesAroundChannelwiseOp(GraphFloat32* graph) {
  if (graph == nullptr) return absl::OkStatus();

  std::vector<::ml_drift::NodeId> reshape_ids;
  for (Node* node : graph->nodes()) {
    if (node->operation.type == ToString(OperationType::kReshape)) {
      reshape_ids.push_back(node->id);
    }
  }

  for (::ml_drift::NodeId r2_id : reshape_ids) {
    Node* r2 = graph->GetNode(r2_id);
    if (!IsPlainReshape(*graph, r2)) continue;
    Value* z = graph->FindInputs(r2->id)[0];
    Value* out = graph->FindOutputs(r2->id)[0];
    const BHWC out_shape = out->tensor.shape;
    // The op will write out directly. Where r2 writes zeros to the padding
    // lanes of the last slice, the op would write its own results there (an
    // ADD can make them nonzero), so the channels must fill whole slices.
    if (z->tensor.shape.c != out_shape.c || out_shape.c % 4 != 0) continue;
    if (z->tensor.type != out->tensor.type) continue;
    // An exported value can have a predefined descriptor of another data type
    // than z, which the op would then write without z's rounding.
    if (IsExported(*graph, out)) continue;
    if (z->quant_params.has_value() || out->quant_params.has_value()) continue;
    if (!IsInternal(*graph, z)) continue;

    Node* op = graph->FindProducer(z->id);
    if (!IsChannelwiseBinaryOp(op, out_shape.c)) continue;
    const auto op_inputs = graph->FindInputs(op->id);
    const auto op_outputs = graph->FindOutputs(op->id);
    if (op_inputs.size() != 1 || op_outputs.size() != 1) continue;
    Value* y = op_inputs[0];
    if (y->tensor.shape != z->tensor.shape ||
        y->tensor.type != z->tensor.type || y->quant_params.has_value()) {
      continue;
    }
    if (!IsInternal(*graph, y)) continue;

    Node* r1 = graph->FindProducer(y->id);
    if (!IsPlainReshape(*graph, r1)) continue;

    // The op now writes `out` directly; z goes away with r2.
    ABSL_RETURN_IF_ERROR(::ml_drift::RemoveSimpleNodeKeepOutput(graph, r2));

    // r1 reshapes straight to out's shape into a new value y', which the op
    // reads instead of y.
    Value* y_new = graph->NewValue();
    y_new->tensor.type = y->tensor.type;
    y_new->tensor.shape = out_shape;
    y_new->tensor.ref = -1;
    ABSL_RETURN_IF_ERROR(graph->ReplaceInput(op->id, y->id, y_new->id));
    graph->SetProducer(r1->id, y_new->id);
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(y->id));
    ReshapeAttributes r1_attr;
    r1_attr.new_shape = out_shape;
    r1->operation.attributes = r1_attr;
  }
  return absl::OkStatus();
}

}  // namespace litert::ml_drift
