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

#include "ml_drift_delegate/delegate/composite/decode_reshapes.h"

#include <algorithm>
#include <any>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernels/top_k.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::SliceAttributes;
using ::ml_drift::Value;

bool IsExported(const GraphFloat32& graph, const Value* value) {
  return graph.IsGraphOutput(value->id) || value->tensor.is_variable_input;
}

bool IsSingleUse(const GraphFloat32& graph, const Value* value) {
  return !IsExported(graph, value) &&
         graph.FindConsumers(value->id).size() == 1;
}

// Internal floats get the same storage precision on both sides of a reshape.
// External descriptors can override the type or layout.
bool IsComputed(const GraphFloat32& graph, const Value* value) {
  const Node* producer = graph.FindProducer(value->id);
  return producer &&
         producer->operation.type != ToString(OperationType::kConstant) &&
         !IsExported(graph, value);
}

bool IsPlainFloat(const Value* v, DataType type) {
  return (type == DataType::kFloat16 || type == DataType::kFloat32) &&
         v->tensor.type == type && !v->quant_params.has_value();
}

absl::Status FoldStreamGate(GraphFloat32* graph, Node* reshape, Value* gate,
                            Value* rows) {
  const int streams = gate->tensor.shape.c;
  if (streams <= 1 || gate->tensor.shape != BHWC(1, 1, 1, streams) ||
      rows->tensor.shape != BHWC(1, 1, streams, 1) ||
      !IsSingleUse(*graph, rows) || !IsComputed(*graph, gate)) {
    return absl::OkStatus();
  }
  Node* mul = graph->FindConsumers(rows->id)[0];
  if (mul->operation.type != ToString(OperationType::kMul) ||
      graph->FindInputs(mul->id).size() != 2 ||
      graph->FindOutputs(mul->id).size() != 1) {
    return absl::OkStatus();
  }
  if (mul->operation.attributes.has_value()) {
    const auto* attr = std::any_cast<::ml_drift::ElementwiseAttributes>(
        &mul->operation.attributes);
    if (!attr || !std::holds_alternative<std::monostate>(attr->param) ||
        attr->runtime_tensor_is_second) {
      return absl::OkStatus();
    }
  }
  const auto inputs = graph->FindInputs(mul->id);
  const int gate_index = inputs[0] == rows ? 0 : 1;
  Value* x = inputs[1 - gate_index];
  Value* out = graph->FindOutputs(mul->id)[0];
  const int channels = x->tensor.shape.c;
  const DataType type = rows->tensor.type;
  if (x == gate || x->tensor.shape != BHWC(1, 1, 1, channels) ||
      channels <= 0 || channels % 4 != 0 ||
      out->tensor.shape != BHWC(1, 1, streams, channels) ||
      !IsPlainFloat(gate, type) || !IsPlainFloat(rows, type) ||
      !IsPlainFloat(x, type) || !IsPlainFloat(out, type) ||
      !IsComputed(*graph, x) || IsExported(*graph, out)) {
    return absl::OkStatus();
  }
  ABSL_RETURN_IF_ERROR(graph->ReplaceInput(mul->id, rows->id, gate->id));
  ABSL_RETURN_IF_ERROR(graph->DeleteNode(reshape->id));
  ABSL_RETURN_IF_ERROR(graph->DeleteValue(rows->id));
  mul->operation.type = kStreamGateMulType;
  mul->operation.attributes = gate_index;
  return absl::OkStatus();
}

absl::Status FoldChannelSlice(GraphFloat32* graph, Node* reshape, Value* mid,
                              Value* out) {
  Node* slice = graph->FindProducer(mid->id);
  if (!slice || slice->operation.type != ToString(OperationType::kSlice) ||
      graph->FindInputs(slice->id).size() != 1 ||
      graph->FindOutputs(slice->id).size() != 1 || !IsSingleUse(*graph, mid)) {
    return absl::OkStatus();
  }
  Value* x = graph->FindInputs(slice->id)[0];
  const auto* attr =
      std::any_cast<SliceAttributes>(&slice->operation.attributes);
  const BHWC& xs = x->tensor.shape;
  const BHWC& os = out->tensor.shape;
  const int n = mid->tensor.shape.c;
  if (!attr || xs != BHWC(1, 1, 1, xs.c) ||
      mid->tensor.shape != BHWC(1, 1, 1, n) || os.b != 1 || os.h != 1 ||
      os.w <= 1 || os.c <= 0 || os.c % 4 != 0 || int64_t{os.w} * os.c != n ||
      attr->strides != BHWC(1, 1, 1, 1) || attr->starts.c < 0 ||
      attr->starts.c % 4 != 0 ||
      attr->starts != BHWC(0, 0, 0, attr->starts.c) ||
      attr->ends != BHWC(1, 1, 1, attr->ends.c) || attr->ends.c > xs.c ||
      int64_t{attr->starts.c} + n != attr->ends.c) {
    return absl::OkStatus();
  }
  const DataType type = mid->tensor.type;
  if (!IsComputed(*graph, x) || IsExported(*graph, out) ||
      !IsPlainFloat(x, type) || !IsPlainFloat(mid, type) ||
      !IsPlainFloat(out, type)) {
    return absl::OkStatus();
  }
  ABSL_RETURN_IF_ERROR(::ml_drift::RemoveSimpleNodeKeepOutput(graph, reshape));
  slice->operation.type = kReshapedChannelSliceType;
  return absl::OkStatus();
}

// TopKInternal already produces both outputs in their final shape for one
// row. Mark only private, whole-slice results of the single-reduction path.
bool HasDirectTopKOutputs(const GraphFloat32& graph, const Node& node) {
  const auto* attr =
      std::any_cast<::ml_drift::TopKAttributes>(&node.operation.attributes);
  const auto inputs = graph.FindInputs(node.id);
  const auto outputs = graph.FindOutputs(node.id);
  if (!attr || attr->k != 8 || inputs.size() != 1 || outputs.size() != 2) {
    return false;
  }
  const Value* src = inputs[0];
  const int channels = src->tensor.shape.c;
  // Each step writes four values. Linking a consumer to the second step
  // would leave the first four values of its output unwritten. Elementwise
  // readers can coalesce before linking, but a SUM remains a reduction.
  const auto readers = graph.FindConsumers(outputs[0]->id);
  if (readers.size() < 2 ||
      std::none_of(readers.begin(), readers.end(), [](const Node* reader) {
        return reader->operation.type == ToString(OperationType::kReduceSum);
      })) {
    return false;
  }
  // ML Drift uses a different (two-pass) reduction above 4096 input slices.
  return channels >= attr->k && channels % 4 == 0 && channels / 4 <= 4096 &&
         src->tensor.shape == BHWC(1, 1, 1, channels) &&
         IsComputed(graph, src) && IsPlainFloat(src, src->tensor.type) &&
         outputs[0]->tensor.shape == BHWC(1, 1, 1, attr->k) &&
         outputs[1]->tensor.shape == outputs[0]->tensor.shape &&
         IsPlainFloat(outputs[0], src->tensor.type) &&
         outputs[1]->tensor.type == DataType::kInt32 &&
         !outputs[1]->quant_params.has_value() &&
         !IsExported(graph, outputs[0]) && !IsExported(graph, outputs[1]);
}

}  // namespace

absl::Status FuseDecodeReshapes(GraphFloat32* graph) {
  if (!graph) return absl::OkStatus();
  // nodes() returns a snapshot. Each match deletes only the current reshape.
  for (Node* node : graph->nodes()) {
    if (node->operation.type == ToString(OperationType::kTopK) &&
        HasDirectTopKOutputs(*graph, *node)) {
      node->operation.type = kDirectTopKOutputsType;
      continue;
    }
    if (node->operation.type != ToString(OperationType::kReshape)) continue;
    const auto* attr = std::any_cast<::ml_drift::ReshapeAttributes>(
        &node->operation.attributes);
    const auto ins = graph->FindInputs(node->id);
    const auto outs = graph->FindOutputs(node->id);
    if (!attr || ins.size() != 1 || outs.size() != 1 ||
        attr->new_shape != outs[0]->tensor.shape) {
      continue;
    }
    if (attr->new_shape.c == 1) {
      ABSL_RETURN_IF_ERROR(FoldStreamGate(graph, node, ins[0], outs[0]));
    } else {
      ABSL_RETURN_IF_ERROR(FoldChannelSlice(graph, node, ins[0], outs[0]));
    }
  }
  return absl::OkStatus();
}

absl::Status CreateDirectTopKOutputsFromNode(
    const ::ml_drift::GpuInfo& gpu_info, const ::ml_drift::OperationDef& op_def,
    const std::vector<Value*>& inputs, const std::vector<Value*>& outputs,
    ::ml_drift::GpuModelBuilder* model_builder) {
  if (inputs.size() != 1 || outputs.size() != 2) {
    return absl::InvalidArgumentError("Invalid direct_topk_outputs operands");
  }
  ABSL_ASSIGN_OR_RETURN(auto src, model_builder->GetTensor(inputs[0]->id));
  const auto packed =
      model_builder->Reshape(src, BHWC(1, 1, inputs[0]->tensor.shape.c / 4, 4));
  ::ml_drift::OperationDef step_def;
  step_def.src_tensors = {packed.tensor_desc};
  step_def.dst_tensors = op_def.dst_tensors;
  std::vector<::ml_drift::ValueId> sources = {packed.id};
  const std::vector<::ml_drift::ValueId> results = {outputs[0]->id,
                                                    outputs[1]->id};
  // Same two ordered writes as TopKInternal. Step 1 reads slice 0 from
  // both final tensors before writing slice 1 into those same tensors.
  for (int step = 0; step < 2; ++step) {
    if (step == 1) {
      sources.insert(sources.end(), results.begin(), results.end());
      step_def.src_tensors.insert(step_def.src_tensors.end(),
                                  op_def.dst_tensors.begin(),
                                  op_def.dst_tensors.end());
    }
    auto op = ::ml_drift::CreateTopK(gpu_info, step_def,
                                     /*use_wg_reduction=*/true, step * 4);
    model_builder->AddGpuOperation(
        sources, results, std::make_unique<::ml_drift::TopKOp>(std::move(op)),
        "top_k step " + std::to_string(step));
  }
  return absl::OkStatus();
}

absl::Status CreateReshapedChannelSliceFromNode(
    const ::ml_drift::OperationDef& op_def, const std::vector<Value*>& inputs,
    const std::vector<Value*>& outputs, const Node& node,
    ::ml_drift::GpuModelBuilder* model_builder) {
  const auto* attr = std::any_cast<SliceAttributes>(&node.operation.attributes);
  if (!attr || inputs.size() != 1 || outputs.size() != 1) {
    return absl::InvalidArgumentError(
        "Invalid reshaped_channel_slice operands");
  }
  const int group_slices = outputs[0]->tensor.shape.c / 4;
  // All four lanes come from the same input slice, in their original order.
  std::string coords =
      "SRC_X = 0; SRC_Y = 0; SRC_S = " + std::to_string(attr->starts.c / 4) +
      " + DST_X * " + std::to_string(group_slices) + " + DST_S;\n";
  auto op = ::ml_drift::CreateReorderGpuOperation(op_def, std::move(coords));
  model_builder->AddGpuOperation(
      {inputs[0]->id}, {outputs[0]->id},
      std::make_unique<::ml_drift::GPUOperation>(std::move(op)),
      "reshaped_channel_slice");
  return absl::OkStatus();
}

absl::Status CreateStreamGateMulFromNode(
    const ::ml_drift::OperationDef& op_def, const std::vector<Value*>& inputs,
    const std::vector<Value*>& outputs, const Node& node,
    ::ml_drift::GpuModelBuilder* model_builder) {
  const int* gate_index = std::any_cast<int>(&node.operation.attributes);
  if (!gate_index || (*gate_index != 0 && *gate_index != 1) ||
      inputs.size() != 2 || outputs.size() != 1) {
    return absl::InvalidArgumentError("Invalid stream_gate_mul operands");
  }
  auto op = std::make_unique<::ml_drift::GPUOperation>();
  for (int i = 0; i < 2; ++i) {
    op->AddSrcTensor(i == *gate_index ? "gate" : "x", op_def.src_tensors[i]);
  }
  op->AddDstTensor("dst_tensor", op_def.dst_tensors[0]);
  op->tensor_to_grid_ = ::ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
  // Identical to the two-sided broadcast MUL, except that stream w reads
  // packed gate channel w instead of lane zero of the reshaped width row w.
  op->code_ = R"(
MAIN_FUNCTION($0) {
  int w = ucl::GetGlobalId<0>();
  int s = ucl::GetGlobalId<2>();
  if (w >= args.dst_tensor.Width() || ucl::GetGlobalId<1>() != 0 ||
      s >= args.dst_tensor.Slices()) return;
  args.gate::scalar_type weight;
  args.gate.ReadPerChannel(weight, 0, 0, w);
  args.x::type value = args.x.Read(0, 0, s);
)";
  op->code_ += *gate_index == 0
                   ? "  args.dst_tensor::type res = weight * value;\n"
                   : "  args.dst_tensor::type res = value * weight;\n";
  op->code_ += "  args.dst_tensor.Write(res, w, 0, s);\n}\n";
  op->flops_ = outputs[0]->tensor.shape.DimensionsProduct();
  model_builder->AddGpuOperation({inputs[0]->id, inputs[1]->id},
                                 {outputs[0]->id}, std::move(op),
                                 "stream_gate_mul");
  return absl::OkStatus();
}

}  // namespace litert::ml_drift
