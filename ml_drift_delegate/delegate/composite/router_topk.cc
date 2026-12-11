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

#include "ml_drift_delegate/delegate/composite/router_topk.h"

#include <any>
#include <cstddef>
#include <limits>
#include <memory>
#include <set>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/moe_experts_parser.h"

namespace litert::ml_drift {
namespace {

using ::ml_drift::Axis;
using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::Value;

bool HasTypeAndShape(const Value* value, DataType type, int channels) {
  return value->tensor.type == type && !value->quant_params.has_value() &&
         value->tensor.shape == BHWC(1, 1, 1, channels);
}

// All the router's intermediate descriptors have the normal delegate storage
// precision. Refuse external descriptors and side consumers.
bool InternalUses(const GraphFloat32& graph, const Value* value, size_t count) {
  return !graph.IsGraphOutput(value->id) && !value->tensor.is_variable_input &&
         graph.FindConsumers(value->id).size() == count;
}

Node* Producer(const GraphFloat32& graph, const Value* value,
               OperationType type, size_t input_count, size_t output_count) {
  Node* n = graph.FindProducer(value->id);
  if (!n || n->operation.type != ToString(type) ||
      graph.FindInputs(n->id).size() != input_count ||
      graph.FindOutputs(n->id).size() != output_count) {
    return nullptr;
  }
  return n;
}

absl::Status FuseRouterForExperts(GraphFloat32* graph, Node* moe) {
  const auto args = graph->FindInputs(moe->id);
  if (args.size() < 3) return absl::OkStatus();
  Value* weights = args[1];
  Value* ids = args[2];
  const DataType type = weights->tensor.type;
  if ((type != DataType::kFloat32 && type != DataType::kFloat16) ||
      !HasTypeAndShape(weights, type, 8) ||
      !HasTypeAndShape(ids, DataType::kInt32, 8) ||
      !InternalUses(*graph, weights, 1) || !InternalUses(*graph, ids, 1)) {
    return absl::OkStatus();
  }

  Node* div = Producer(*graph, weights, OperationType::kDiv, 2, 1);
  Node* top = Producer(*graph, ids, OperationType::kTopK, 1, 2);
  if (!div || !top) return absl::OkStatus();
  // The fused kernel computes selected / total. Refuse a division whose
  // attributes swap its operands or add a constant operand.
  if (div->operation.attributes.has_value()) {
    const auto* attr = std::any_cast<::ml_drift::ElementwiseAttributes>(
        &div->operation.attributes);
    if (!attr || !std::holds_alternative<std::monostate>(attr->param) ||
        attr->runtime_tensor_is_second) {
      return absl::OkStatus();
    }
  }
  const auto* k =
      std::any_cast<::ml_drift::TopKAttributes>(&top->operation.attributes);
  const auto top_outputs = graph->FindOutputs(top->id);
  const auto div_inputs = graph->FindInputs(div->id);
  Value* selected = div_inputs[0];
  Value* total = div_inputs[1];
  if (!k || k->k != 8 || top_outputs[0] != selected || top_outputs[1] != ids ||
      !HasTypeAndShape(selected, type, 8) ||
      !InternalUses(*graph, selected, 2) || !HasTypeAndShape(total, type, 1) ||
      !InternalUses(*graph, total, 1)) {
    return absl::OkStatus();
  }
  Node* sum = Producer(*graph, total, OperationType::kReduceSum, 1, 1);
  if (!sum || graph->FindInputs(sum->id)[0] != selected) {
    return absl::OkStatus();
  }
  const auto* reduce =
      std::any_cast<::ml_drift::ReduceAttributes>(&sum->operation.attributes);
  Value* prob = graph->FindInputs(top->id)[0];
  if (!reduce || reduce->dims != std::set<Axis>{Axis::kChannels} ||
      !HasTypeAndShape(prob, type, 256) || !InternalUses(*graph, prob, 1)) {
    return absl::OkStatus();
  }
  Node* sm = Producer(*graph, prob, OperationType::kSoftmax, 1, 1);
  if (!sm) return absl::OkStatus();
  const Value* logits = graph->FindInputs(sm->id)[0];
  const auto* experts =
      std::any_cast<MoeExpertsAttributes>(&moe->operation.attributes);
  if (!HasTypeAndShape(logits, type, 256) || !experts ||
      experts->num_experts != logits->tensor.shape.c) {
    return absl::OkStatus();
  }
  const auto* softmax =
      std::any_cast<::ml_drift::SoftmaxAttributes>(&sm->operation.attributes);
  if (!softmax || softmax->axis != Axis::kChannels) return absl::OkStatus();

  // Reuse the softmax node's execution slot, including its input (which may
  // already be capped by the parser). Preserve both output ValueIds.
  for (Node* n : {div, sum, top}) {
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(n->id));
  }
  for (Value* v : {total, selected, prob}) {
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(v->id));
  }
  sm->operation.type = kRouterTopKType;
  sm->operation.attributes.reset();
  graph->SetProducer(sm->id, weights->id);
  graph->SetProducer(sm->id, ids->id);
  return absl::OkStatus();
}

class RouterTopKOp : public ::ml_drift::GPUOperation {
 public:
  RouterTopKOp() { work_group_size_ = ::ml_drift::int3(32, 1, 1); }
  ::ml_drift::int3 GetGridSize() const override { return work_group_size_; }
  std::vector<::ml_drift::int3> GetPossibleKernelWorkGroups(
      ::ml_drift::TuningType, const ::ml_drift::GpuInfo&,
      const ::ml_drift::KernelInfo&) const override {
    return {work_group_size_};
  }
};

// Each lane handles two of the 64 Softmax1x1 slices. Keep the original
// loop-carried sum and runtime mask so Metal sees the same dot and rescale.
constexpr char kRouterCode[] = R"(
float4 RouterMaskSlice(float4 src, int s, int channels, float maximum,
                       thread float4& mask) {
  if (channels % 4 != 0 && s == (channels + 3) / 4 - 1) {
    if (s * 4 + 0 >= channels) { mask.x = 0.0f; src.x = maximum; }
    if (s * 4 + 1 >= channels) { mask.y = 0.0f; src.y = maximum; }
    if (s * 4 + 2 >= channels) { mask.z = 0.0f; src.z = maximum; }
    if (s * 4 + 3 >= channels) { mask.w = 0.0f; src.w = maximum; }
  }
  return src;
}

float2 RouterReduceEight(float2 value, const threadgroup float2* base,
                         int stride) {
#pragma clang loop unroll(full)
  for (int j = 1; j < 8; ++j) {
    float2 next = base[stride * j];
    float new_max = max(value.y, next.y);
    next.x *= exp(next.y - new_max);
    value.x *= exp(value.y - new_max);
    value.x = value.x + next.x;
    value.y = new_max;
  }
  return value;
}

typedef args.weights::scalar_type Weight;
typedef args.weights::type Weight4;

void RouterInsert(thread Weight4& values, thread int4& ids, Weight value, int id,
                  bool skip_top, Weight skip_value, int skip_id) {
#pragma clang loop unroll(full)
  for (int k = 0; k < 4; ++k) {
    if (skip_top && !(value < skip_value || (value == skip_value && id > skip_id))) {
      return;
    }
    Weight displaced = values[k];
    int next_id = ids[k];
    if (value >= displaced) {
      if (displaced == value) {
        next_id = max(id, ids[k]);
        id = min(id, ids[k]);
      }
      values[k] = value;
      ids[k] = id;
      value = displaced;
      id = next_id;
    }
  }
}

MAIN_FUNCTION($0) {
  int lane = ucl::GetLocalId<0>();
  int channels = args.logits.Channels();
  int end_slice = (channels + 3) / 4;
  float first;
  args.logits.ReadPerChannel<float>(first, 0, 0, 0);
  __local float2 partial[64];
  float2 partial_values[2];
  for (int i = 0; i < 2; ++i) {
    int tid = lane + 32 * i;
    float sum = 0.0f;
    float maximum = first;
    for (int s = tid; s < end_slice; s += 64) {
      float4 mask = float4(1.0f);
      float4 src = args.logits.Read<float>(0, 0, s);
      src = RouterMaskSlice(src, s, channels, maximum, mask);
      float new_max = max(src.x, src.y);
      new_max = max(new_max, src.z);
      new_max = max(new_max, src.w);
      new_max = max(new_max, maximum);
      float scale = exp(maximum - new_max);
      maximum = new_max;
      sum *= scale;
      float4 exp_res = exp(src - float4(maximum));
      sum += dot(mask, exp_res);
    }
    partial_values[i] = float2(sum, maximum);
    partial[tid] = partial_values[i];
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (lane % 8 == 0) {
    for (int i = 0; i < 2; ++i) {
      int start = lane + 32 * i;
      partial_values[i] = RouterReduceEight(partial_values[i], partial + start, 1);
      partial[start] = partial_values[i];
    }
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (lane == 0) partial[0] = RouterReduceEight(partial_values[0], partial, 8);
  ucl::SyncThreads<WorkGroup, Local>();
  float2 row = partial[0];
  float inv_sum = 1.0f / row.x;
  __local Weight4 probabilities[64];
  // The next stage reads each stored vector from a different lane.
  for (int s = (lane + 1) % 32; s < 64; s += 32) {
    float4 mask = float4(1.0f);
    float4 src = args.logits.Read<float>(0, 0, s);
    src = RouterMaskSlice(src, s, channels, row.y, mask);
    float4 t = exp(src - float4(row.y)) * inv_sum;
    probabilities[s] = Weight4(t);
  }
  ucl::SyncThreads<WorkGroup, Local>();

  // TopK fills four slots per pass. Its first reduction stage merges each
  // of the 64 nonempty lists with three empty lists. The remaining stages
  // merge four lists in increasing index order.
  __local Weight4 list_values[64];
  __local int4 list_ids[64];
  __local Weight4 selected[2];
  __local int cutoff_id;
  for (int pass = 0; pass < 2; ++pass) {
    Weight skip_value = pass == 0 ? Weight(args.min_value) : selected[0].w;
    int skip_id = pass == 0 ? -1 : cutoff_id;
    for (int s = lane; s < 64; s += 32) {
      Weight4 values = Weight4(args.min_value);
      int4 ids = int4(-1);
      Weight4 src = probabilities[s];
      for (int j = 0; j < 4; ++j) {
        Weight v = src[j];
        int id = 4 * s + j;
        RouterInsert(values, ids, v, id, pass != 0, skip_value, skip_id);
      }
      list_values[s] = values;
      list_ids[s] = ids;
    }
    ucl::SyncThreads<WorkGroup, Local>();
    for (int active = 16; active >= 1; active /= 4) {
      if (lane < active) {
        Weight4 values = list_values[lane];
        int4 ids = list_ids[lane];
        for (int s = lane + active; s < 4 * active; s += active) {
          Weight4 next = list_values[s];
          int4 next_ids = list_ids[s];
          for (int j = 0; j < 4; ++j) {
            RouterInsert(values, ids, next[j], next_ids[j], false, skip_value, skip_id);
          }
        }
        list_values[lane] = values;
        list_ids[lane] = ids;
      }
      ucl::SyncThreads<WorkGroup, Local>();
    }
    if (lane == 0) {
      selected[pass] = list_values[0];
      int4 ids = list_ids[0];
      cutoff_id = ids.w;
      args.ids.Write(ids, 0, 0, pass);
    }
    ucl::SyncThreads<WorkGroup, Local>();
  }

  __local Weight total;
  if (lane == 2) {
    int slices = args.weights.Slices();
    int first_channel = (slices - 1) * 4;
    int count = args.weights.Channels();
    float4 mask = float4(first_channel + 0 < count ? 1.0f : 0.0f,
                         first_channel + 1 < count ? 1.0f : 0.0f,
                         first_channel + 2 < count ? 1.0f : 0.0f,
                         first_channel + 3 < count ? 1.0f : 0.0f);
    float4 reducer = float4(0.0f);
    for (int s = 0; s < slices; ++s) {
      float4 mask_a = s == slices - 1 ? mask : float4(1.0f);
      float4 src_val = float4(selected[s]);
      src_val = src_val * mask_a;
      reducer += src_val;
    }
    reducer.x += reducer.y;
    reducer.x += reducer.z;
    reducer.x += reducer.w;
    total = Weight4(reducer).x;
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (lane < 2) {
    Weight4 normalized = selected[lane] / Weight4(total);
    args.weights.Write(normalized, 0, 0, lane);
  }
}
)";

}  // namespace

absl::Status FuseRouterTopK(GraphFloat32* graph) {
  std::vector<Node*> experts;
  for (Node* node : graph->nodes()) {
    if (node->operation.type == kMoeExpertsType) experts.push_back(node);
  }
  for (Node* moe : experts) {
    ABSL_RETURN_IF_ERROR(FuseRouterForExperts(graph, moe));
  }
  return absl::OkStatus();
}

absl::Status CreateRouterTopKFromNode(const std::vector<Value*>& inputs,
                                      const std::vector<Value*>& outputs,
                                      ::ml_drift::GpuModelBuilder* builder) {
  if (inputs.size() != 1 || outputs.size() != 2) {
    return absl::InvalidArgumentError(
        "router_topk needs logits, weights and ids");
  }
  ABSL_ASSIGN_OR_RETURN(auto logits, builder->GetTensor(inputs[0]->id));
  ABSL_ASSIGN_OR_RETURN(auto weights, builder->GetTensor(outputs[0]->id));
  ABSL_ASSIGN_OR_RETURN(auto ids, builder->GetTensor(outputs[1]->id));
  auto op = std::make_unique<RouterTopKOp>();
  op->AddSrcTensor("logits", logits.tensor_desc);
  op->AddDstTensor("weights", weights.tensor_desc);
  op->AddDstTensor("ids", ids.tensor_desc);
  const float max_value =
      weights.tensor_desc.GetDataType() == DataType::kFloat16
          ? ::ml_drift::kMaxHalf
          : std::numeric_limits<float>::max();
  op->args_.AddFloat("min_value", -max_value,
                     weights.tensor_desc.GetDataType());
  op->code_ = kRouterCode;
  builder->AddGpuOperation({logits}, {weights, ids}, std::move(op),
                           "router_topk");
  return absl::OkStatus();
}

}  // namespace litert::ml_drift
