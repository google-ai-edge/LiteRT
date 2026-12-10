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

#include "ml_drift_delegate/delegate/composite/channel_group_mean.h"

#include <any>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::Axis;
using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::ReduceAttributes;
using ::ml_drift::ReshapeAttributes;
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

bool IsMeanOverWidth(const Node* node) {
  if (node == nullptr ||
      node->operation.type != ToString(OperationType::kMean)) {
    return false;
  }
  const auto* attr =
      std::any_cast<ReduceAttributes>(&node->operation.attributes);
  return attr != nullptr && attr->dims == std::set<Axis>{Axis::kWidth};
}

bool IsPlainFloat(const Value* value, DataType type) {
  return value->tensor.type == type && !value->quant_params.has_value() &&
         (type == DataType::kFloat32 || type == DataType::kFloat16);
}

// A graph output or a variable input (which the GPU model also exports).
bool IsExported(const GraphFloat32& graph, const Value* value) {
  return graph.IsGraphOutput(value->id) || value->tensor.is_variable_input;
}

// A value with one consumer that is not exported, so the fused node can take
// its place.
bool IsInternal(const GraphFloat32& graph, const Value* value) {
  return !IsExported(graph, value) &&
         graph.FindConsumers(value->id).size() == 1;
}

// Below 8 groups ML Drift's MEAN sums the groups one after another on every
// GPU (its work-group reduction starts at 8, on Mali Midgard; 16 on Apple),
// which is the order the fused kernel uses.
constexpr int kMaxGroups = 7;

class ChannelGroupMeanOp : public ::ml_drift::GPUOperation {
 public:
  ChannelGroupMeanOp() = default;
  ::ml_drift::int3 GetGridSize() const override {
    return ::ml_drift::int3(dst_[0]->Width(), dst_[0]->Height(),
                            dst_[0]->Slices());
  }

  // Move only
  ChannelGroupMeanOp(ChannelGroupMeanOp&&) = default;
  ChannelGroupMeanOp& operator=(ChannelGroupMeanOp&&) = default;
  ChannelGroupMeanOp(const ChannelGroupMeanOp&) = delete;
  ChannelGroupMeanOp& operator=(const ChannelGroupMeanOp&) = delete;
};

std::unique_ptr<::ml_drift::GPUOperation> CreateChannelGroupMeanOp(
    const ::ml_drift::TensorDescriptor& src_desc,
    const ::ml_drift::TensorDescriptor& dst_desc, int groups,
    int group_slices) {
  ChannelGroupMeanOp op;
  op.args_.AddInt("groups", groups);
  op.args_.AddInt("group_slices", group_slices);
  op.args_.AddFloat("inv_groups", 1.0f / groups);
  op.AddSrcTensor("src_tensor", src_desc);
  op.AddDstTensor("dst_tensor", dst_desc);
  // Sums in fp32 in group order and then scales, as the MEAN kernel it
  // replaces does.
  op.code_ = R"(
MAIN_FUNCTION($0) {
  int X = ucl::GetGlobalId<0>();
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.dst_tensor.Width() || Y >= args.dst_tensor.Height() || S >= args.dst_tensor.Slices()) {
    return;
  }
  float4 sum = ucl::Init<float4>(0.0f);
  for (int g = 0; g < args.groups; ++g) {
    sum += ucl::Convert<float4>(args.src_tensor.Read(X, Y, S + g * args.group_slices));
  }
  sum *= args.inv_groups;
  args.dst_tensor::type res = ucl::Convert<args.dst_tensor::type>(sum);
  args.dst_tensor.Write(res, X, Y, S);
}
)";
  return std::make_unique<ChannelGroupMeanOp>(std::move(op));
}

}  // namespace

absl::Status FuseChannelGroupMean(GraphFloat32* graph) {
  if (graph == nullptr) return absl::OkStatus();

  std::vector<::ml_drift::NodeId> mean_ids;
  for (Node* node : graph->nodes()) {
    if (IsMeanOverWidth(node)) mean_ids.push_back(node->id);
  }

  for (::ml_drift::NodeId mean_id : mean_ids) {
    // Each fusion deletes only its own MEAN and reshapes, so the other saved
    // MEAN nodes are still in the graph.
    Node* mean = graph->GetNode(mean_id);
    const auto mean_inputs = graph->FindInputs(mean->id);
    const auto mean_outputs = graph->FindOutputs(mean->id);
    if (mean_inputs.size() != 1 || mean_outputs.size() != 1) continue;
    Value* y = mean_inputs[0];
    Value* m = mean_outputs[0];
    if (!IsInternal(*graph, y)) continue;

    Node* r1 = graph->FindProducer(y->id);
    if (!IsPlainReshape(*graph, r1)) continue;
    Value* x = graph->FindInputs(r1->id)[0];

    // The reshape after MEAN, if any. Without one (for example with a single
    // row, where it is an identity and has been removed), MEAN's output must
    // already have the fused output's shape.
    Node* r2 = nullptr;
    Value* out = m;
    if (IsInternal(*graph, m)) {
      Node* consumer = graph->FindConsumers(m->id)[0];
      if (IsPlainReshape(*graph, consumer)) {
        r2 = consumer;
        out = graph->FindOutputs(consumer->id)[0];
      }
    }
    // An exported out can have a predefined descriptor of another data type
    // than MEAN's output, which the fused kernel would then write without
    // MEAN's rounding. The second reshape then stays.
    if (IsExported(*graph, out)) {
      r2 = nullptr;
      out = m;
    }

    const BHWC& xs = x->tensor.shape;
    const BHWC& ys = y->tensor.shape;
    const BHWC& ms = m->tensor.shape;
    const BHWC& os = out->tensor.shape;
    const int groups = ys.w;
    const int channels = ys.c;
    // In BHWC order, y[0, h * W + w, g, c] is x[0, h, w, g * C + c] and
    // out[0, h, w, c] is m[0, h * W + w, 0, c].
    // The checks of ms and os below also hold their batch to 1.
    if (xs.b != 1 || ys.b != 1) continue;
    if (xs.h <= 0 || xs.w <= 0 || channels <= 0) continue;
    if (groups < 2 || groups > kMaxGroups || channels % 4 != 0 ||
        xs.c != int64_t{groups} * channels) {
      continue;
    }
    if (ys.h != int64_t{xs.h} * xs.w) continue;
    if (ms != BHWC(1, ys.h, 1, channels)) continue;
    if (os != BHWC(1, xs.h, xs.w, channels)) continue;
    const DataType type = x->tensor.type;
    if (!IsPlainFloat(x, type) || !IsPlainFloat(y, type) ||
        !IsPlainFloat(m, type) || !IsPlainFloat(out, type)) {
      continue;
    }

    Node* fused = nullptr;
    ABSL_RETURN_IF_ERROR(graph->InsertNodeAfter(mean->id, &fused));
    fused->operation.type = kChannelGroupMeanType;
    ChannelGroupMeanAttributes attr;
    attr.groups = groups;
    fused->operation.attributes = attr;
    const bool has_r2 = r2 != nullptr;
    if (has_r2) {
      ABSL_RETURN_IF_ERROR(graph->DeleteNode(r2->id));
    }
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(mean->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(r1->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(y->id));
    if (has_r2) {
      ABSL_RETURN_IF_ERROR(graph->DeleteValue(m->id));
    }
    graph->AddConsumer(fused->id, x->id);
    graph->SetProducer(fused->id, out->id);
  }
  return absl::OkStatus();
}

absl::Status CreateChannelGroupMeanFromNode(
    const std::vector<Value*>& inputs, const std::vector<Value*>& outputs,
    const Node& node, ::ml_drift::GpuModelBuilder* model_builder) {
  if (model_builder == nullptr) {
    return absl::InvalidArgumentError(
        "channel_group_mean has no model builder.");
  }
  if (inputs.size() != 1 || outputs.size() != 1 || inputs[0] == nullptr ||
      outputs[0] == nullptr) {
    return absl::InvalidArgumentError(
        "channel_group_mean expects one input and one output.");
  }
  const auto* attr =
      std::any_cast<ChannelGroupMeanAttributes>(&node.operation.attributes);
  if (attr == nullptr || attr->groups < 1) {
    return absl::InvalidArgumentError(
        "channel_group_mean has no valid attributes.");
  }
  ABSL_ASSIGN_OR_RETURN(auto src, model_builder->GetTensor(inputs[0]->id));
  // The kernel reads and writes by (X, Y, S), which a linear layout does not
  // have. The output can be swapped for a predefined descriptor, so check the
  // one registered for it too.
  ABSL_ASSIGN_OR_RETURN(auto registered_dst,
                        model_builder->GetTensor(outputs[0]->id));
  if (src.tensor_desc.GetLayout() == ::ml_drift::Layout::kLinear ||
      registered_dst.tensor_desc.GetLayout() == ::ml_drift::Layout::kLinear) {
    return absl::UnimplementedError(
        "channel_group_mean does not support Layout::kLinear.");
  }
  if (src.tensor_desc.HasAxis(::ml_drift::Axis::kDepth) ||
      registered_dst.tensor_desc.HasAxis(::ml_drift::Axis::kDepth)) {
    return absl::UnimplementedError(
        "channel_group_mean does not support a depth axis.");
  }
  const BHWC src_shape = src.tensor_desc.GetBHWCShape();
  const BHWC dst_shape = outputs[0]->tensor.shape;
  if (dst_shape.h <= 0 || dst_shape.w <= 0 || dst_shape.c <= 0) {
    return absl::InvalidArgumentError(
        "channel_group_mean expects a nonempty output shape.");
  }
  // The kernel writes dst_shape; a registered output tensor of another shape
  // would be written out of its bounds or left partly unwritten.
  if (registered_dst.tensor_desc.GetBHWCShape() != dst_shape) {
    return absl::InvalidArgumentError(
        "channel_group_mean: the registered output tensor has another shape.");
  }
  if (src_shape.b != 1 || dst_shape.b != 1 || src_shape.h != dst_shape.h ||
      src_shape.w != dst_shape.w || dst_shape.c % 4 != 0 ||
      src_shape.c != int64_t{attr->groups} * dst_shape.c) {
    return absl::InvalidArgumentError(
        "channel_group_mean: input and output shapes do not match.");
  }
  ::ml_drift::TensorDescriptor dst_desc = src.tensor_desc;
  dst_desc.SetBHWCShape(dst_shape);
  auto dst = model_builder->AddTensor(dst_desc);
  model_builder->AddGpuOperation(
      {src}, {dst},
      CreateChannelGroupMeanOp(src.tensor_desc, dst.tensor_desc, attr->groups,
                               dst_shape.c / 4),
      "channel_group_mean");
  return model_builder->UpdateOutputTensor(dst, outputs[0]->id);
}

}  // namespace litert::ml_drift
