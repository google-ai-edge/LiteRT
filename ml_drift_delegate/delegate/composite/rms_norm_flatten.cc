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

#include "ml_drift_delegate/delegate/composite/rms_norm_flatten.h"

#include <any>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernels/mean_stddev_normalization.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::Axis;
using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::GpuInfo;
using ::ml_drift::GraphFloat32;
using ::ml_drift::int3;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::RmsNormAttributes;
using ::ml_drift::Tensor;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::Value;

using LinearTensor = Tensor<Linear, DataType::kFloat32>;

bool IsRmsNorm(const Node* node) {
  return node != nullptr &&
         node->operation.type == ToString(OperationType::kRmsNorm) &&
         node->operation.attributes.type() == typeid(RmsNormAttributes);
}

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

bool IsPlainFloat(const Value* value, DataType type) {
  return value->tensor.type == type && !value->quant_params.has_value() &&
         (type == DataType::kFloat32 || type == DataType::kFloat16);
}

// Neither a graph output nor a variable input (which the GPU model also
// exports).
bool IsNotExported(const GraphFloat32& graph, const Value* value) {
  return !graph.IsGraphOutput(value->id) && !value->tensor.is_variable_input;
}

// x [B, H, G, C] -> out with the same rows (B * H) and G * C channels.
bool IsFlatten(const BHWC& x, const BHWC& out) {
  if (x.w < 2 || x.c <= 0 || x.c % 4 != 0 || out.c != int64_t{x.w} * x.c) {
    return false;
  }
  if (x.b <= 0 || x.h <= 0 || out.b <= 0 || out.h <= 0 || out.w <= 0) {
    return false;
  }
  // Each product of two dimensions fits in int64_t.
  const int64_t rows = int64_t{x.b} * x.h;
  const int64_t out_bh = int64_t{out.b} * out.h;
  return rows % out_bh == 0 && rows / out_bh == out.w;
}

// ML Drift's RMS normalization wraps two of its operations in a condition
// that is always true for this Adreno OpenCL compiler, which otherwise fails
// to encode the kernel (IsBadAdrenoDriver in mean_stddev_normalization.cc).
bool IsBadAdrenoDriver(const GpuInfo& gpu_info) {
  return gpu_info.IsApiOpenCl() && gpu_info.IsAdreno() &&
         gpu_info.adreno_info.IsAdreno8xx() &&
         gpu_info.adreno_info.cl_compiler_version.major == 47 &&
         gpu_info.adreno_info.cl_compiler_version.minor == 12;
}

bool HasChannels(const std::optional<LinearTensor>& t, int channels) {
  return !t.has_value() || static_cast<int>(t->data.size()) == channels;
}

LinearTensor Tile(const LinearTensor& t, int times) {
  LinearTensor tiled;
  tiled.shape = Linear(static_cast<int>(t.data.size()) * times);
  tiled.data.reserve(tiled.shape.v);
  for (int i = 0; i < times; ++i) {
    tiled.data.insert(tiled.data.end(), t.data.begin(), t.data.end());
  }
  return tiled;
}

// The kernel of ML Drift's RMS normalization (GetRMSNormalizationCode in
// mean_stddev_normalization.cc) with the same number of threads per row
// (wg.z), so each row is summed in fp32 and reduced in the same order; only
// the write differs: the row of group G goes to its token's row of the output,
// channels G * C to G * C + C - 1.
std::string GetKernelCode(bool src_batch, bool dst_batch, const int3& wg,
                          bool bad_adreno_driver) {
  std::string c = "MAIN_FUNCTION($0) {\n";
  const bool reduce = wg.z > 1;
  const bool grid_xy = wg.x * wg.y != 1;
  if (reduce) {
    if (grid_xy) {
      absl::StrAppend(&c, "  __local float shared_mem[", wg.y, "][", wg.x,
                      "][", wg.z, "];\n");
    } else {
      absl::StrAppend(&c, "  __local float shared_mem[", wg.z, "];\n");
    }
  }
  c += "  int linear_id = ucl::GetGlobalId<0>();\n";
  c += "  int Y = ucl::GetGlobalId<1>();\n";
  if (src_batch) {
    c += "  int rows = args.src_tensor.Width() * args.src_tensor.Batch();\n";
    c += "  int row = min(linear_id, rows - 1);\n";
    c += "  int G = row / args.src_tensor.Batch();\n";
    c += "  int B = row % args.src_tensor.Batch();\n";
    c += "  args.src_tensor.SetBatchRef(B);\n";
  } else {
    c += "  int rows = args.src_tensor.Width();\n";
    c += "  int G = min(linear_id, rows - 1);\n";
    c += "  int B = 0;\n";
  }
  c += "  int y_clamped = min(Y, args.src_tensor.Height() - 1);\n";
  c += reduce ? "  int local_id = ucl::GetLocalId<2>();\n"
              : "  int local_id = 0;\n";
  absl::StrAppend(&c, "  int reduction_group_size = ", wg.z, ";\n");
  c += R"(  float4 private_sum4_sq = ucl::Init<float4>(0.0f);
  for (int S = local_id; S < args.src_tensor.Slices(); S += reduction_group_size) {
    float4 t = args.src_tensor.Read<float>(G, y_clamped, S);
    private_sum4_sq += t * t;
  }
  float sum = dot(private_sum4_sq, ucl::Init<float4>(1.0f));
)";
  const std::string mem =
      grid_xy ? "shared_mem[ucl::GetLocalId<1>()][ucl::GetLocalId<0>()]"
              : "shared_mem";
  if (reduce && wg.z <= 8) {
    absl::StrAppend(&c, "  ", mem, "[local_id] = sum;\n",
                    "  ucl::SyncThreads<WorkGroup, Local>();\n",
                    "  if (local_id == 0) {\n", "    sum = ", mem, "[0];\n");
    for (int i = 1; i < wg.z; ++i) {
      absl::StrAppend(&c, "    sum += ", mem, "[", i, "];\n");
    }
    absl::StrAppend(&c, "    ", mem, "[0] = sum;\n", "  }\n",
                    "  ucl::SyncThreads<WorkGroup, Local>();\n", "  sum = ",
                    mem, "[0];\n");
  } else if (reduce) {
    // Adds the upper half of the values still to be summed to the lower half
    // until one is left.
    absl::StrAppend(&c, "  ", mem, "[local_id] = sum;\n",
                    "  ucl::SyncThreads<WorkGroup, Local>();\n",
                    "  int reduction_size = ", wg.z, ";\n");
    absl::StrAppend(&c, R"(  while (reduction_size > 1) {
    int active_thread_limit = reduction_size / 2;
    int offset = (reduction_size + 1) / 2;
    if (local_id < active_thread_limit) {
      sum += )", mem, R"([local_id + offset];
      )", mem, R"([local_id] = sum;
    }
    ucl::SyncThreads<WorkGroup, Local>();
    reduction_size = offset;
  }
  sum = )", mem, "[0];\n");
  }
  if (bad_adreno_driver) {
    c += R"(  float mean_sq = sum;
  if (linear_id != -1) {
    mean_sq *= args.inv_channels;
  }
  if (linear_id != -1) {
    mean_sq += args.epsilon;
  }
  float stddev_inv = rsqrt(mean_sq);
)";
  } else {
    c += R"(  float mean_sq = sum * args.inv_channels;
  float stddev_inv = rsqrt(mean_sq + args.epsilon);
)";
  }
  c += R"(  if (linear_id >= rows || Y >= args.src_tensor.Height()) {
    return;
  }
  int token = B * args.src_tensor.Height() + Y;
  int dst_x = token % args.dst_tensor.Width();
  int dst_y = (token / args.dst_tensor.Width()) % args.dst_tensor.Height();
)";
  if (dst_batch) {
    c += "  int dst_b = token / (args.dst_tensor.Width() * "
         "args.dst_tensor.Height());\n";
    c += "  args.dst_tensor.SetBatchRef(dst_b);\n";
  }
  c += R"(  int dst_first_slice = G * args.src_tensor.Slices();
  for (int S = local_id; S < args.src_tensor.Slices(); S += reduction_group_size) {
    float4 t = args.src_tensor.Read<float>(G, Y, S);
    float4 t_normalized = t * stddev_inv;
    args.dst_tensor::type result = ucl::Convert<args.dst_tensor::type>(t_normalized);
    int dst_slice = dst_first_slice + S;
    args.dst_tensor.Write(result, dst_x, dst_y, dst_slice);
  }
}
)";
  return c;
}

class RmsNormFlattenOp : public ::ml_drift::GPUOperation {
 public:
  RmsNormFlattenOp() = default;
  int3 GetGridSize() const override {
    return int3(src_[0]->Width() * src_[0]->Batch(), src_[0]->Height(),
                work_group_size_.z);
  }
  // The work group is fixed when the threads of a row reduce together. With
  // one thread per row (z == 1) the summation order does not depend on the
  // work group, so it is tuned, as ML Drift does without a reduction.
  std::vector<int3> GetPossibleKernelWorkGroups(
      ::ml_drift::TuningType tuning_type, const GpuInfo& gpu_info,
      const ::ml_drift::KernelInfo& kernel_info) const override {
    if (work_group_size_.z == 1) {
      return GPUOperation::GetPossibleKernelWorkGroups(tuning_type, gpu_info,
                                                       kernel_info);
    }
    return {work_group_size_};
  }

  // Move only
  RmsNormFlattenOp(RmsNormFlattenOp&&) = default;
  RmsNormFlattenOp& operator=(RmsNormFlattenOp&&) = default;
  RmsNormFlattenOp(const RmsNormFlattenOp&) = delete;
  RmsNormFlattenOp& operator=(const RmsNormFlattenOp&) = delete;
};

std::unique_ptr<::ml_drift::GPUOperation> CreateRmsNormFlattenOp(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, const BHWC& src_shape, float epsilon) {
  // The work group ML Drift's RMS normalization takes for this input (its
  // reduction split decides the summation order).
  ::ml_drift::OperationDef reference_def;
  reference_def.src_tensors = {src_desc};
  reference_def.dst_tensors = {src_desc};
  const int3 wg = ::ml_drift::CreateRMSNormalization(reference_def, gpu_info,
                                                     src_shape, epsilon)
                      .work_group_size_;
  RmsNormFlattenOp op;
  op.work_group_size_ = wg;
  op.args_.AddFloat("epsilon", epsilon);
  op.args_.AddFloat("inv_channels", 1.0f / src_shape.c);
  op.AddSrcTensor("src_tensor", src_desc);
  op.AddDstTensor("dst_tensor", dst_desc);
  op.code_ = GetKernelCode(src_desc.HasAxis(Axis::kBatch),
                           dst_desc.HasAxis(Axis::kBatch), wg,
                           IsBadAdrenoDriver(gpu_info));
  // Square-accumulate (2) + scale (1), as ML Drift counts its RMS norm.
  op.flops_ = src_shape.DimensionsProduct() * 3;
  return std::make_unique<RmsNormFlattenOp>(std::move(op));
}

}  // namespace

absl::Status FuseRmsNormFlatten(GraphFloat32* graph) {
  if (graph == nullptr) return absl::OkStatus();

  std::vector<::ml_drift::NodeId> norm_ids;
  for (Node* node : graph->nodes()) {
    if (IsRmsNorm(node)) norm_ids.push_back(node->id);
  }
  for (::ml_drift::NodeId norm_id : norm_ids) {
    Node* norm = graph->GetNode(norm_id);
    if (norm == nullptr) continue;
    const auto norm_inputs = graph->FindInputs(norm_id);
    const auto norm_outputs = graph->FindOutputs(norm_id);
    if (norm_inputs.size() != 1 || norm_outputs.size() != 1) continue;
    Value* x = norm_inputs[0];
    Value* m = norm_outputs[0];
    if (!IsNotExported(*graph, m) || graph->FindConsumers(m->id).size() != 1) {
      continue;
    }

    Node* reshape = graph->FindConsumers(m->id)[0];
    if (!IsPlainReshape(*graph, reshape)) continue;
    Value* out = graph->FindOutputs(reshape->id)[0];
    // The fused kernel writes out in the storage the norm's output would have
    // had; an exported value may have a predefined descriptor of another type.
    if (!IsNotExported(*graph, out)) continue;

    const DataType type = x->tensor.type;
    if (!IsPlainFloat(x, type) || !IsPlainFloat(m, type) ||
        !IsPlainFloat(out, type)) {
      continue;
    }
    const BHWC& xs = x->tensor.shape;
    if (m->tensor.shape != xs || !IsFlatten(xs, out->tensor.shape)) continue;
    const auto& attr =
        std::any_cast<const RmsNormAttributes&>(norm->operation.attributes);
    if (!HasChannels(attr.scale, xs.c) || !HasChannels(attr.bias, xs.c)) {
      continue;
    }

    ABSL_RETURN_IF_ERROR(graph->DeleteNode(reshape->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(m->id));
    graph->SetProducer(norm->id, out->id);
    norm->operation.type = kRmsNormFlattenType;
  }
  return absl::OkStatus();
}

absl::Status CreateRmsNormFlattenFromNode(
    const std::vector<Value*>& inputs, const std::vector<Value*>& outputs,
    const Node& node, ::ml_drift::GpuModelBuilder* model_builder) {
  if (model_builder == nullptr) {
    return absl::InvalidArgumentError("rms_norm_flatten has no model builder.");
  }
  if (inputs.size() != 1 || outputs.size() != 1 || inputs[0] == nullptr ||
      outputs[0] == nullptr) {
    return absl::InvalidArgumentError(
        "rms_norm_flatten expects one input and one output.");
  }
  // The output is built with the input's data type, as FuseRmsNormFlatten
  // guarantees.
  const DataType type = inputs[0]->tensor.type;
  if (!IsPlainFloat(inputs[0], type) || !IsPlainFloat(outputs[0], type)) {
    return absl::InvalidArgumentError(
        "rms_norm_flatten expects a float input and output of the same type.");
  }
  const auto* attr =
      std::any_cast<RmsNormAttributes>(&node.operation.attributes);
  if (attr == nullptr) {
    return absl::InvalidArgumentError(
        "rms_norm_flatten has no RmsNormAttributes.");
  }
  ABSL_ASSIGN_OR_RETURN(auto src, model_builder->GetTensor(inputs[0]->id));
  const DataType src_type = src.tensor_desc.GetDataType();
  if (src_type != DataType::kFloat32 && src_type != DataType::kFloat16) {
    return absl::InvalidArgumentError(
        "rms_norm_flatten expects a float32 or float16 input tensor.");
  }
  ABSL_ASSIGN_OR_RETURN(auto registered_dst,
                        model_builder->GetTensor(outputs[0]->id));
  if (registered_dst.tensor_desc.GetDataType() != src_type) {
    return absl::InvalidArgumentError(
        "rms_norm_flatten expects an output tensor of the input's type.");
  }
  const BHWC src_shape = src.tensor_desc.GetBHWCShape();
  const BHWC dst_shape = outputs[0]->tensor.shape;
  if (!IsFlatten(src_shape, dst_shape) ||
      !HasChannels(attr->scale, src_shape.c) ||
      !HasChannels(attr->bias, src_shape.c)) {
    return absl::InvalidArgumentError(
        "rms_norm_flatten: input, output and scale shapes do not match.");
  }
  auto dst = model_builder->AddTensor(dst_shape, src.tensor_desc.GetDataType());
  model_builder->AddGpuOperation(
      {src}, {dst},
      CreateRmsNormFlattenOp(model_builder->gpu_info(), src.tensor_desc,
                             dst.tensor_desc, src_shape, attr->epsilon),
      "rms_norm_flatten");
  // The scale and bias apply per channel of each group, so they repeat once
  // per group in the flattened channels. They become linked elementwise ops,
  // as in ML Drift's RMS normalization.
  if (attr->scale.has_value()) {
    dst = model_builder->Multiplication(dst, Tile(*attr->scale, src_shape.w));
  }
  if (attr->bias.has_value()) {
    dst = model_builder->Add(dst, Tile(*attr->bias, src_shape.w));
  }
  return model_builder->UpdateOutputTensor(dst, outputs[0]->id);
}

}  // namespace litert::ml_drift
