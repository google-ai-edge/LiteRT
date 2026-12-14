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

#include "ml_drift_delegate/delegate/composite/moe_experts_kernel.h"

#include <algorithm>
#include <any>
#include <cstdint>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/cord.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder_moe_util.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/kernels/elementwise.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected_util.h"  // from @ml_drift
#include "ml_drift/common/kernels/special/experts_remap.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/buffer_desc.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/ir/moe_experts_parser.h"
#include "ml_drift_delegate/delegate/composite/moe_experts_parser.h"
#include "ml_drift_delegate/delegate/composite/moe_shared_expert.h"

namespace litert::ml_drift {

namespace {
using ::ml_drift::ValueId;

std::set<ValueId> ExternalIds(const ::ml_drift::CreateGpuModelInfo& info) {
  std::set<ValueId> ids;
  for (const auto& entry : info.predefined) ids.insert(entry.first);
  for (const auto& entry : info.external_mutable_tensors)
    ids.insert(entry.first);
  for (const auto& entry : info.external_immutable_tensors)
    ids.insert(entry.first);
  return ids;
}

// These operations cannot link into a preceding MoE dispatch. ADD followed by
// reduction can itself become a separate dispatch in the pinned graph fuser.
bool StartsDispatch(const std::string& name) {
  using Op = ::ml_drift::OperationType;
  if (name == kMoeExpertsType) return true;
  switch (::ml_drift::OperationTypeFromString(name)) {
    case Op::kSoftmax:
    case Op::kFullyConnected:
    case Op::kFullyConnectedInt4:
    case Op::kFullyConnectedInt8:
    case Op::kReduceSum:
    case Op::kMean:
    case Op::kReduceMinimum:
    case Op::kReduceMaximum:
    case Op::kReduceProduct:
      return true;
    default:
      return false;
  }
}
}  // namespace

std::set<ValueId> MoeExternalDestinations(
    const ::ml_drift::GraphFloat32& graph,
    const ::ml_drift::CreateGpuModelInfo& info) {
  auto ids = ExternalIds(info);
  for (auto* v : graph.inputs()) ids.insert(v->id);
  for (auto* v : graph.outputs()) ids.insert(v->id);
  for (auto* v : graph.variable_inputs()) ids.insert(v->id);
  const auto nodes = graph.nodes();
  for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
    const auto& node = **it;
    if (StartsDispatch(node.operation.type)) continue;
    const auto outputs = graph.FindOutputs(node.id);
    if (std::any_of(outputs.begin(), outputs.end(),
                    [&](const auto* v) { return ids.count(v->id); })) {
      for (auto* v : graph.FindInputs(node.id)) ids.insert(v->id);
    }
  }
  return ids;
}

std::set<ValueId> MoeExternalDestinations(
    const ::ml_drift::ir::IrModel& graph,
    const ::ml_drift::CreateGpuModelInfo& info) {
  auto ids = ExternalIds(info);
  ids.insert(graph.inputs().begin(), graph.inputs().end());
  ids.insert(graph.outputs().begin(), graph.outputs().end());
  const auto& ops = graph.ops();
  for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
    const auto& op = *it;
    if (!op || StartsDispatch(op->name)) continue;
    if (std::any_of(op->outputs.begin(), op->outputs.end(),
                    [&](auto id) { return ids.count(id); })) {
      ids.insert(op->inputs.begin(), op->inputs.end());
    }
  }
  return ids;
}

bool IsDecodeMetalDevice(const ::ml_drift::GpuInfo& gpu, int routes) {
  if (routes > 8) return false;
  const int waves = std::max(4, routes);
  return gpu.IsApiMetal() && gpu.IsApple() && gpu.apple_info.IsMSeries() &&
         gpu.IsWaveSizeEqualTo32() &&
         gpu.GetMaxWorkGroupTotalSize() >= 32 * waves &&
         gpu.GetMaxWorkGroupSizeForX() >= 32 &&
         gpu.GetMaxWorkGroupSizeForY() >= waves;
}

int MoeDecodeBlockSize(int input, int blocks_per_row) {
  if (input <= 0 || blocks_per_row <= 0 || input % blocks_per_row != 0) {
    return 0;
  }
  const int block = input / blocks_per_row;
  return block % 4 == 0 ? block : 0;
}

namespace {

thread_local absl::Status* tuning_error = nullptr;

// Reshapes `src` to `target_shape`, skipping the op when both shape and
// logical layout already match what `GpuModelBuilder::Reshape` would produce.
::ml_drift::GpuModelBuilder::TensorHandle MaybeReshape(
    ::ml_drift::GpuModelBuilder* model_builder,
    const ::ml_drift::GpuModelBuilder::TensorHandle& src,
    const ::ml_drift::BHWC& target_shape) {
  const ::ml_drift::Layout target_layout =
      target_shape.b == 1 ? ::ml_drift::Layout::kHWC
                          : ::ml_drift::Layout::kBHWC;
  if (src.tensor_desc.GetBHWCShape() == target_shape &&
      src.tensor_desc.GetLayout() == target_layout) {
    return src;
  }
  return model_builder->Reshape(src, target_shape);
}

// GPUOperation that preserves its explicit `work_group_size_` during `Tune()`
// (clamped to backend/kernel limits) instead of falling back to generic 3D
// heuristics such as `{8, 1, 1}` on Apple Metal.
class FixedWorkGroupOp : public ::ml_drift::GPUOperation {
 public:
  FixedWorkGroupOp() = default;

  std::vector<::ml_drift::int3> GetPossibleKernelWorkGroups(
      ::ml_drift::TuningType tuning_type, const ::ml_drift::GpuInfo& gpu_info,
      const ::ml_drift::KernelInfo& kernel_info) const override {
    int max_x = work_group_size_.x;
    if (gpu_info.GetMaxWorkGroupSizeForX() > 0) {
      max_x = std::min(max_x, gpu_info.GetMaxWorkGroupSizeForX());
    }
    if (kernel_info.max_work_group_size > 0) {
      max_x = std::min(max_x, kernel_info.max_work_group_size);
    }
    return {::ml_drift::int3(std::max(1, max_x), work_group_size_.y,
                             work_group_size_.z)};
  }

  FixedWorkGroupOp(FixedWorkGroupOp&&) = default;
  FixedWorkGroupOp& operator=(FixedWorkGroupOp&&) = default;
  FixedWorkGroupOp(const FixedWorkGroupOp&) = delete;
  FixedWorkGroupOp& operator=(const FixedWorkGroupOp&) = delete;
};

// Named Metal decode kernels require the emitted group and reject a pipeline
// with a smaller limit.
class DecodeWorkGroupOp : public ::ml_drift::GPUOperation {
 public:
  explicit DecodeWorkGroupOp(std::string_view name) : name_(name) {}
  std::string_view GetDebugName() const override { return name_; }

  std::vector<::ml_drift::int3> GetPossibleKernelWorkGroups(
      ::ml_drift::TuningType tuning_type, const ::ml_drift::GpuInfo& gpu_info,
      const ::ml_drift::KernelInfo& kernel_info) const override {
    const auto group = work_group_size_;
    const int64_t threads = int64_t{group.x} * group.y * group.z;
    if (threads > kernel_info.max_work_group_size) {
      if (tuning_error) {
        *tuning_error = absl::InvalidArgumentError(
            absl::StrCat(name_, " requires ", threads,
                         " threads per group, pipeline limit is ",
                         kernel_info.max_work_group_size));
        tuning_error->SetPayload(kMoeDecodePipelineLimit, absl::Cord());
      }
      return {};
    }
    return {group};
  }

  DecodeWorkGroupOp(DecodeWorkGroupOp&&) = default;
  DecodeWorkGroupOp& operator=(DecodeWorkGroupOp&&) = default;
  DecodeWorkGroupOp(const DecodeWorkGroupOp&) = delete;
  DecodeWorkGroupOp& operator=(const DecodeWorkGroupOp&) = delete;

 private:
  std::string_view name_;
};

// Returns whether `desc` (a buffer-backed tensor) fits backend buffer limits
// and dtype constraints. Synthetic unit-test GpuInfo structs leave buffer size
// limits at 0; only ignore ResourceExhaustedError in that case.
bool CanCreateBufferTensor(const ::ml_drift::GpuInfo& gpu_info,
                           const ::ml_drift::TensorDescriptor& desc) {
  const bool has_buffer_limits = gpu_info.GetMaxBufferSize() > 0 &&
                                 gpu_info.GetMaxMemoryAllocationSize() > 0;
  const absl::Status status =
      desc.CanCreateTensorWithShape(gpu_info, desc.GetBHWCShape());
  if (status.ok()) {
    return true;
  }
  return !has_buffer_limits && absl::IsResourceExhausted(status);
}

// Copies `src` into a `kBuffer + kDHWBCC4` tensor using a linkable copy op so
// ML Drift can fold the layout conversion into the producer's epilogue. Returns
// `src` unchanged when the backend cannot allocate a buffer of `src`'s shape.
::ml_drift::GpuModelBuilder::TensorHandle ConvertToDhwbcc4(
    ::ml_drift::GpuModelBuilder* model_builder,
    const ::ml_drift::GpuModelBuilder::TensorHandle& src) {
  ::ml_drift::TensorDescriptor tensor_desc{
      src.tensor_desc.GetDataType(), ::ml_drift::TensorStorageType::kBuffer,
      src.tensor_desc.GetLayout(),
      ::ml_drift::TensorDescriptor::PhysicalLayout1D::kDHWBCC4};
  tensor_desc.SetBHWCShape(src.tensor_desc.GetBHWCShape());
  if (!CanCreateBufferTensor(model_builder->gpu_info(), tensor_desc)) {
    return src;
  }
  ::ml_drift::GpuModelBuilder::TensorHandle new_tensor =
      model_builder->AddTensor(tensor_desc);
  model_builder->AddGpuOperation(
      {src}, {new_tensor},
      std::make_unique<::ml_drift::GPUOperation>(
          ::ml_drift::CreateElementwiseOneInput(
              model_builder->gpu_info(), src.tensor_desc,
              new_tensor.tensor_desc, ::ml_drift::OperationType::kCopy)),
      "to_dhwbcc4");
  return new_tensor;
}

// Inverts valid entries of `experts_packed_map` (`packed_idx -> (ae_id,
// seq_id)`) into a flat int32 buffer
// `inv_remap[seq_id * num_active_experts + ae_id] = packed_idx`.
// Reads `expert_params` (`[counts[0..E-1], offsets[0..E-1]]`) to bound
// `packed_idx` to `total_valid = counts[E-1] + offsets[E-1]`.
// Unmatched slots (duplicate or out-of-range expert IDs) are left unwritten so
// `inv_remap` stays strictly single-writer (avoiding WAW hazards on Vulkan);
// `CreateScaleWithBatchIdsFromPacked` cross-checks `packed_idx` against
// `total_valid` and `experts_packed_map`.
std::unique_ptr<::ml_drift::GPUOperation> CreateBuildInverseExpertsRemapOp(
    const ::ml_drift::TensorDescriptor& experts_packed_map, int num_experts,
    int sequence_size, int num_active_experts) {
  const int num_dispatches = sequence_size * num_active_experts;
  FixedWorkGroupOp op;
  op.AddSrcTensor("experts_packed_map", experts_packed_map);
  ::ml_drift::BufferDescriptor expert_params_desc;
  expert_params_desc.element_type = ::ml_drift::DataType::kInt32;
  expert_params_desc.element_size = 1;
  op.AddSrcBuffer("expert_params", expert_params_desc);
  ::ml_drift::BufferDescriptor inv_remap_desc;
  inv_remap_desc.element_type = ::ml_drift::DataType::kInt32;
  inv_remap_desc.element_size = 1;
  op.AddDstBuffer("inv_remap", inv_remap_desc);
  op.args_.AddInt("num_experts", num_experts);
  op.args_.AddInt("sequence_size", sequence_size);
  op.args_.AddInt("num_dispatches", num_dispatches);
  op.args_.AddInt("num_active_experts", num_active_experts);
  op.SetGridSize(::ml_drift::int3(num_dispatches, 1, 1));
  op.work_group_size_ = ::ml_drift::int3(32, 1, 1);
  op.code_ = R"(
MAIN_FUNCTION($0) {
  int packed_idx = ucl::GetGlobalId<0>();
  if (packed_idx >= args.num_dispatches) {
    return;
  }
  int last_expert = args.num_experts - 1;
  int total_valid = args.expert_params.Read(last_expert) +
                    args.expert_params.Read(args.num_experts + last_expert);
  if (packed_idx >= total_valid ||
      packed_idx >= args.experts_packed_map.Width()) {
    return;
  }
  int4 coords = args.experts_packed_map.Read(packed_idx, 0, 0);
  int ae_id = coords.x;
  int seq_id = coords.y;
  if (ae_id < 0 || ae_id >= args.num_active_experts ||
      seq_id < 0 || seq_id >= args.sequence_size) {
    return;
  }
  int dst_idx = seq_id * args.num_active_experts + ae_id;
  if (dst_idx < 0 || dst_idx >= args.num_dispatches) {
    return;
  }
  args.inv_remap.Write(packed_idx, dst_idx);
}
)";
  return std::make_unique<FixedWorkGroupOp>(std::move(op));
}

// Gathers packed expert outputs directly via `inv_remap` and computes the
// weighted reduction per token without materializing `[1, AE, S, D]` or
// running a standalone `[1, AE, S, D] -> [1, S, AE, D]` transpose.
// Cross-checks `inv_remap[x * AE + ae_id]` against `total_valid` (from
// `expert_params`) and `experts_packed_map` so unmatched slots (from duplicate
// or out-of-range expert IDs) are safely skipped even when `inv_remap` retains
// stale pooled GPU buffer contents.
std::unique_ptr<::ml_drift::GPUOperation> CreateScaleWithBatchIdsFromPacked(
    const ::ml_drift::TensorDescriptor& input,
    const ::ml_drift::TensorDescriptor& experts_packed_map,
    const ::ml_drift::TensorDescriptor& active_ids,
    const ::ml_drift::TensorDescriptor& active_scales,
    const ::ml_drift::TensorDescriptor& scales,
    const ::ml_drift::TensorDescriptor& dst, int num_experts,
    int num_dispatches, int num_active_experts) {
  FixedWorkGroupOp op;
  op.AddSrcTensor("input", input);
  ::ml_drift::BufferDescriptor int32_buffer_desc;
  int32_buffer_desc.element_type = ::ml_drift::DataType::kInt32;
  int32_buffer_desc.element_size = 1;
  op.AddSrcBuffer("inv_remap", int32_buffer_desc);
  op.AddSrcTensor("experts_packed_map", experts_packed_map);
  op.AddSrcBuffer("expert_params", int32_buffer_desc);
  op.AddSrcTensor("active_ids", active_ids);
  op.AddSrcTensor("active_scales", active_scales);
  op.AddSrcTensor("scales", scales);
  op.AddDstTensor("dst", dst);
  op.args_.AddInt("num_experts", num_experts);
  op.args_.AddInt("num_dispatches", num_dispatches);
  op.args_.AddInt("num_active_experts", num_active_experts);
  const ::ml_drift::BHWC dst_shape = dst.GetBHWCShape();
  op.SetGridSize(::ml_drift::int3(::ml_drift::DivideRoundUp(dst_shape.c, 4),
                                  dst_shape.w, 1));
  op.work_group_size_ = ::ml_drift::int3(32, 1, 1);
  op.code_ = R"(
MAIN_FUNCTION($0) {
  int s = ucl::GetGlobalId<0>();
  int x = ucl::GetGlobalId<1>();
  if (s >= args.dst.Slices() || x >= args.dst.Width()) {
    return;
  }
  int last_expert = args.num_experts - 1;
  int total_valid = args.expert_params.Read(last_expert) +
                    args.expert_params.Read(args.num_experts + last_expert);
  float4 sum = ucl::Init<float4>(0.0f);
  for (int ae_id = 0; ae_id < args.num_active_experts; ++ae_id) {
    int expert_id;
    args.active_ids.ReadPerChannel<int>(expert_id, x, 0, ae_id, 0);
    if (expert_id < 0 || expert_id >= args.scales.Channels()) {
      continue;
    }
    int inv_idx = x * args.num_active_experts + ae_id;
    if (inv_idx < 0 || inv_idx >= args.num_dispatches) {
      continue;
    }
    int packed_idx = args.inv_remap.Read(inv_idx);
    if (packed_idx < 0 || packed_idx >= total_valid ||
        packed_idx >= args.experts_packed_map.Width() ||
        packed_idx >= args.input.Width()) {
      continue;
    }
    int4 coords = args.experts_packed_map.Read(packed_idx, 0, 0);
    if (coords.x != ae_id || coords.y != x) {
      continue;
    }
    float scale_value;
    args.scales.ReadPerChannel<float>(scale_value, 0, 0, expert_id, 0);
    float4 in_value = ucl::Convert<float4>(args.input.Read(packed_idx, 0, s, 0));
    float active_scale;
    args.active_scales.ReadPerChannel<float>(active_scale, x, 0, ae_id, 0);
    sum += in_value * (scale_value * active_scale);
  }
  args.dst::type res_value = ucl::Convert<args.dst::type>(sum);
  args.dst.Write(res_value, x, 0, s, 0);
}
)";
  return std::make_unique<FixedWorkGroupOp>(std::move(op));
}

class ScaleWithBatchIdsOp : public ::ml_drift::GPUOperation {
 public:
  ScaleWithBatchIdsOp() = default;
  ::ml_drift::int3 GetGridSize() const override {
    return ::ml_drift::int3(dst_[0]->Width() * dst_[0]->Batch(),
                            dst_[0]->Height(), dst_[0]->Slices());
  }

  ScaleWithBatchIdsOp(ScaleWithBatchIdsOp&& operation) = default;
  ScaleWithBatchIdsOp& operator=(ScaleWithBatchIdsOp&& operation) = default;
  ScaleWithBatchIdsOp(const ScaleWithBatchIdsOp&) = delete;
  ScaleWithBatchIdsOp& operator=(const ScaleWithBatchIdsOp&) = delete;
};

// Emits a clamped tanh assignment (`float4 <dst_var> = tanh(clamp(<src_expr>,
// -10, 10));`) into `body`, avoiding NaN overflows on large inputs and using
// `native_exp` on Adreno/Mali OpenCL where builtin `tanh()` is slow or spills
// registers (matching `ClampedTanh` in ml_drift elementwise.cc).
void AppendClampedTanh(const ::ml_drift::GpuInfo& gpu_info,
                       const std::string& src_expr, const std::string& dst_var,
                       std::string* body) {
  const std::string clamped_var = dst_var + "_clamped";
  *body += "  float4 " + clamped_var + " = clamp(" + src_expr +
           ", ucl::Init<float4>(-10.0f), ucl::Init<float4>(10.0f));\n";
  if (gpu_info.IsApiOpenCl() && (gpu_info.IsAdreno() || gpu_info.IsMali())) {
    const std::string exp_var = dst_var + "_exp";
    *body += "  float4 " + exp_var + " = native_exp(2.0f * " + clamped_var +
             ");\n";
    *body += "  float4 " + dst_var + " = (" + exp_var +
             " - ucl::Init<float4>(1.0f)) / (" + exp_var +
             " + ucl::Init<float4>(1.0f));\n";
  } else {
    *body += "  float4 " + dst_var + " = tanh(" + clamped_var + ");\n";
  }
}

// Builds a 1-input linkable `ElementwiseDescriptor` for MoE gate activation
// (SiLU, softcapped SiLU, or clamped GELU-tanh) so ML Drift's `LinkNodes` fuses
// it directly into the `gate` projection epilogue with zero extra dispatches.
::ml_drift::ElementwiseDescriptor CreateMoeGateActivationDesc(
    const ::ml_drift::GpuInfo& gpu_info, ::ml_drift::DataType data_type,
    MoeExpertsAttributes::Activation activation, float gate_softcap) {
  ::ml_drift::ElementwiseDescriptor op_desc;
  std::string body = "  float4 g = ucl::Convert<float4>(in_value);\n";
  if (activation == MoeExpertsAttributes::Activation::kSilu) {
    // Clamp `-g` before `exp` so large negative values cannot overflow FP32.
    body +=
        "  float4 neg_g = clamp(-g, ucl::Init<float4>(-40.0f), "
        "ucl::Init<float4>(40.0f));\n"
        "  float4 sig = ucl::Init<float4>(1.0f) / "
        "(ucl::Init<float4>(1.0f) + exp(neg_g));\n";
    if (gate_softcap > 0.0f) {
      op_desc.args.AddFloat("inv_gate_cap", 1.0f / gate_softcap);
      op_desc.args.AddFloat("gate_cap", gate_softcap);
      AppendClampedTanh(gpu_info, "g * args.inv_gate_cap", "g_tanh", &body);
      body += "  float4 act = (g_tanh * args.gate_cap) * sig;\n";
    } else {
      body += "  float4 act = g * sig;\n";
    }
  } else {
    // gelu_tanh(g) = 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3))).
    // Clamp `g` before cubing so `g^3` cannot overflow, and clamp the `tanh`
    // input to [-10, 10] (matching `kGeluTanhApprox` / `ClampedTanh`) so large
    // negative values never overflow `exp` or trigger WGSL UB / Apple GPU NaNs.
    body +=
        "  float4 g_c = clamp(g, ucl::Init<float4>(-10.0f), "
        "ucl::Init<float4>(10.0f));\n"
        "  float4 tanh_in = 0.7978845608f * (g_c + 0.044715f * g_c * g_c * "
        "g_c);\n";
    AppendClampedTanh(gpu_info, "tanh_in", "gelu_tanh", &body);
    body +=
        "  float4 act = 0.5f * g * (ucl::Init<float4>(1.0f) + gelu_tanh);\n";
  }
  body += "  out_value = ucl::Convert<" +
          ::ml_drift::ToUclDataType(data_type, 4) + ">(act);\n";
  op_desc.code = std::move(body);
  return op_desc;
}

// Builds a 2-input linkable `ElementwiseDescriptor` computing
// `cap(in_value, up_softcap) * in2_value` so ML Drift's `LinkNodes` fuses it
// directly into the `ff1` projection epilogue (keeping `ff1` in registers).
::ml_drift::ElementwiseDescriptor CreateMoeUpSoftcapMulDesc(
    const ::ml_drift::GpuInfo& gpu_info, ::ml_drift::DataType data_type,
    float up_softcap) {
  ::ml_drift::ElementwiseDescriptor op_desc;
  op_desc.args.AddFloat("inv_up_cap", 1.0f / up_softcap);
  op_desc.args.AddFloat("up_cap", up_softcap);
  std::string body =
      "  float4 u = ucl::Convert<float4>(in_value);\n"
      "  float4 g_act = ucl::Convert<float4>(in2_value);\n";
  AppendClampedTanh(gpu_info, "u * args.inv_up_cap", "u_tanh", &body);
  body += "  float4 res = (u_tanh * args.up_cap) * g_act;\n";
  body += "  out_value = ucl::Convert<" +
          ::ml_drift::ToUclDataType(data_type, 4) + ">(res);\n";
  op_desc.code = std::move(body);
  return op_desc;
}

std::unique_ptr<::ml_drift::GPUOperation> CreateScaleWithBatchIds(
    const ::ml_drift::TensorDescriptor& input,
    const ::ml_drift::TensorDescriptor& active_ids,
    const ::ml_drift::TensorDescriptor& active_scales,
    const ::ml_drift::TensorDescriptor& scales,
    const ::ml_drift::TensorDescriptor& dst, bool transposed_ae_s) {
  ScaleWithBatchIdsOp op;
  op.AddSrcTensor("input", input);
  op.AddSrcTensor("active_ids", active_ids);
  op.AddSrcTensor("active_scales", active_scales);
  op.AddSrcTensor("scales", scales);
  op.AddDstTensor("dst", dst);
  op.tensor_to_grid_ = ::ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
  const std::string loop_bound =
      transposed_ae_s ? "args.input.Height()" : "args.input.Width()";
  const std::string read_expr = transposed_ae_s
                                    ? "args.input.Read(x, ae_id, s, b)"
                                    : "args.input.Read(ae_id, x, s, b)";
  op.code_ = R"(
MAIN_FUNCTION($0) {
  int linear_id = ucl::GetGlobalId<0>();
  int x = linear_id / args.dst.Batch();
  int b = linear_id % args.dst.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.dst.Width() || y >= args.dst.Height() ||
      s >= args.dst.Slices()) {
    return;
  }
  float4 sum = ucl::Init<float4>(0.0f);
  for (int ae_id = 0; ae_id < )" +
             loop_bound + R"(; ++ae_id) {
    int expert_id;
    args.active_ids.ReadPerChannel<int>(expert_id, x, 0, ae_id, b);
    float scale_value;
    args.scales.ReadPerChannel<float>(scale_value, 0, 0, expert_id, 0);
    float4 in_value = ucl::Convert<float4>()" +
             read_expr + R"();
    float active_scale;
    args.active_scales.ReadPerChannel<float>(active_scale, x, 0, ae_id, b);
    sum += in_value * (scale_value * active_scale);
  }
  args.dst::type res_value = ucl::Convert<args.dst::type>(sum);
  args.dst.Write(res_value, x, y, s, b);
}
)";
  return std::make_unique<ScaleWithBatchIdsOp>(std::move(op));
}

absl::StatusOr<::ml_drift::GpuModelBuilder::TensorHandle>
CreateDispatchTokenIndices(::ml_drift::GpuModelBuilder* model_builder,
                           int sequence_size, int num_active_experts) {
  const int num_dispatches = sequence_size * num_active_experts;
  ::ml_drift::TensorInt32 token_indices;
  token_indices.shape = ::ml_drift::BHWC(1, 1, 1, num_dispatches);
  token_indices.data.resize(num_dispatches);
  for (int token = 0; token < sequence_size; ++token) {
    for (int route = 0; route < num_active_experts; ++route) {
      token_indices.data[token * num_active_experts + route] = token;
    }
  }
  ::ml_drift::TensorDescriptor token_indices_desc(
      ::ml_drift::DataType::kInt32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kHWC);
  token_indices_desc.UploadData(token_indices);
  return model_builder->AddConstantTensor(std::move(token_indices_desc));
}

// Returns true if `weights` were already repacked into the GPU weights layout
// (e.g. by SharedMemoryManager for shared constant tensors), in which case
// WeightsConversion must be skipped.
bool IsPrepackedWeights(
    const ::ml_drift::GpuModelBuilder::TensorHandle& weights) {
  const ::ml_drift::DataType type = weights.tensor_desc.GetDataType();
  return type == ::ml_drift::DataType::kUint32 ||
         type == ::ml_drift::DataType::kUint16 ||
         type == ::ml_drift::DataType::kUint8 ||
         type == ::ml_drift::DataType::kUint4 ||
         type == ::ml_drift::DataType::kUint2;
}

absl::StatusOr<::ml_drift::GpuModelBuilder::TensorHandle> ScaleWithBatchIds(
    ::ml_drift::GpuModelBuilder* model_builder,
    const ::ml_drift::GpuModelBuilder::TensorHandle& input,
    const ::ml_drift::GpuModelBuilder::TensorHandle& active_ids,
    const ::ml_drift::GpuModelBuilder::TensorHandle& active_scales,
    const ::ml_drift::GpuModelBuilder::TensorHandle& scales,
    bool transposed_ae_s) {
  const ::ml_drift::BHWC input_shape = input.tensor_desc.GetBHWCShape();
  const ::ml_drift::BHWC ids_shape = active_ids.tensor_desc.GetBHWCShape();
  const ::ml_drift::BHWC weights_shape =
      active_scales.tensor_desc.GetBHWCShape();
  const int input_seq = transposed_ae_s ? input_shape.w : input_shape.h;
  const int input_ae = transposed_ae_s ? input_shape.h : input_shape.w;
  if (input_seq != ids_shape.w || input_ae != ids_shape.c ||
      ids_shape != weights_shape) {
    return absl::InvalidArgumentError(
        "MoE ScaleWithBatchIds requires input [B, S, AE, D] (or [B, AE, S, D] "
        "when transposed) and active_ids / active_scales [B, 1, S, AE].");
  }
  const ::ml_drift::BHWC dst_shape(input_shape.b, 1, input_seq, input_shape.c);
  ::ml_drift::GpuModelBuilder::TensorHandle dst =
      model_builder->AddTensor(dst_shape, input.tensor_desc.GetDataType());
  model_builder->AddGpuOperation(
      {input, active_ids, active_scales, scales}, {dst},
      CreateScaleWithBatchIds(input.tensor_desc, active_ids.tensor_desc,
                              active_scales.tensor_desc, scales.tensor_desc,
                              dst.tensor_desc, transposed_ae_s),
      "moe_scale_with_batch_ids");
  return dst;
}

using TensorHandle = ::ml_drift::GpuModelBuilder::TensorHandle;
struct DecodeProjection {
  TensorHandle weights;
  TensorHandle scale;
  ::ml_drift::OHWI shape;
};
using Precision = ::ml_drift::CalculationsPrecision;

::ml_drift::GpuModelBuilder::Weights BuildExpertWeights(
    ::ml_drift::GpuModelBuilder* model_builder,
    const ::ml_drift::GpuModelBuilder::TensorHandle& src,
    const ::ml_drift::GpuModelBuilder::TensorHandle& weights,
    const MoeScaleTensor* weight_scale,
    const ::ml_drift::GpuModelBuilder::TensorHandle* shared_weight_scale,
    int input_channels, int output_channels, int num_experts,
    MoeExpertsAttributes::WeightType weight_type, float weight_zero_point) {
  const ::ml_drift::OHWI weights_shape(output_channels, num_experts, 1,
                                       input_channels);
  ::ml_drift::WeightsDescription weights_desc =
      weight_type == MoeExpertsAttributes::WeightType::kInt2
          ? model_builder->GetFullyConnectedInt2WeightsDesc(weights_shape)
      : weight_type == MoeExpertsAttributes::WeightType::kInt4
          ? model_builder->GetFullyConnectedInt4WeightsDesc(weights_shape)
      : weight_type == MoeExpertsAttributes::WeightType::kInt8
          ? model_builder->GetFullyConnectedInt8WeightsDesc(weights_shape)
          : model_builder->GetFullyConnectedWeightsDesc(
                src.tensor_desc.GetDataType(), weights_shape);

  ::ml_drift::GpuModelBuilder::TensorHandle scale_handle;
  ::ml_drift::GpuModelBuilder::TensorHandle* scale_handle_ptr = nullptr;
  if (shared_weight_scale != nullptr) {
    // The scale tensor is shared across subgraphs: SharedMemoryManager already
    // converted it to the GPU scale layout, so it is used as is instead of
    // uploading a private copy per subgraph.
    scale_handle = *shared_weight_scale;
    scale_handle_ptr = &scale_handle;
  } else if (weight_scale != nullptr && !weight_scale->empty()) {
    auto scale_desc = ::ml_drift::ScaleOrZeroPointToTensorDesc(
        model_builder->gpu_info(), *weight_scale,
        src.tensor_desc.GetDataType());
    scale_handle = model_builder->AddConstantTensor(std::move(scale_desc));
    scale_handle_ptr = &scale_handle;
  }

  ::ml_drift::GpuModelBuilder::TensorHandle zp_handle;
  ::ml_drift::GpuModelBuilder::TensorHandle* zp_handle_ptr = nullptr;
  // TODO(b/585390762): Plumb `scalar_zero_point` through
  // `GpuModelBuilder::Weights` and
  // `ReadScaleZeroPointBlock`/`ReadScaleZeroPointLinear` in
  // `third_party/ml_drift` to avoid materializing a scale-shaped constant
  // zero-point tensor per subgraph.
  if (weight_zero_point != 0.0f && scale_handle_ptr != nullptr &&
      weight_scale != nullptr) {
    MoeScaleTensor zp_tensor;
    zp_tensor.shape = weight_scale->shape;
    zp_tensor.data.assign(zp_tensor.shape.DimensionsProduct(),
                          weight_zero_point);
    auto zp_desc = ::ml_drift::ScaleOrZeroPointToTensorDesc(
        model_builder->gpu_info(), zp_tensor, src.tensor_desc.GetDataType());
    zp_handle = model_builder->AddConstantTensor(std::move(zp_desc));
    zp_handle_ptr = &zp_handle;
  }

  ::ml_drift::GpuModelBuilder::Weights result;
  result.shape = weights_shape;
  result.desc = weights_desc;
  if (scale_handle_ptr != nullptr) {
    result.scale = *scale_handle_ptr;
    // The scale tensor carries its own layout: [out_channels, experts, 1,
    // blocks_per_row]. Taking it verbatim means a per-output-channel scale
    // (blocks_per_row == 1) and a blockwise scale are handled by the same
    // code path; the kernel indexes it by expert and block already.
    result.scale_zp_shape = weight_scale->shape;
  }
  if (zp_handle_ptr != nullptr) {
    result.zero_point = *zp_handle_ptr;
  }
  if (IsPrepackedWeights(weights)) {
    result.weights = weights;
  } else {
    std::vector<::ml_drift::GpuModelBuilder::TensorHandle> converted_weights =
        model_builder->WeightsConversion(weights, ::ml_drift::Layout::kOHWI,
                                         result.desc, result.shape,
                                         scale_handle_ptr, zp_handle_ptr);
    result.weights = converted_weights[0];
  }
  return result;
}

absl::StatusOr<::ml_drift::GpuModelBuilder::TensorHandle> ApplyHiddenRotation(
    ::ml_drift::GpuModelBuilder* model_builder,
    const ::ml_drift::GpuModelBuilder::TensorHandle& hidden,
    const MoeScaleTensor* hidden_rot_q2, const MoeScaleTensor* hidden_rot_q1) {
  if (hidden_rot_q2 == nullptr || hidden_rot_q2->empty()) {
    return hidden;
  }
  const ::ml_drift::BHWC orig_shape = hidden.tensor_desc.GetBHWCShape();
  const int64_t n =
      static_cast<int64_t>(orig_shape.b) * orig_shape.h * orig_shape.w;
  const int hidden_dim = orig_shape.c;
  const int d = hidden_rot_q2->shape.o;
  if (d <= 0 || hidden_dim % d != 0) {
    return absl::InvalidArgumentError(
        "MoE hidden_rot_q2 dimension must positively divide hidden_dim.");
  }
  const int m = hidden_dim / d;
  const int64_t nm = n * m;
  if (n > std::numeric_limits<int>::max() ||
      nm > std::numeric_limits<int>::max()) {
    return absl::InvalidArgumentError(
        "MoE hidden rotation Stage 1 reshape width overflows 32-bit int.");
  }
  const bool has_q1 = hidden_rot_q1 != nullptr && !hidden_rot_q1->empty();
  const int64_t nd = n * d;
  if (has_q1 && nd > std::numeric_limits<int>::max()) {
    return absl::InvalidArgumentError(
        "MoE hidden rotation Stage 2 reshape width overflows 32-bit int.");
  }

  // Stage 1: intra-block X @ Q2 (`hidden_rot_q2` stores Q2^T in OHWI [d,1,1,d]).
  auto x = MaybeReshape(model_builder, hidden,
                        ::ml_drift::BHWC(1, 1, static_cast<int>(nm), d));
  ::ml_drift::FullyConnectedAttributes q2_attr;
  q2_attr.weights = *hidden_rot_q2;
  x = model_builder->FullyConnected(x, q2_attr);

  // Stage 2 (optional): cross-block Q1 @ X (`hidden_rot_q1` stores Q1 [m,1,1,m]).
  if (has_q1) {
    x = MaybeReshape(model_builder, x,
                     ::ml_drift::BHWC(1, static_cast<int>(n), m, d));
    x = model_builder->Transpose(x, ::ml_drift::BHWC(0, 1, 3, 2));
    x = MaybeReshape(model_builder, x,
                     ::ml_drift::BHWC(1, 1, static_cast<int>(nd), m));
    ::ml_drift::FullyConnectedAttributes q1_attr;
    q1_attr.weights = *hidden_rot_q1;
    x = model_builder->FullyConnected(x, q1_attr);
    x = MaybeReshape(model_builder, x,
                     ::ml_drift::BHWC(1, static_cast<int>(n), d, m));
    x = model_builder->Transpose(x, ::ml_drift::BHWC(0, 1, 3, 2));
  }
  return MaybeReshape(model_builder, x, orig_shape);
}

constexpr char kDecodeGateUp[] = "moe_decode_gate_up";
constexpr char kDecodeDownCombine[] = "moe_decode_down_combine";

// Ask the batch-ID FC generator for the arithmetic partition on this GPU.
// Its Y size depends on compute units, input width, output width and routes.
absl::StatusOr<::ml_drift::int3> FcWorkGroup(
    ::ml_drift::GpuModelBuilder* builder, const DecodeProjection& w,
    const TensorHandle& src, const TensorHandle& ids, int routes, int block,
    Precision precision, MetalMoeSelection::FcFactory create_fc) {
  ::ml_drift::ExternalWeights ext;
  ext.shape = w.shape;
  ext.desc = builder->GetFullyConnectedInt4WeightsDesc(w.shape);
  ext.scale_zp_shape =
      ::ml_drift::OHWI(w.shape.o, w.shape.h, 1, w.shape.i / block);
  ext.scale = &w.scale.tensor_desc;
  ::ml_drift::BHWC shape(1, routes, 1, w.shape.o);
  ::ml_drift::TensorDescriptor dst;
  src.tensor_desc.CopyWithoutData(&dst);
  dst.SetBHWCShape(shape);
  ABSL_ASSIGN_OR_RETURN(
      auto fc, create_fc(builder->gpu_info(), precision, src.tensor_desc,
                         ids.tensor_desc, dst, ext, nullptr, &shape));
  return fc.work_group_size_;
}

// Each OHWI word holds four signed input nibbles for one output channel.
// Transpose four such words and flip the sign bits to get the FC's uint2 tile.
std::string ReadDecodeTile(const DecodeProjection& w) {
  if (IsPrepackedWeights(w.weights)) {
    return R"(    int linear_i4o4 = src_s * args.dst.Slices() + dst_s;
    linear_i4o4 += w_batch_id * args.src.Slices() * args.dst.Slices();
    uint2 w = args.weights.Read(linear_i4o4);
)";
  }
  return absl::StrReplaceAll(
      R"(    int base = dst_s * 4 * STRIDE + w_batch_id * args.src.Slices() + src_s;
    ushort4 raw(args.weights.Read(base), args.weights.Read(base + STRIDE),
                args.weights.Read(base + 2 * STRIDE), args.weights.Read(base + 3 * STRIDE));
    uint4 biased = uint4(raw ^ ushort4(0x8888));
    uint4 shift = uint4(0, 4, 8, 12);
    uint4 tile = ((uint4(biased.x) >> shift) & 15u) |
                 (((uint4(biased.y) >> shift) & 15u) << 4) |
                 (((uint4(biased.z) >> shift) & 15u) << 8) |
                 (((uint4(biased.w) >> shift) & 15u) << 12);
    uint2 w = uint2(tile.x | (tile.y << 16), tile.z | (tile.w << 16));
)",
      {{"STRIDE", std::to_string(w.shape.h * (w.shape.i / 4))}});
}

// Emit the FC body at each use site. Each invocation has its own accumulator,
// scale, bias, decoded tile and threadgroup reduction in the generated kernel.
std::string DecodeFcPass(const DecodeProjection& w, const std::string& name,
                         int block, ::ml_drift::int3 group, Precision precision,
                         const std::string& scratch) {
  const int rows = group.y;
  const std::string first = rows == 1 ? "0" : "tid.y";
  const std::string stride = std::to_string(rows);
  const bool blocked = w.shape.i != block;
  const auto layout = w.scale.tensor_desc.GetLayout();
  std::string coords = "dst_s";
  if (layout != ::ml_drift::Layout::kLinear) {
    coords += w.shape.h == 1 ? ", 0" : ", w_batch_id";
    coords += blocked ? ", src_group_id" : ", 0";
    if (layout == ::ml_drift::Layout::kBHWC) coords += ", 0";
  }
  const std::string scale_read =
      "w_scale = args.weights_scale.Read<SType>(" + coords + ");\n";
  std::string code = "  AccType r_sp0 = ucl::Init<AccType>(0.f);\n";
  if (rows != 1) code += "  if (dst_s < args.dst.Slices()) {\n";
  code += "  Type w_scale;\n  Type w_bias;\n";
  if (blocked) {
    code += "  for (int src_group_id = " + first +
            "; src_group_id < args.src_groups; src_group_id += " + stride +
            ") {\n";
    code += "    " + scale_read +
            "    w_bias = -w_scale * ucl::Init<Type>(8.0f);\n";
    code +=
        R"(  for (int src_sub_id = 0; src_sub_id < args.src_group_size; src_sub_id += 1) {
    int src_s = src_group_id * args.src_group_size + src_sub_id;
)";
  } else {
    code +=
        "  " + scale_read + "  w_bias = -w_scale * (ucl::Init<Type>(8.0f));\n";
    code += "  for (int src_s = " + first +
            "; src_s < args.src.Slices(); src_s += " + stride + ") {\n";
  }
  code +=
      R"(    Type v0 = args.src.Read(0, min(dst_h, args.src.Height() - 1), src_s, 0);
    Type w0, w1, w2, w3;
)";
  code += ReadDecodeTile(w);
  code += "    ucl::U32x2ToU4x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
  code += ::ml_drift::fc::WeightsScaleAddBias("w_scale", "w_bias", true, false);
  code +=
      ::ml_drift::fc::AccumulateFloat("r_sp0", "v0", precision, true, false);
  // Match the Metal FC's wide-output workaround, including its alignment test.
  if (rows == 1 && w.shape.o / 4 >= 16384 && (w.shape.o / 4) % group.x == 0) {
    code += "    ucl::SyncThreads<WorkGroup, None>();\n";
  }
  if (blocked) code += "  }\n";
  code += "  }\n";
  if (rows != 1) {
    code += "  }\n";
    code += ::ml_drift::fc::GetReductionCode(0, 0, 1, "tid.x", "tid.y", stride,
                                             scratch);
  }
  const std::string scalar = precision == Precision::kF32 ? "float" : "half";
  const char* acc = precision == Precision::kF16 ? "half4" : "float4";
  return absl::StrReplaceAll(code, {{"SType", scalar},
                                    {"Type", scalar + "4"},
                                    {"AccType", acc},
                                    {"args.weights", "args." + name}});
}

std::string FcScratch(const std::string& name, ::ml_drift::int3 group,
                      Precision precision) {
  if (group.y == 1) return "";
  const std::string acc = precision == Precision::kF16 ? "half4" : "float4";
  return "  __local " + acc + " " + name + "[" +
         std::to_string(group.x * group.y) + "];\n";
}

void BindProjection(DecodeWorkGroupOp* op, const std::string& name,
                    const DecodeProjection& w) {
  ::ml_drift::BufferDescriptor word;
  const bool packed = IsPrepackedWeights(w.weights);
  word.element_type =
      packed ? ::ml_drift::DataType::kUint32 : ::ml_drift::DataType::kUint16;
  word.element_size = packed ? 2 : 1;
  op->AddSrcBuffer(name, word);
  op->AddSrcTensor(name + "_scale", w.scale.tensor_desc);
}

uint64_t RoutedBytes(const DecodeProjection& w, int routes) {
  return (w.weights.tensor_desc.GetMemorySizeInBytes() +
          w.scale.tensor_desc.GetMemorySizeInBytes()) /
         w.shape.h * routes;
}

// Only reached by a routed plane. Each workgroup determines its own expert.
// One group also stores two complete vec4s of IDs and scores for DecodeDown.
std::string DecodeRouterCode(::ml_drift::int3 group) {
  const int threads = group.x * group.y;
  const int lanes = std::min(32, threads);
  const int keys = 4 * ::ml_drift::DivideRoundUp(64, lanes);
  return absl::StrReplaceAll(R"(
  int thread_id = ucl::GetLocalId<1>() * GROUP_X + ucl::GetLocalId<0>();
  __local float2 partial[64];
  __local int selected_expert;

  // The 64 logical float4 reducers and both eight-way merges of Softmax1x1.
  float initial_max = args.logits.Read<float>(0, 0, 0, 0).x;
  for (int s = thread_id; s < 64; s += THREADS) {
    float4 v = args.logits.Read<float>(0, 0, s, 0);
    float m = max(max(max(max(v.x, v.y), v.z), v.w), initial_max);
    partial[s] = float2(dot(float4(1.f), exp(v - m)), m);
  }
  for (int stride = 1; stride <= 8; stride *= 8) {
    ucl::SyncThreads<WorkGroup, Local>();
    for (int base = thread_id * 8 * stride; base < 64;
         base += THREADS * 8 * stride) {
      float2 value = partial[base];
      for (int j = 1; j < 8; ++j) {
        float2 other = partial[base + stride * j];
        float m = max(value.y, other.y);
        other.x *= exp(other.y - m);
        value.x *= exp(value.y - m);
        value.x += other.x;
        value.y = m;
      }
      partial[base] = value;
    }
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (ucl::GetSubGroupId() == 0) {
    int router_lane = ucl::GetSubGroupLocalId();
    float inv = 1.f / partial[0].x;
    uint keys[KEYS];
    for (int i = 0; i < KEYS; ++i) keys[i] = 0u;
    for (int s = router_lane; s < 64; s += LANES) {
      float4 v = args.logits.Read<float>(0, 0, s, 0);
      half4 p = half4(exp(v - partial[0].y) * inv);
      for (int c = 0; c < 4; ++c) {
        int expert = s * 4 + c;
        // Positive FP16 bits sort numerically. Prefer the lower ID on a tie.
        keys[(s / LANES) * 4 + c] =
            ((uint(as_type<ushort>(p[c])) + 1u) << 8) | uint(255 - expert);
      }
    }
    bool writer = dst_h == 0 && ucl::GetGroupId<0>() == 0;
    int4 ids[2];
    half4 scores[2];
    for (int j = 0; j <= (writer ? 7 : dst_h); ++j) {
      uint local_max = 0;
      for (int i = 0; i < KEYS; ++i) local_max = max(local_max, keys[i]);
      uint winner = simd_max(local_max);
      if (router_lane == 0) {
        int expert = 255 - int(winner & 255u);
        if (j == dst_h) selected_expert = expert;
        if (writer) {
          ids[j / 4][j % 4] = expert;
          scores[j / 4][j % 4] = as_type<half>(ushort((winner >> 8) - 1u));
        }
      }
      for (int i = 0; i < KEYS; ++i) {
        if (keys[i] == winner) keys[i] = 0;
      }
    }
    if (writer && router_lane == 0) {
      // ReduceSum over two channel slices and the stored FP16 denominator.
      float4 sum = float4(scores[0]) + float4(scores[1]);
      sum.x += sum.y;
      sum.x += sum.z;
      sum.x += sum.w;
      volatile half denominator = half(sum.x);
      for (int s = 0; s < 2; ++s) {
        args.route_ids.Write(ids[s], 0, 0, s, 0);
        args.route_scores.Write(scores[s] / half4(denominator), 0, 0, s, 0);
      }
    }
  }
  ucl::SyncThreads<WorkGroup, Local>();
  w_batch_id = selected_expert;
)",
                             {{"THREADS", std::to_string(threads)},
                              {"GROUP_X", std::to_string(group.x)},
                              {"LANES", std::to_string(lanes)},
                              {"KEYS", std::to_string(keys)}});
}

std::unique_ptr<DecodeWorkGroupOp> DecodeGateUp(
    const TensorHandle& src, const TensorHandle& ids,
    const DecodeProjection& gate, const DecodeProjection& up,
    const TensorHandle& hidden, int routes, int block, ::ml_drift::int3 group,
    Precision precision,
    const ::ml_drift::ElementwiseDescriptor& gate_activation,
    const SharedExpert* shared) {
  auto op = std::make_unique<DecodeWorkGroupOp>(kDecodeGateUp);
  op->AddSrcTensor("src", src.tensor_desc);
  const bool router = shared && shared->router_logits.has_value();
  const auto& route_input = router ? *shared->router_logits : ids;
  op->AddSrcTensor(router ? "logits" : "ids", route_input.tensor_desc);
  BindProjection(op.get(), "gate_w", gate);
  BindProjection(op.get(), "up_w", up);
  op->AddDstTensor("dst", hidden.tensor_desc);
  op->work_group_size_ = group;
  op->SetGridSize(::ml_drift::int3(gate.shape.o / 4, group.y, routes));
  op->read_size_ = RoutedBytes(gate, routes) + RoutedBytes(up, routes) +
                   2 * src.tensor_desc.GetMemorySizeInBytes() +
                   route_input.tensor_desc.GetMemorySizeInBytes();
  op->flops_ = uint64_t{4} * routes * gate.shape.i * gate.shape.o;
  op->args_.AddInt("src_groups", gate.shape.i / block);
  op->args_.AddInt("src_group_size", block / 4);
  op->code_ = "MAIN_FUNCTION($0) {";
  if (shared) {
    AddSharedGateCode(*shared, routes, gate.shape.o / 4, group, block,
                      precision, op.get());
  }
  op->code_ += R"(
  int dst_s = ucl::GetGlobalId<0>();
  int dst_h = ucl::GetGroupId<2>();
  int w_batch_id;
)";
  op->code_ +=
      router ? DecodeRouterCode(group)
             : "  args.ids.ReadPerChannel<int>(w_batch_id, 0, 0, dst_h, 0);";
  op->code_ += R"(
  int2 tid;
  tid.x = ucl::GetLocalId<0>();
  tid.y = ucl::GetLocalId<1>();
)";
  // Separate scratch keeps the last gate reduction read independent of the
  // first up store. All rows participate in both trees, including padding.
  if (group.y == 1) op->code_ += "  if (dst_s >= args.dst.Slices()) return;\n";
  op->code_ += FcScratch("gate_temp", group, precision);
  op->code_ += FcScratch("up_temp", group, precision);
  op->code_ += "  __local volatile args.dst::type activated_gate[" +
               std::to_string(group.x) + "];\n";
  op->code_ += "  args.dst::type gate_value;\n  {\n";
  op->code_ +=
      DecodeFcPass(gate, "gate_w", block, group, precision, "gate_temp");
  op->code_ +=
      R"(    if (tid.y == 0) gate_value = ucl::Convert<args.dst::type>(r_sp0);
  }
)";
  op->code_ += DecodeFcPass(up, "up_w", block, group, precision, "up_temp");
  op->code_ += R"(  if (dst_s >= args.dst.Slices()) return;
  if (tid.y != 0) return;
  args.dst::type res_value = ucl::Convert<args.dst::type>(r_sp0);
  args.dst::type activation;
)";
  op->code_ += absl::StrReplaceAll(
      gate_activation.code,
      {{"in_value", "gate_value"}, {"out_value", "activation"}});
  op->code_ += R"(  activated_gate[tid.x] = activation;
  args.dst::type second_value = activated_gate[tid.x];
  args.dst::type res_value_final = res_value * second_value;
  args.dst.Write(res_value_final, 0, dst_h, dst_s, 0);
}
)";
  return op;
}

struct DownTile {
  int cols;
  int parallel_routes;
};

DownTile PlanDownTile(::ml_drift::int3 group, int routes, int outputs) {
  // Each FC column owns a (route, output slice) pair. Preserve the FC row
  // count even when there are more routes than columns in its workgroup.
  int parallel_routes = std::min(group.x, routes);
  while (routes % parallel_routes != 0) --parallel_routes;
  int cols = group.x;
  while (cols * parallel_routes > group.x ||
         (group.y == 1 && (outputs / 4) % cols != 0)) {
    cols /= 2;
  }
  return {cols, parallel_routes};
}

std::unique_ptr<DecodeWorkGroupOp> DecodeDown(
    const TensorHandle& hidden, const TensorHandle& ids,
    const DecodeProjection& down, const TensorHandle& weights,
    const TensorHandle& scales, const TensorHandle& dst, int routes, int block,
    ::ml_drift::int3 group, DownTile tile, Precision precision,
    const SharedExpert* shared) {
  const auto [cols, parallel_routes] = tile;
  auto op = std::make_unique<DecodeWorkGroupOp>(kDecodeDownCombine);
  op->AddSrcTensor("src", hidden.tensor_desc);
  op->AddSrcTensor("ids", ids.tensor_desc);
  BindProjection(op.get(), "down_w", down);
  op->AddSrcTensor("active_scales", weights.tensor_desc);
  op->AddSrcTensor("scales", scales.tensor_desc);
  op->AddDstTensor("dst", dst.tensor_desc);
  op->work_group_size_ = ::ml_drift::int3(cols * parallel_routes, group.y, 1);
  const int tiles = ::ml_drift::DivideRoundUp(down.shape.o / 4, cols);
  op->SetGridSize(::ml_drift::int3(tiles * op->work_group_size_.x, group.y, 1));
  op->read_size_ =
      RoutedBytes(down, routes) + hidden.tensor_desc.GetMemorySizeInBytes() +
      ids.tensor_desc.GetMemorySizeInBytes() +
      weights.tensor_desc.GetMemorySizeInBytes() +
      routes * ::ml_drift::SizeOf(scales.tensor_desc.GetDataType());
  op->flops_ = uint64_t{2} * routes * down.shape.i * down.shape.o;
  op->args_.AddInt("src_groups", down.shape.i / block);
  op->args_.AddInt("src_group_size", block / 4);
  op->code_ = "constant int cols = " + std::to_string(cols) + ";\n";
  op->code_ += "constant int routes = " + std::to_string(routes) + ";\n";
  op->code_ += R"(MAIN_FUNCTION($0) {
  int2 tid;
  tid.x = ucl::GetLocalId<0>();
  tid.y = ucl::GetLocalId<1>();
  int col = tid.x % cols;
  int dst_s = ucl::GetGroupId<0>() * cols + col;
  __local args.src::type projections[routes][cols];
)";
  op->code_ += FcScratch("temp", group, precision);
  if (shared) {
    op->code_ +=
        SharedDownCode(*shared, cols, op->work_group_size_, block, precision);
  }
  if (parallel_routes == routes) {
    op->code_ += "  int dst_h = tid.x / cols;\n";
  } else {
    op->code_ += "  for (int dst_h = tid.x / cols; dst_h < routes; dst_h += " +
                 std::to_string(parallel_routes) + ") {\n";
  }
  op->code_ +=
      "  int w_batch_id;\n  args.ids.ReadPerChannel<int>(w_batch_id, 0, 0, "
      "dst_h, 0);\n";
  op->code_ += DecodeFcPass(down, "down_w", block, group, precision, "temp");
  op->code_ += R"(  if (tid.y == 0) {
    args.src::type res_value = ucl::Convert<args.src::type>(r_sp0);
    projections[dst_h][col] = res_value;
  }
)";
  // Publish each batch before reusing its reduction scratch. The last barrier
  // also publishes every stored projection to the combining columns.
  op->code_ += "  ucl::SyncThreads<WorkGroup, Local>();\n";
  if (parallel_routes != routes) op->code_ += "  }\n";
  op->code_ +=
      R"(  if (dst_s >= args.dst.Slices() || tid.y != 0 || tid.x >= cols) return;
  float4 sum = ucl::Init<float4>(0.0f);
  for (int ae_id = 0; ae_id < args.src.Height(); ++ae_id) {
    int expert_id;
    args.ids.ReadPerChannel<int>(expert_id, 0, 0, ae_id, 0);
    float scale_value;
    args.scales.ReadPerChannel<float>(scale_value, 0, 0, expert_id, 0);
    float4 in_value = ucl::Convert<float4>(projections[ae_id][col]);
    float active_scale;
    args.active_scales.ReadPerChannel<float>(active_scale, 0, 0, ae_id, 0);
    sum += in_value * (scale_value * active_scale);
  }
  args.dst::type res_value = ucl::Convert<args.dst::type>(sum);
)";
  if (shared) op->code_ += SharedCombineCode(*shared);
  op->code_ += "  args.dst.Write(res_value, 0, 0, dst_s, 0);\n}\n";
  return op;
}

bool IsSpatialVector(const TensorHandle& tensor, int size) {
  using ::ml_drift::Layout;
  const auto& d = tensor.tensor_desc;
  return d.GetBHWCShape() == ::ml_drift::BHWC(1, 1, 1, size) &&
         (d.GetLayout() == Layout::kHWC || d.GetLayout() == Layout::kBHWC);
}

bool IsDecodeFloat(const TensorHandle& tensor) {
  const auto type = tensor.tensor_desc.GetDataType();
  return type == ::ml_drift::DataType::kFloat16 ||
         type == ::ml_drift::DataType::kFloat32;
}

// Validate original and shared descriptors before adding anything to the graph.
bool SupportsDecodeProjection(const TensorHandle& w,
                              const MoeScaleTensor* scale,
                              const TensorHandle* shared_scale, int output,
                              int experts, int input, int block) {
  using ::ml_drift::BHWC;
  using ::ml_drift::DataType;
  using ::ml_drift::Layout;
  const auto& desc = w.tensor_desc;
  const int64_t elements = static_cast<int64_t>(input) * output;
  if (elements > std::numeric_limits<int>::max() / experts || !scale ||
      scale->shape != ::ml_drift::OHWI(output, experts, 1, input / block) ||
      desc.GetStorageType() != ::ml_drift::TensorStorageType::kBuffer) {
    return false;
  }
  const int bytes = elements * experts / 2;
  const bool raw = desc.GetDataType() == DataType::kInt4 &&
                   desc.GetLayout() == Layout::kLinear;
  const bool packed = desc.GetDataType() == DataType::kUint8 ||
                      desc.GetDataType() == DataType::kUint4;
  if ((!raw && !packed) || desc.GetBHWCShape() != BHWC(1, 1, 1, bytes))
    return false;
  if (!shared_scale) return scale->size() == scale->shape.DimensionsProduct();
  const auto& sd = shared_scale->tensor_desc;
  return sd.GetBHWCShape() ==
             BHWC(1, experts, output / 4, 4 * (input / block)) &&
         IsDecodeFloat(*shared_scale) &&
         (sd.GetLayout() == Layout::kHWC || sd.GetLayout() == Layout::kBHWC);
}

bool HasFp16MoeScales(const TfLiteContext* context, const MoeScaleTensor* gate,
                      const MoeScaleTensor* up, const MoeScaleTensor* down) {
  if (!context || !context->tensors) return false;
  for (const auto* scale : {gate, up, down}) {
    if (!scale || scale->id < 0 || scale->id >= context->tensors_size ||
        context->tensors[scale->id].type != kTfLiteFloat16)
      return false;
  }
  return true;
}

// `*_shared_scale` point at the block-scale tensors shared across subgraphs
// (already in the GPU scale layout) and are null when the scales come from the
// op attributes instead.
absl::Status BuildMoeExpertsGpuGraph(
    ::ml_drift::GpuModelBuilder* model_builder,
    const ::ml_drift::GpuModelBuilder::TensorHandle& src,
    const ::ml_drift::GpuModelBuilder::TensorHandle& top_weights,
    const ::ml_drift::GpuModelBuilder::TensorHandle& top_indices,
    const ::ml_drift::GpuModelBuilder::TensorHandle& gate_weight,
    const ::ml_drift::GpuModelBuilder::TensorHandle& ff1_weight,
    const ::ml_drift::GpuModelBuilder::TensorHandle& linear_weight,
    const ::ml_drift::GpuModelBuilder::TensorHandle& per_expert_scale,
    const MoeScaleTensor* gate_scale_ptr, const MoeScaleTensor* ff1_scale_ptr,
    const MoeScaleTensor* linear_scale_ptr,
    const ::ml_drift::GpuModelBuilder::TensorHandle* gate_shared_scale,
    const ::ml_drift::GpuModelBuilder::TensorHandle* ff1_shared_scale,
    const ::ml_drift::GpuModelBuilder::TensorHandle* linear_shared_scale,
    const MoeScaleTensor* hidden_rot_q2, const MoeScaleTensor* hidden_rot_q1,
    int model_dim, int hidden_dim, int num_experts, int num_active_experts,
    MoeExpertsAttributes::WeightType weight_type,
    MoeExpertsAttributes::Activation activation, float gate_softcap,
    float up_softcap, float weight_zero_point, const TfLiteContext* context,
    ::ml_drift::ValueId output_id, const ::ml_drift::BHWC& output_shape,
    const SharedExpert* shared, bool probe_decode,
    const std::set<::ml_drift::ValueId>* external_destinations,
    MetalMoeSelection* selection) {
  const ::ml_drift::BHWC src_shape = src.tensor_desc.GetBHWCShape();
  if (src_shape.b != 1) {
    return absl::InvalidArgumentError(
        "MoE experts operation requires batch size 1.");
  }
  const int sequence_size = src_shape.w;
  if (sequence_size <= 0 || num_experts <= 0 || num_active_experts <= 0) {
    return absl::InvalidArgumentError(
        "MoE experts operation requires positive sequence_size, num_experts, "
        "and num_active_experts.");
  }
  const int64_t num_dispatches_i64 =
      static_cast<int64_t>(sequence_size) * num_active_experts;
  if (num_dispatches_i64 >
      static_cast<int64_t>(std::numeric_limits<int>::max()) - 3) {
    return absl::InvalidArgumentError(
        "MoE experts dispatch count overflows 32-bit signed int.");
  }
  const int num_dispatches = static_cast<int>(num_dispatches_i64);
  const bool use_packed_groups = num_dispatches > num_experts;

  using ::ml_drift::BHWC;
  using ::ml_drift::DataType;
  if (external_destinations && model_builder->gpu_info().IsApiMetal()) {
    // Gate and up share a dispatch and its group-size arguments. Down has its
    // own dispatch and can use its own scale partition.
    const int gate_block = MoeDecodeBlockSize(
        model_dim, gate_scale_ptr ? gate_scale_ptr->shape.i : 0);
    const int down_block = MoeDecodeBlockSize(
        hidden_dim, linear_scale_ptr ? linear_scale_ptr->shape.i : 0);
    const bool decode =
        !external_destinations->count(output_id) && sequence_size == 1 &&
        !use_packed_groups &&
        weight_type == MoeExpertsAttributes::WeightType::kInt4 &&
        weight_zero_point == 0.0f && hidden_rot_q2 == nullptr &&
        HasFp16MoeScales(context, gate_scale_ptr, ff1_scale_ptr,
                         linear_scale_ptr) &&
        gate_softcap <= 0 && up_softcap <= 0 &&
        IsDecodeMetalDevice(model_builder->gpu_info(), num_active_experts) &&
        gate_block > 0 && down_block > 0 && IsSpatialVector(src, model_dim) &&
        IsDecodeFloat(src) && output_shape == src_shape &&
        IsSpatialVector(top_weights, num_active_experts) &&
        IsDecodeFloat(top_weights) &&
        IsSpatialVector(top_indices, num_active_experts) &&
        top_indices.tensor_desc.GetDataType() == DataType::kInt32 &&
        IsSpatialVector(per_expert_scale, num_experts) &&
        IsDecodeFloat(per_expert_scale) &&
        SupportsDecodeProjection(gate_weight, gate_scale_ptr, gate_shared_scale,
                                 hidden_dim, num_experts, model_dim,
                                 gate_block) &&
        SupportsDecodeProjection(ff1_weight, ff1_scale_ptr, ff1_shared_scale,
                                 hidden_dim, num_experts, model_dim,
                                 gate_block) &&
        SupportsDecodeProjection(linear_weight, linear_scale_ptr,
                                 linear_shared_scale, model_dim, num_experts,
                                 hidden_dim, down_block);
    auto emit_decode = [&]() -> absl::Status {
      auto projection = [&](const TensorHandle& w, const MoeScaleTensor& scale,
                            const TensorHandle* shared, int input, int output) {
        TensorHandle scale_handle{};
        if (shared) {
          scale_handle = *shared;
        } else {
          scale_handle.tensor_desc = ::ml_drift::ScaleOrZeroPointToTensorDesc(
              model_builder->gpu_info(), scale, src.tensor_desc.GetDataType());
        }
        return DecodeProjection{
            w, std::move(scale_handle),
            ::ml_drift::OHWI(output, num_experts, 1, input)};
      };
      auto gate = projection(gate_weight, *gate_scale_ptr, gate_shared_scale,
                             model_dim, hidden_dim);
      auto up = projection(ff1_weight, *ff1_scale_ptr, ff1_shared_scale,
                           model_dim, hidden_dim);
      auto down = projection(linear_weight, *linear_scale_ptr,
                             linear_shared_scale, hidden_dim, model_dim);
      const auto dtype = src.tensor_desc.GetDataType();
      const auto precision = model_builder->GetConvPrecision(dtype);
      const BHWC hidden_shape(1, num_active_experts, 1, hidden_dim);
      TensorHandle hidden{};
      hidden.tensor_desc = ::ml_drift::TensorDescriptor(
          dtype, model_builder->default_storage(), ::ml_drift::Layout::kHWC);
      ABSL_RETURN_IF_ERROR(hidden.tensor_desc.UpdateToSupportedStorageType(
          model_builder->gpu_info(), hidden_shape));
      hidden.tensor_desc.SetBHWCShape(hidden_shape);
      const auto create_fc =
          selection ? selection->create_fc
                    : ::ml_drift::CreateFullyConnectedWeightsBatchIds;
      ABSL_ASSIGN_OR_RETURN(
          auto gate_group,
          FcWorkGroup(model_builder, gate, src, top_indices, num_active_experts,
                      gate_block, precision, create_fc));
      ABSL_ASSIGN_OR_RETURN(
          auto down_group,
          FcWorkGroup(model_builder, down, hidden, top_indices,
                      num_active_experts, down_block, precision, create_fc));
      // The decode kernels' lane maps assume their workgroups are not clamped.
      const auto& limits = model_builder->gpu_info();
      for (const auto& group : {gate_group, down_group}) {
        if (group.x <= 0 || group.y <= 0 || group.z != 1 ||
            (limits.GetMaxWorkGroupSizeForX() > 0 &&
             group.x > limits.GetMaxWorkGroupSizeForX()) ||
            (limits.GetMaxWorkGroupSizeForY() > 0 &&
             group.y > limits.GetMaxWorkGroupSizeForY()) ||
            (limits.GetMaxWorkGroupTotalSize() > 0 &&
             int64_t{group.x} * group.y * group.z >
                 limits.GetMaxWorkGroupTotalSize())) {
          return absl::UnimplementedError(
              "MoE decode workgroup exceeds the GPU's limits.");
        }
      }
      const auto tile = PlanDownTile(down_group, num_active_experts, model_dim);
      if (shared &&
          !SharedTileFits(shared->down, tile.cols,
                          tile.cols * tile.parallel_routes * down_group.y)) {
        return absl::UnimplementedError(
            "MoE shared tile has a partial subtile");
      }
      if (probe_decode) return absl::OkStatus();

      // Commit resources only after both dispatches fit.
      if (shared && shared->router_logits) {
        // Keep subsequent builder-generated bindings at their original IDs. The
        // pinned 256-to-8 lowering creates one softmax handle, three reshape
        // handles, two TopK handles and one sum handle. These descriptors are
        // never bound to an operation and need no device storage.
        constexpr int kRouterHandles = 1 + 3 + 2 + 1;
        for (int i = 0; i < kRouterHandles; ++i) {
          model_builder->AddTensor(top_weights.tensor_desc);
        }
      }
      hidden = model_builder->AddTensor(hidden.tensor_desc);
      auto bind_scale = [&](DecodeProjection& projection,
                            const TensorHandle* bound) {
        if (!bound)
          projection.scale = model_builder->AddConstantTensor(
              std::move(projection.scale.tensor_desc));
      };
      bind_scale(gate, gate_shared_scale);
      bind_scale(up, ff1_shared_scale);
      bind_scale(down, linear_shared_scale);
      const auto& route_input = shared && shared->router_logits
                                    ? *shared->router_logits
                                    : top_indices;
      std::vector<TensorHandle> gate_inputs = {
          src, route_input, gate.weights, gate.scale, up.weights, up.scale};
      std::vector<TensorHandle> gate_outputs = {hidden};
      std::vector<TensorHandle> down_inputs = {hidden,       top_indices,
                                               down.weights, down.scale,
                                               top_weights,  per_expert_scale};
      auto gate_op =
          DecodeGateUp(src, top_indices, gate, up, hidden, num_active_experts,
                       gate_block, gate_group, precision,
                       CreateMoeGateActivationDesc(model_builder->gpu_info(),
                                                   dtype, activation, 0.0f),
                       shared);
      ABSL_ASSIGN_OR_RETURN(auto dst, model_builder->GetTensor(output_id));
      auto down_op = DecodeDown(
          hidden, top_indices, down, top_weights, per_expert_scale, dst,
          num_active_experts, down_block, down_group, tile, precision, shared);
      if (shared) {
        const int shared_dim = shared->down.shape.i;
        auto shared_hidden =
            model_builder->AddTensor(BHWC(1, 1, 1, shared_dim), dtype);
        auto dot = model_builder->AddTensor(BHWC(1, 1, 1, 4), dtype);
        BindSharedProjection(gate_op.get(), shared->gate_up);
        gate_op->AddSrcTensor("shared_row", shared->row.tensor_desc);
        gate_op->AddDstTensor("shared_hidden", shared_hidden.tensor_desc);
        gate_op->AddDstTensor("shared_dot", dot.tensor_desc);
        gate_inputs.insert(
            gate_inputs.end(),
            {shared->gate_up.weights, shared->gate_up.scale, shared->row});
        if (shared->gate_up.zero_point) {
          const auto& zp = *shared->gate_up.zero_point;
          gate_op->AddSrcTensor("shared_zero_point", zp.tensor_desc);
          gate_inputs.push_back(zp);
          gate_op->read_size_ += zp.tensor_desc.GetMemorySizeInBytes();
        }
        gate_outputs.insert(gate_outputs.end(), {shared_hidden, dot});
        gate_op->read_size_ +=
            shared->gate_up.weights.tensor_desc.GetMemorySizeInBytes() +
            shared->gate_up.scale.tensor_desc.GetMemorySizeInBytes() +
            shared->row.tensor_desc.GetMemorySizeInBytes();
        gate_op->flops_ += uint64_t{4} * model_dim * shared_dim + 2 * model_dim;
        BindSharedProjection(down_op.get(), shared->down);
        down_op->AddSrcTensor("shared_hidden", shared_hidden.tensor_desc);
        down_op->AddSrcTensor("shared_dot", dot.tensor_desc);
        down_inputs.insert(
            down_inputs.end(),
            {shared->down.weights, shared->down.scale, shared_hidden, dot});
        if (shared->down.zero_point) {
          const auto& zp = *shared->down.zero_point;
          down_op->AddSrcTensor("shared_zero_point", zp.tensor_desc);
          down_inputs.push_back(zp);
          down_op->read_size_ += zp.tensor_desc.GetMemorySizeInBytes();
        }
        down_op->read_size_ +=
            shared->down.weights.tensor_desc.GetMemorySizeInBytes() +
            shared->down.scale.tensor_desc.GetMemorySizeInBytes() +
            shared_hidden.tensor_desc.GetMemorySizeInBytes() +
            (model_dim / 4) * dot.tensor_desc.GetMemorySizeInBytes();
        down_op->flops_ += uint64_t{2} * shared_dim * model_dim + 2 * model_dim;
        if (shared->router_logits) {
          gate_op->AddDstTensor("route_ids", top_indices.tensor_desc);
          gate_op->AddDstTensor("route_scores", top_weights.tensor_desc);
          gate_outputs.insert(gate_outputs.end(), {top_indices, top_weights});
        }
      }
      if (selection) {
        ++selection->routed;
        if (shared) ++selection->folded;
        if (shared && shared->router_logits) ++selection->router_folded;
      }
      model_builder->AddGpuOperation(gate_inputs, gate_outputs,
                                     std::move(gate_op), kDecodeGateUp);
      model_builder->AddGpuOperation(down_inputs, {dst}, std::move(down_op),
                                     kDecodeDownCombine);
      return absl::OkStatus();
    };
    if (decode) {
      auto status = emit_decode();
      if (status.ok() || probe_decode || shared ||
          !absl::IsUnimplemented(status))
        return status;
    }
    if (probe_decode || shared)
      return absl::UnimplementedError("Requires two-kernel decode");
  }

  ::ml_drift::GpuModelBuilder::TensorHandle expert_src;
  ::ml_drift::GpuModelBuilder::TensorHandle expert_params;
  ::ml_drift::GpuModelBuilder::TensorHandle experts_packed_remap;

  if (use_packed_groups) {
    auto vals = ::ml_drift::CreateExpertsRemap(*model_builder, top_indices,
                                               num_experts);
    experts_packed_remap = vals[2];
    expert_params = vals[1];  // experts count and offsets
    expert_src = ::ml_drift::ExpertsRemapTo(
        *model_builder, src, experts_packed_remap, num_active_experts);
  } else {
    expert_params = MaybeReshape(model_builder, top_indices,
                                 ::ml_drift::BHWC(1, 1, 1, num_dispatches));
    if (sequence_size == 1) {
      expert_src = MaybeReshape(model_builder, src,
                                ::ml_drift::BHWC(1, 1, 1, model_dim));
    } else {
      auto src_tokens = MaybeReshape(
          model_builder, src, ::ml_drift::BHWC(1, sequence_size, 1, model_dim));
      ABSL_ASSIGN_OR_RETURN(
          auto token_indices,
          CreateDispatchTokenIndices(model_builder, sequence_size,
                                     num_active_experts));
      expert_src = model_builder->Gather(src_tokens, token_indices,
                                         ::ml_drift::Axis::kHeight);
    }
  }

  auto run_expert_projection =
      [&](const ::ml_drift::GpuModelBuilder::TensorHandle& input,
          const ::ml_drift::GpuModelBuilder::TensorHandle& weights_handle,
          const MoeScaleTensor* scale_ptr,
          const ::ml_drift::GpuModelBuilder::TensorHandle* shared_scale,
          int in_channels, int out_channels)
      -> absl::StatusOr<::ml_drift::GpuModelBuilder::TensorHandle> {
    auto w = BuildExpertWeights(model_builder, input, weights_handle, scale_ptr,
                                shared_scale, in_channels, out_channels,
                                num_experts, weight_type, weight_zero_point);
    if (use_packed_groups) {
      return ::ml_drift::MakeConvWithPackedGroups(
          *model_builder, input, expert_params, w, num_active_experts);
    } else {
      return ::ml_drift::MakeConvWithBatchIds(*model_builder, input,
                                              expert_params, w);
    }
  };

  ABSL_ASSIGN_OR_RETURN(
      auto gate,
      run_expert_projection(expert_src, gate_weight, gate_scale_ptr,
                            gate_shared_scale, model_dim, hidden_dim));
  // Emit a 1-input linkable activation on `gate` so `LinkNodes` fuses it into
  // the `gate` projection epilogue with zero extra dispatches.
  gate = model_builder->Elementwise(
      gate,
      CreateMoeGateActivationDesc(model_builder->gpu_info(),
                                  gate.tensor_desc.GetDataType(), activation,
                                  gate_softcap),
      "moe_gate_activation");

  ABSL_ASSIGN_OR_RETURN(
      auto ff1, run_expert_projection(expert_src, ff1_weight, ff1_scale_ptr,
                                      ff1_shared_scale, model_dim, hidden_dim));
  // Emit a 2-input linkable op on `{ff1, gate}` so `LinkNodes` fuses up
  // softcapping and multiplication directly into `ff1`'s projection epilogue.
  ::ml_drift::GpuModelBuilder::TensorHandle hidden;
  if (up_softcap > 0.0f) {
    hidden = model_builder->AddTensor(ff1.tensor_desc.GetBHWCShape(),
                                      ff1.tensor_desc.GetDataType());
    ::ml_drift::OperationDef op_def;
    op_def.src_tensors = {ff1.tensor_desc, gate.tensor_desc};
    op_def.dst_tensors = {hidden.tensor_desc};
    ::ml_drift::GPUOperation up_mul_op = ::ml_drift::CreateGpuOperation(
        op_def,
        CreateMoeUpSoftcapMulDesc(model_builder->gpu_info(),
                                  ff1.tensor_desc.GetDataType(), up_softcap),
        gate.tensor_desc.GetBHWCShape(), hidden.tensor_desc.GetBHWCShape());
    model_builder->AddGpuOperation(
        {ff1, gate}, {hidden},
        std::make_unique<::ml_drift::GPUOperation>(std::move(up_mul_op)),
        "moe_up_mul");
  } else {
    hidden = model_builder->Multiplication(ff1, gate);
  }
  ABSL_ASSIGN_OR_RETURN(
      hidden,
      ApplyHiddenRotation(model_builder, hidden, hidden_rot_q2, hidden_rot_q1));

  ABSL_ASSIGN_OR_RETURN(
      auto expert_outputs,
      run_expert_projection(hidden, linear_weight, linear_scale_ptr,
                            linear_shared_scale, hidden_dim, model_dim));

  auto active_ids = MaybeReshape(
      model_builder, top_indices,
      ::ml_drift::BHWC(1, 1, sequence_size, num_active_experts));
  auto active_scales = MaybeReshape(
      model_builder, top_weights,
      ::ml_drift::BHWC(1, 1, sequence_size, num_active_experts));
  auto expert_scales = MaybeReshape(model_builder, per_expert_scale,
                                    ::ml_drift::BHWC(1, 1, 1, num_experts));

  ::ml_drift::TensorDescriptor inv_remap_desc(
      ::ml_drift::DataType::kInt32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kHWC);
  inv_remap_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 1, num_dispatches));
  // `moe_scale_with_batch_ids_from_packed` binds 7 inputs + 1 output (up to 8
  // storage buffers when all tensors are buffer-backed).
  constexpr int kPackedReductionBufferArgs = 8;
  const int max_buffer_args = model_builder->gpu_info().GetMaxBufferArguments();
  const bool has_enough_buffer_args =
      max_buffer_args <= 0 || max_buffer_args >= kPackedReductionBufferArgs;
  const bool can_use_packed_reduction =
      use_packed_groups && has_enough_buffer_args &&
      CanCreateBufferTensor(model_builder->gpu_info(), inv_remap_desc);

  ::ml_drift::GpuModelBuilder::TensorHandle combined;
  if (can_use_packed_reduction) {
    // Convert packed outputs to kDHWBCC4 (links into `linear`'s epilogue) when
    // backend buffer limits allow so the fused gather+scale reduction reads
    // contiguous slices per token.
    expert_outputs = ConvertToDhwbcc4(model_builder, expert_outputs);

    auto inv_remap = model_builder->AddTensor(inv_remap_desc);
    model_builder->AddGpuOperation(
        {experts_packed_remap, expert_params}, {inv_remap},
        CreateBuildInverseExpertsRemapOp(experts_packed_remap.tensor_desc,
                                         num_experts, sequence_size,
                                         num_active_experts),
        "build_inverse_experts_remap");

    const ::ml_drift::BHWC dst_shape(1, 1, sequence_size, model_dim);
    combined = model_builder->AddTensor(
        dst_shape, expert_outputs.tensor_desc.GetDataType());
    model_builder->AddGpuOperation(
        {expert_outputs, inv_remap, experts_packed_remap, expert_params,
         active_ids, active_scales, expert_scales},
        {combined},
        CreateScaleWithBatchIdsFromPacked(
            expert_outputs.tensor_desc, experts_packed_remap.tensor_desc,
            active_ids.tensor_desc, active_scales.tensor_desc,
            expert_scales.tensor_desc, combined.tensor_desc, num_experts,
            num_dispatches, num_active_experts),
        "moe_scale_with_batch_ids_from_packed");
  } else {
    bool scale_transposed_ae_s = false;
    if (use_packed_groups) {
      const ::ml_drift::BHWC shape = expert_outputs.tensor_desc.GetBHWCShape();
      auto remapped_dst = model_builder->AddTensor(
          ::ml_drift::BHWC(shape.b, num_active_experts,
                           shape.w / num_active_experts, shape.c),
          expert_outputs.tensor_desc.GetDataType());
      auto remap_from = ::ml_drift::CreateExpertsRemapFromOp(
          expert_outputs.tensor_desc, experts_packed_remap.tensor_desc,
          remapped_dst.tensor_desc);
      remap_from->tensor_to_grid_ = ::ml_drift::TensorToGrid::kCustom;
      model_builder->AddGpuOperation({expert_outputs, experts_packed_remap},
                                     {remapped_dst}, std::move(remap_from),
                                     "experts_remap_from");
      expert_outputs =
          model_builder->Transpose(remapped_dst, ::ml_drift::BHWC(0, 2, 1, 3));
    } else if (sequence_size == 1 &&
               expert_outputs.tensor_desc.GetBHWCShape() ==
                   ::ml_drift::BHWC(1, num_active_experts, 1, model_dim)) {
      // Decode (`sequence_size == 1`) already outputs `[1, AE, 1, D]`; feed it
      // directly into ScaleWithBatchIds without a no-op reshape dispatch.
      scale_transposed_ae_s = true;
    } else {
      expert_outputs = MaybeReshape(
          model_builder, expert_outputs,
          ::ml_drift::BHWC(1, sequence_size, num_active_experts, model_dim));
    }

    ABSL_ASSIGN_OR_RETURN(
        combined,
        ScaleWithBatchIds(model_builder, expert_outputs, active_ids,
                          active_scales, expert_scales, scale_transposed_ae_s));
  }
  combined = MaybeReshape(model_builder, combined, output_shape);
  return model_builder->UpdateOutputTensor(combined, output_id);
}

}  // namespace

absl::Status WithMoeDecodeTuningStatus(
    absl::FunctionRef<absl::Status()> initialize) {
  // Metal tunes synchronously, but GetPossibleKernelWorkGroups can only
  // signal failure with an empty vector. Preserve its diagnostic for LiteRT.
  absl::Status error;
  auto* previous = std::exchange(tuning_error, &error);
  absl::Cleanup restore = [previous] { tuning_error = previous; };
  absl::Status status = initialize();
  return error.ok() ? status : error;
}

namespace {
bool IsBound(::ml_drift::ValueId id,
             const ::ml_drift::CreateGpuModelInfo& info) {
  return info.predefined.contains(id) ||
         info.external_immutable_tensors.contains(id) ||
         info.external_mutable_tensors.contains(id);
}

template <class Attr>
bool CouldDecode(const Attr* attr, const TfLiteContext& context) {
  return attr && attr->weight_type == Attr::WeightType::kInt4 &&
         attr->num_active_experts > 0 && attr->num_active_experts <= 8 &&
         attr->num_active_experts <= attr->num_experts &&
         !attr->hidden_rot_q2 && attr->weight_zero_point == 0 &&
         attr->gate_softcap <= 0 && attr->up_softcap <= 0 &&
         attr->ff_gate_scale && attr->ff1_scale && attr->linear_scale &&
         attr->ff_gate_scale->shape.i == attr->ff1_scale->shape.i &&
         MoeDecodeBlockSize(attr->model_dim, attr->ff_gate_scale->shape.i) >
             0 &&
         MoeDecodeBlockSize(attr->hidden_dim, attr->linear_scale->shape.i) >
             0 &&
         HasFp16MoeScales(&context, &*attr->ff_gate_scale, &*attr->ff1_scale,
                          &*attr->linear_scale);
}
}  // namespace

bool MightSelectMoeDecode(const ::ml_drift::GraphFloat32& graph,
                          const TfLiteContext& context,
                          const ::ml_drift::CreateGpuModelInfo& info) {
  for (const auto* n : graph.nodes()) {
    if (n->operation.type != kMoeExpertsType ||
        !CouldDecode(
            std::any_cast<MoeExpertsAttributes>(&n->operation.attributes),
            context))
      continue;
    const auto inputs = graph.FindInputs(n->id);
    const auto outputs = graph.FindOutputs(n->id);
    if (inputs.size() == 10 && outputs.size() == 1 &&
        inputs[0]->tensor.shape.w == 1 &&
        !graph.IsGraphOutput(outputs[0]->id) && !IsBound(outputs[0]->id, info))
      return true;
  }
  return false;
}

bool MightSelectMoeDecode(const ::ml_drift::ir::IrModel& model,
                          const TfLiteContext& context,
                          const ::ml_drift::CreateGpuModelInfo& info) {
  for (const auto& op : model.ops()) {
    if (!op || op->name != kMoeExpertsType || op->inputs.empty() ||
        !CouldDecode(std::any_cast<ir::MoeExpertsAttributes>(&op->attr),
                     context))
      continue;
    const auto* token = model.tensor(op->inputs[0]);
    if (token && token->desc.GetBHWCShape().w == 1 && op->outputs.size() == 1 &&
        !IsBound(op->outputs.front(), info) &&
        std::find(model.outputs().begin(), model.outputs().end(),
                  op->outputs.front()) == model.outputs().end())
      return true;
  }
  return false;
}

absl::Status CreateMoeExpertsFromNode(
    const ::ml_drift::CreateGpuModelInfo& create_info,
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder,
    const SharedExpert* shared, bool probe_decode,
    const std::set<::ml_drift::ValueId>* external_destinations,
    MetalMoeSelection* selection, const TfLiteContext* context) {
  const MoeExpertsAttributes& attr =
      std::any_cast<const MoeExpertsAttributes&>(node.operation.attributes);
  const int expected_inputs =
      attr.weight_type == MoeExpertsAttributes::WeightType::kFp32 ? 7 : 10;
  if (inputs.size() != expected_inputs || outputs.size() != 1) {
    return absl::InvalidArgumentError(
        "MoE experts operation received an unexpected input/output count.");
  }

  ABSL_ASSIGN_OR_RETURN(auto src, model_builder->GetTensor(inputs[0]->id));
  ABSL_ASSIGN_OR_RETURN(auto top_weights,
                        model_builder->GetTensor(inputs[1]->id));
  ABSL_ASSIGN_OR_RETURN(auto top_indices,
                        model_builder->GetTensor(inputs[2]->id));

  ::ml_drift::GpuModelBuilder::TensorHandle gate_weight;
  ::ml_drift::GpuModelBuilder::TensorHandle ff1_weight;
  ::ml_drift::GpuModelBuilder::TensorHandle linear_weight;
  ::ml_drift::GpuModelBuilder::TensorHandle per_expert_scale;
  const MoeScaleTensor* gate_scale_ptr = nullptr;
  const MoeScaleTensor* ff1_scale_ptr = nullptr;
  const MoeScaleTensor* linear_scale_ptr = nullptr;
  ::ml_drift::GpuModelBuilder::TensorHandle gate_shared_scale;
  ::ml_drift::GpuModelBuilder::TensorHandle ff1_shared_scale;
  ::ml_drift::GpuModelBuilder::TensorHandle linear_shared_scale;
  const ::ml_drift::GpuModelBuilder::TensorHandle* gate_shared_scale_ptr =
      nullptr;
  const ::ml_drift::GpuModelBuilder::TensorHandle* ff1_shared_scale_ptr =
      nullptr;
  const ::ml_drift::GpuModelBuilder::TensorHandle* linear_shared_scale_ptr =
      nullptr;

  if (attr.weight_type == MoeExpertsAttributes::WeightType::kFp32) {
    ABSL_ASSIGN_OR_RETURN(gate_weight, model_builder->GetTensor(inputs[3]->id));
    ABSL_ASSIGN_OR_RETURN(ff1_weight, model_builder->GetTensor(inputs[4]->id));
    ABSL_ASSIGN_OR_RETURN(linear_weight,
                          model_builder->GetTensor(inputs[5]->id));
    ABSL_ASSIGN_OR_RETURN(per_expert_scale,
                          model_builder->GetTensor(inputs[6]->id));
  } else {
    ABSL_ASSIGN_OR_RETURN(gate_weight, model_builder->GetTensor(inputs[3]->id));
    ABSL_ASSIGN_OR_RETURN(ff1_weight, model_builder->GetTensor(inputs[5]->id));
    ABSL_ASSIGN_OR_RETURN(linear_weight,
                          model_builder->GetTensor(inputs[7]->id));
    ABSL_ASSIGN_OR_RETURN(per_expert_scale,
                          model_builder->GetTensor(inputs[9]->id));
    if (!attr.ff_gate_scale.has_value() || !attr.ff1_scale.has_value() ||
        !attr.linear_scale.has_value()) {
      return absl::InvalidArgumentError(
          "MoE int8 expert weights require per-expert scale tensors.");
    }
    gate_scale_ptr = &attr.ff_gate_scale.value();
    ff1_scale_ptr = &attr.ff1_scale.value();
    linear_scale_ptr = &attr.linear_scale.value();
    // A shape-only attribute means the parser registered the scale tensor as
    // a shared constant: SharedMemoryManager converted it to the GPU scale
    // layout once and exposes it on the corresponding scale input.
    if (gate_scale_ptr->empty()) {
      ABSL_ASSIGN_OR_RETURN(gate_shared_scale,
                            model_builder->GetTensor(inputs[4]->id));
      gate_shared_scale_ptr = &gate_shared_scale;
    }
    if (ff1_scale_ptr->empty()) {
      ABSL_ASSIGN_OR_RETURN(ff1_shared_scale,
                            model_builder->GetTensor(inputs[6]->id));
      ff1_shared_scale_ptr = &ff1_shared_scale;
    }
    if (linear_scale_ptr->empty()) {
      ABSL_ASSIGN_OR_RETURN(linear_shared_scale,
                            model_builder->GetTensor(inputs[8]->id));
      linear_shared_scale_ptr = &linear_shared_scale;
    }
  }

  return BuildMoeExpertsGpuGraph(
      model_builder, src, top_weights, top_indices, gate_weight, ff1_weight,
      linear_weight, per_expert_scale, gate_scale_ptr, ff1_scale_ptr,
      linear_scale_ptr, gate_shared_scale_ptr, ff1_shared_scale_ptr,
      linear_shared_scale_ptr,
      attr.hidden_rot_q2.has_value() ? &attr.hidden_rot_q2.value() : nullptr,
      attr.hidden_rot_q1.has_value() ? &attr.hidden_rot_q1.value() : nullptr,
      attr.model_dim, attr.hidden_dim, attr.num_experts,
      attr.num_active_experts, attr.weight_type, attr.activation,
      attr.gate_softcap, attr.up_softcap, attr.weight_zero_point, context,
      outputs[0]->id, outputs[0]->tensor.shape, shared, probe_decode,
      external_destinations, selection);
}

absl::Status CreateMoeExpertsFromIrOp(
    const ::ml_drift::CreateGpuModelInfo& create_info,
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    const ::ml_drift::ir::IrOp& node,
    ::ml_drift::GpuModelBuilder* model_builder,
    const std::set<::ml_drift::ValueId>* external_destinations,
    MetalMoeSelection* selection, const TfLiteContext* context) {
  const ir::MoeExpertsAttributes& attr =
      std::any_cast<const ir::MoeExpertsAttributes&>(node.attr);
  const bool is_quantized =
      attr.weight_type == ir::MoeExpertsAttributes::WeightType::kInt8 ||
      attr.weight_type == ir::MoeExpertsAttributes::WeightType::kInt4 ||
      attr.weight_type == ir::MoeExpertsAttributes::WeightType::kInt2;
  const bool has_shared_scales = is_quantized && inputs.size() == 10;
  if ((inputs.size() != 7 && !has_shared_scales) || outputs.size() != 1) {
    return absl::InvalidArgumentError(
        "MoE experts operation received an unexpected input/output count.");
  }

  ABSL_ASSIGN_OR_RETURN(auto src, model_builder->GetTensor(inputs[0]->id));
  ABSL_ASSIGN_OR_RETURN(auto top_weights,
                        model_builder->GetTensor(inputs[1]->id));
  ABSL_ASSIGN_OR_RETURN(auto top_indices,
                        model_builder->GetTensor(inputs[2]->id));

  ::ml_drift::GpuModelBuilder::TensorHandle gate_weight;
  ::ml_drift::GpuModelBuilder::TensorHandle ff1_weight;
  ::ml_drift::GpuModelBuilder::TensorHandle linear_weight;
  ::ml_drift::GpuModelBuilder::TensorHandle per_expert_scale;
  const MoeScaleTensor* gate_scale_ptr = nullptr;
  const MoeScaleTensor* ff1_scale_ptr = nullptr;
  const MoeScaleTensor* linear_scale_ptr = nullptr;
  ::ml_drift::GpuModelBuilder::TensorHandle gate_shared_scale;
  ::ml_drift::GpuModelBuilder::TensorHandle ff1_shared_scale;
  ::ml_drift::GpuModelBuilder::TensorHandle linear_shared_scale;
  const ::ml_drift::GpuModelBuilder::TensorHandle* gate_shared_scale_ptr =
      nullptr;
  const ::ml_drift::GpuModelBuilder::TensorHandle* ff1_shared_scale_ptr =
      nullptr;
  const ::ml_drift::GpuModelBuilder::TensorHandle* linear_shared_scale_ptr =
      nullptr;

  if (has_shared_scales) {
    ABSL_ASSIGN_OR_RETURN(gate_weight, model_builder->GetTensor(inputs[3]->id));
    ABSL_ASSIGN_OR_RETURN(ff1_weight, model_builder->GetTensor(inputs[5]->id));
    ABSL_ASSIGN_OR_RETURN(linear_weight,
                          model_builder->GetTensor(inputs[7]->id));
    ABSL_ASSIGN_OR_RETURN(per_expert_scale,
                          model_builder->GetTensor(inputs[9]->id));
  } else {
    ABSL_ASSIGN_OR_RETURN(gate_weight, model_builder->GetTensor(inputs[3]->id));
    ABSL_ASSIGN_OR_RETURN(ff1_weight, model_builder->GetTensor(inputs[4]->id));
    ABSL_ASSIGN_OR_RETURN(linear_weight,
                          model_builder->GetTensor(inputs[5]->id));
    ABSL_ASSIGN_OR_RETURN(per_expert_scale,
                          model_builder->GetTensor(inputs[6]->id));
  }

  if (is_quantized) {
    if (!attr.ff_gate_scale.has_value() || !attr.ff1_scale.has_value() ||
        !attr.linear_scale.has_value()) {
      return absl::InvalidArgumentError(
          "MoE quantized expert weights require per-expert scale tensors.");
    }
    gate_scale_ptr = &attr.ff_gate_scale.value();
    ff1_scale_ptr = &attr.ff1_scale.value();
    linear_scale_ptr = &attr.linear_scale.value();
    if (has_shared_scales) {
      if (gate_scale_ptr->empty()) {
        ABSL_ASSIGN_OR_RETURN(gate_shared_scale,
                              model_builder->GetTensor(inputs[4]->id));
        gate_shared_scale_ptr = &gate_shared_scale;
      }
      if (ff1_scale_ptr->empty()) {
        ABSL_ASSIGN_OR_RETURN(ff1_shared_scale,
                              model_builder->GetTensor(inputs[6]->id));
        ff1_shared_scale_ptr = &ff1_shared_scale;
      }
      if (linear_scale_ptr->empty()) {
        ABSL_ASSIGN_OR_RETURN(linear_shared_scale,
                              model_builder->GetTensor(inputs[8]->id));
        linear_shared_scale_ptr = &linear_shared_scale;
      }
    }
  }

  auto legacy_weight_type =
      attr.weight_type == ir::MoeExpertsAttributes::WeightType::kInt8
          ? MoeExpertsAttributes::WeightType::kInt8
          : (attr.weight_type == ir::MoeExpertsAttributes::WeightType::kInt4
                 ? MoeExpertsAttributes::WeightType::kInt4
                 : (attr.weight_type ==
                            ir::MoeExpertsAttributes::WeightType::kInt2
                        ? MoeExpertsAttributes::WeightType::kInt2
                        : MoeExpertsAttributes::WeightType::kFp32));
  auto legacy_activation =
      attr.activation == ir::MoeExpertsAttributes::Activation::kSilu
          ? MoeExpertsAttributes::Activation::kSilu
          : MoeExpertsAttributes::Activation::kGeluTanh;

  return BuildMoeExpertsGpuGraph(
      model_builder, src, top_weights, top_indices, gate_weight, ff1_weight,
      linear_weight, per_expert_scale, gate_scale_ptr, ff1_scale_ptr,
      linear_scale_ptr, gate_shared_scale_ptr, ff1_shared_scale_ptr,
      linear_shared_scale_ptr,
      attr.hidden_rot_q2.has_value() ? &attr.hidden_rot_q2.value() : nullptr,
      attr.hidden_rot_q1.has_value() ? &attr.hidden_rot_q1.value() : nullptr,
      attr.model_dim, attr.hidden_dim, attr.num_experts,
      attr.num_active_experts, legacy_weight_type, legacy_activation,
      attr.gate_softcap, attr.up_softcap, attr.weight_zero_point, context,
      outputs[0]->id, outputs[0]->desc.GetBHWCShape(), nullptr, false,
      external_destinations, selection);
}

}  // namespace litert::ml_drift
