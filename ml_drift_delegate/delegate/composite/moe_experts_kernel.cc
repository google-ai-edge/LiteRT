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
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder_moe_util.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/kernels/elementwise.h"  // from @ml_drift
#include "ml_drift/common/kernels/special/experts_remap.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/buffer_desc.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/quant_params_conversion.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/task/weights_conversion.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/ir/moe_experts_parser.h"
#include "ml_drift_delegate/delegate/composite/moe_experts_parser.h"
#include "tflite/kernels/internal/portable_tensor_utils.h"

namespace litert::ml_drift {
namespace {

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

::ml_drift::WeightsDescription GetExpertWeightsDesc(
    ::ml_drift::GpuModelBuilder* model_builder, const ::ml_drift::OHWI& shape,
    MoeExpertsAttributes::WeightType weight_type,
    ::ml_drift::DataType src_type) {
  switch (weight_type) {
    case MoeExpertsAttributes::WeightType::kInt2:
      return model_builder->GetFullyConnectedInt2WeightsDesc(shape);
    case MoeExpertsAttributes::WeightType::kInt4:
      return model_builder->GetFullyConnectedInt4WeightsDesc(shape);
    case MoeExpertsAttributes::WeightType::kInt8:
      return model_builder->GetFullyConnectedInt8WeightsDesc(shape);
    case MoeExpertsAttributes::WeightType::kFp32:
      return model_builder->GetFullyConnectedWeightsDesc(src_type, shape);
  }
}

// Pack one projection at a time so the unpacked INT4/INT2 scratch buffer
// is released before processing the next projection.
absl::StatusOr<::ml_drift::GpuModelBuilder::TensorHandle> UploadExpertWeights(
    ::ml_drift::GpuModelBuilder* model_builder, const ::ml_drift::OHWI& shape,
    MoeExpertsAttributes::WeightType weight_type, ::ml_drift::DataType src_type,
    absl::Span<const int8_t> data) {
  if (shape.o <= 0 || shape.h <= 0 || shape.w != 1 || shape.i <= 0) {
    return absl::InvalidArgumentError("Invalid MoE weight dimensions.");
  }
  // Both quantized FC layouts pad input and output channels to groups of
  // four. Check the padded count before choosing a layout or packing data.
  const int64_t padded_o = ::ml_drift::AlignByN<int64_t>(shape.o, 4);
  const int64_t padded_i = ::ml_drift::AlignByN<int64_t>(shape.i, 4);
  if (padded_o > std::numeric_limits<int>::max() / padded_i / shape.h) {
    return absl::InvalidArgumentError("MoE padded weight count exceeds int.");
  }
  const ::ml_drift::WeightsDescription desc =
      GetExpertWeightsDesc(model_builder, shape, weight_type, src_type);
  const int bits = ::ml_drift::SizeInBitsOf(desc.type);
  if (bits != 2 && bits != 4 && bits != 8) {
    return absl::InvalidArgumentError("Expected quantized MoE weights.");
  }
  const int elements = shape.o * shape.h * shape.i;
  if (data.size() < (static_cast<uint64_t>(elements) * bits + 7) / 8) {
    return absl::InvalidArgumentError("Missing or truncated MoE weights.");
  }
  ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8> weights;
  weights.shape = shape;
  if (bits == 8) {
    const absl::Span<const int8_t> values = data.first(elements);
    weights.data.assign(values.begin(), values.end());
  } else {
    weights.data.resize(elements);
    tflite::tensor_utils::UnpackPackedIntToInt8(data.data(), elements, bits,
                                                weights.data.data());
  }
  return model_builder->AddConstantTensor(
      ::ml_drift::GetTensorDescriptorForWeightsLayout(weights, desc));
}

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
  const ::ml_drift::WeightsDescription weights_desc = GetExpertWeightsDesc(
      model_builder, weights_shape, weight_type, src.tensor_desc.GetDataType());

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
    float up_softcap, float weight_zero_point, ::ml_drift::ValueId output_id,
    const ::ml_drift::BHWC& output_shape) {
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

absl::Status CreateMoeExpertsFromNode(
    const ::ml_drift::CreateGpuModelInfo& create_info,
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder) {
  const MoeExpertsAttributes& attr =
      std::any_cast<const MoeExpertsAttributes&>(node.operation.attributes);
  const int local_weights = attr.ff_gate_weight.has_value() +
                            attr.ff1_weight.has_value() +
                            attr.linear_weight.has_value();
  const int expected_inputs =
      attr.weight_type == MoeExpertsAttributes::WeightType::kFp32
          ? 7
          : 10 - local_weights;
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
    // Each projection has an optional shared weight input followed by its
    // scale input. Sharing is decided independently for each TFLite tensor.
    int next_input = 3;
    auto get_weight = [&](const MoeExpertsAttributes::LocalWeights& local,
                          int out_channels, int in_channels)
        -> absl::StatusOr<::ml_drift::GpuModelBuilder::TensorHandle> {
      if (!local) {
        return model_builder->GetTensor(inputs[next_input++]->id);
      }
      const ::ml_drift::OHWI shape(out_channels, attr.num_experts, 1,
                                    in_channels);
      return UploadExpertWeights(model_builder, shape, attr.weight_type,
                                 src.tensor_desc.GetDataType(), *local);
    };
    ABSL_ASSIGN_OR_RETURN(
        gate_weight,
        get_weight(attr.ff_gate_weight, attr.hidden_dim, attr.model_dim));
    const int gate_scale_index = next_input++;
    ABSL_ASSIGN_OR_RETURN(
        ff1_weight,
        get_weight(attr.ff1_weight, attr.hidden_dim, attr.model_dim));
    const int ff1_scale_index = next_input++;
    ABSL_ASSIGN_OR_RETURN(
        linear_weight,
        get_weight(attr.linear_weight, attr.model_dim, attr.hidden_dim));
    const int linear_scale_index = next_input++;
    ABSL_ASSIGN_OR_RETURN(per_expert_scale,
                          model_builder->GetTensor(inputs[next_input]->id));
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
      ABSL_ASSIGN_OR_RETURN(
          gate_shared_scale,
          model_builder->GetTensor(inputs[gate_scale_index]->id));
      gate_shared_scale_ptr = &gate_shared_scale;
    }
    if (ff1_scale_ptr->empty()) {
      ABSL_ASSIGN_OR_RETURN(
          ff1_shared_scale,
          model_builder->GetTensor(inputs[ff1_scale_index]->id));
      ff1_shared_scale_ptr = &ff1_shared_scale;
    }
    if (linear_scale_ptr->empty()) {
      ABSL_ASSIGN_OR_RETURN(
          linear_shared_scale,
          model_builder->GetTensor(inputs[linear_scale_index]->id));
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
      attr.model_dim, attr.hidden_dim,
      attr.num_experts, attr.num_active_experts, attr.weight_type,
      attr.activation, attr.gate_softcap, attr.up_softcap,
      attr.weight_zero_point, outputs[0]->id, outputs[0]->tensor.shape);
}

absl::Status CreateMoeExpertsFromIrOp(
    const ::ml_drift::CreateGpuModelInfo& create_info,
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    const ::ml_drift::ir::IrOp& node,
    ::ml_drift::GpuModelBuilder* model_builder) {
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
      attr.model_dim, attr.hidden_dim,
      attr.num_experts, attr.num_active_experts, legacy_weight_type,
      legacy_activation, attr.gate_softcap, attr.up_softcap,
      attr.weight_zero_point, outputs[0]->id, outputs[0]->desc.GetBHWCShape());
}

}  // namespace litert::ml_drift
