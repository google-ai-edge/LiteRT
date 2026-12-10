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

#include "tensor/examples/ops/transformer/transformer_ops_ml_drift.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/substitute.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/buffer_desc.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_object_desc.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_kernel.h"
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_parser.h"
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops_common.h"
#include "tensor/examples/ops/transformer/transformer_ops_graph.h"
#include "tensor/internal/graph.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::graph {

namespace ml_drift = ::ml_drift;

namespace {

// Attempts to emit the fused RMSNorm GPU op. Returns `true` if emitted, or
// `false` if the scale input requires the generic `RMSNormalization` +
// `Multiplication` fallback (external weight, runtime/MlDriftBuffer scale, or
// broadcast scale whose channel count does not match `input`).
absl::StatusOr<bool> TryBuildFusedRmsNormGpuOp(
    const graph::Operation& op, MlDriftBuildContext& ctx,
    const ml_drift::GpuModelBuilder::TensorHandle& input, bool has_scale,
    float epsilon, const graph::Tensor& output_tensor) {
  class RmsNormGpuOp : public ml_drift::GPUOperation {
   public:
    RmsNormGpuOp(int wg_x, int wg_z) : wg_z_(wg_z) {
      work_group_size_ = ml_drift::int3(wg_x, 1, wg_z);
    }

    std::vector<ml_drift::int3> GetPossibleKernelWorkGroups(
        ml_drift::TuningType /*tuning_type*/,
        const ml_drift::GpuInfo& /*gpu_info*/,
        const ml_drift::KernelInfo& /*kernel_info*/) const override {
      return {work_group_size_};
    }

    ml_drift::int3 GetGridSize() const override {
      const int width = dst_[0]->Width() * dst_[0]->Batch();
      const int height = dst_[0]->Height();
      return ml_drift::int3(width, height, wg_z_);
    }

   private:
    int wg_z_ = 32;
  };

  const ml_drift::BHWC in_shape = input.tensor_desc.GetBHWCShape();
  if (input.tensor_desc.GetLayout() == ml_drift::Layout::kLinear ||
      input.tensor_desc.HasAxis(ml_drift::Axis::kDepth) || in_shape.b <= 0 ||
      in_shape.h <= 0 || in_shape.w <= 0 || in_shape.c <= 0 ||
      int64_t{in_shape.w} * in_shape.b > std::numeric_limits<int>::max()) {
    return false;
  }
  const int slices = static_cast<int>((int64_t{in_shape.c} + 3) / 4);
  const int width_batch = in_shape.w * in_shape.b;

  if (auto out_it = ctx.graph_tensor_to_handle.find(output_tensor);
      out_it != ctx.graph_tensor_to_handle.end()) {
    if (out_it->second.tensor_desc.GetLayout() == ml_drift::Layout::kLinear ||
        out_it->second.tensor_desc.HasAxis(ml_drift::Axis::kDepth) ||
        out_it->second.tensor_desc.GetBHWCShape() != in_shape) {
      return false;
    }
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& out_info,
                                graph::GetInfo(output_tensor));
    if (out_info.buffer != nullptr ||
        ctx.external_weight_names.contains(out_info.name) ||
        out_info.shape.size() > 4) {
      return false;
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(const ml_drift::BHWC out_shape,
                                ShapeToBHWC(out_info.shape));
    if (out_shape != in_shape) {
      return false;
    }
  }

  std::optional<ml_drift::GpuModelBuilder::TensorHandle> scale_handle;
  if (has_scale) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& scale_info,
                                graph::GetInfo(op.inputs[1]));
    const bool has_cached_scale =
        !scale_info.name.empty() && ctx.shared_weight_descriptors != nullptr &&
        ctx.shared_weight_descriptors->contains(scale_info.name);
    // The fused kernel only takes FP32 scales; others use the unfused ops.
    if (scale_info.type != Type::kFP32 ||
        (scale_info.buffer == nullptr && !has_cached_scale) ||
        ctx.external_weight_names.contains(scale_info.name) ||
        scale_info.shape.empty() || scale_info.shape.back() != in_shape.c) {
      return false;
    }
    absl::StatusOr<ml_drift::GpuModelBuilder::TensorHandle> scale =
        GetConstantTensorHandleInTensorLayout(ctx, op.inputs[1]);
    if (!scale.ok()) {
      if (absl::IsUnimplemented(scale.status())) {
        return false;
      }
      return scale.status();
    }
    const ml_drift::BHWC sc_shape = scale->tensor_desc.GetBHWCShape();
    // The kernel reads the scale at the dst `(B, X, Y)` when the matching
    // scale dim is > 1, so each of them must be 1 or match `input`.
    const auto bad_dim = [](int s, int in) { return s != 1 && s != in; };
    if (scale->tensor_desc.GetLayout() == ml_drift::Layout::kLinear ||
        scale->tensor_desc.HasAxis(ml_drift::Axis::kDepth) ||
        sc_shape.c != in_shape.c || bad_dim(sc_shape.b, in_shape.b) ||
        bad_dim(sc_shape.h, in_shape.h) || bad_dim(sc_shape.w, in_shape.w)) {
      return false;
    }
    scale_handle = *scale;
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(ml_drift::GpuModelBuilder::TensorHandle output,
                              GetTensorHandle(ctx, output_tensor));

  const ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  const bool use_2d_coalesced = !input.tensor_desc.IsCC4Layout() &&
                                !output.tensor_desc.IsCC4Layout() &&
                                width_batch >= 16 && slices >= 4;
  int wg_x = 1;
  int wg_z =
      (slices >= 256 &&
       ml_drift::IsValidWorkgroup(gpu_info, ml_drift::int3(1, 1, 64)))
          ? 64
          : 32;
  if (use_2d_coalesced) {
    const int max_total = gpu_info.GetMaxWorkGroupTotalSize() > 0
                              ? gpu_info.GetMaxWorkGroupTotalSize()
                              : 256;
    const int max_x = gpu_info.GetMaxWorkGroupSizeForX() > 0
                          ? gpu_info.GetMaxWorkGroupSizeForX()
                          : 256;
    const int max_z = gpu_info.GetMaxWorkGroupSizeForZ() > 0
                          ? gpu_info.GetMaxWorkGroupSizeForZ()
                          : 64;
    if (gpu_info.IsMali() || gpu_info.IsPowerVR() || gpu_info.IsApiMetal()) {
      wg_x = 16;
      wg_z = 4;
    } else {
      wg_x = width_batch >= 32 ? 32 : 16;
      wg_z = 8;
    }
    wg_x = std::min(wg_x, max_x);
    wg_z = std::min({wg_z, max_z, slices});
    while (wg_x * wg_z > max_total && wg_z > 1) wg_z /= 2;
    while (wg_x * wg_z > max_total && wg_x > 1) wg_x /= 2;
  }
  if (!ml_drift::IsValidWorkgroup(gpu_info, ml_drift::int3(wg_x, 1, wg_z))) {
    return false;
  }

  std::vector<ml_drift::GpuModelBuilder::TensorHandle> src_handles = {input};
  std::string read_scale_expr = "ucl::Init<float4>(1.0f)";
  std::string set_scale_batch_expr;

  auto gpu_op = std::make_unique<RmsNormGpuOp>(wg_x, wg_z);
  gpu_op->AddSrcTensor("src_tensor", input.tensor_desc);
  if (scale_handle.has_value()) {
    src_handles.push_back(*scale_handle);
    gpu_op->AddSrcTensor("scale_tensor", scale_handle->tensor_desc);
    const ml_drift::BHWC sc_shape = scale_handle->tensor_desc.GetBHWCShape();
    if (sc_shape.b > 1) {
      set_scale_batch_expr = "args.scale_tensor.SetBatchRef(B);";
    }
    const std::string sx = sc_shape.w > 1 ? "X" : "0";
    const std::string sy = sc_shape.h > 1 ? "Y" : "0";
    read_scale_expr = absl::StrCat(
        "ucl::Convert<float4>(args.scale_tensor.Read(", sx, ", ", sy, ", S))");
  }
  gpu_op->AddDstTensor("dst_tensor", output.tensor_desc);
  gpu_op->args_.AddFloat("inv_c", 1.0f / static_cast<float>(in_shape.c));
  gpu_op->args_.AddFloat("epsilon", epsilon);

  const std::string clamp_fp16 =
      output.tensor_desc.GetDataType() == ml_drift::DataType::kFloat16
          ? "res = clamp(res, ucl::Init<float4>(-65504.0f), "
            "ucl::Init<float4>(65504.0f));"
          : "";

  if (use_2d_coalesced) {
    // Coalesce `local_id_x` along stride-1 `X*B` in DSHWBC4 tensors so warps
    // issue contiguous 128B transactions instead of 8 KiB-strided `S` loads
    // (which also hit power-of-2 L1 set aliasing at `W=1024`), reducing over
    // `WG_Z` slices with a single barrier.
    std::string reduce_2d = "  float total_sq = shared_sq[tx][0]";
    for (int z = 1; z < wg_z; ++z) {
      absl::StrAppend(&reduce_2d, " + shared_sq[tx][", z, "]");
    }
    absl::StrAppend(&reduce_2d, ";");
    gpu_op->code_ = absl::StrReplaceAll(
        R"(
MAIN_FUNCTION($0) {
  __local float shared_sq[WG_X][WG_Z_STRIDE];
  int linear_xb = ucl::GetGlobalId<0>();
  int X = linear_xb / args.dst_tensor.Batch();
  int B = linear_xb % args.dst_tensor.Batch();
  int Y = ucl::GetGlobalId<1>();
  int tx = ucl::GetLocalId<0>();
  int tz = ucl::GetLocalId<2>();
  bool in_range = (X < args.dst_tensor.Width() && Y < args.dst_tensor.Height());
  float sum_sq = 0.0f;
  if (in_range) {
    args.src_tensor.SetBatchRef(B);
    args.dst_tensor.SetBatchRef(B);
    SET_SCALE_BATCH_EXPR
    for (int S = tz; S < args.src_tensor.Slices(); S += WG_Z) {
      float4 v = ucl::Convert<float4>(args.src_tensor.Read(X, Y, S));
      sum_sq += dot(v, v);
    }
  }
  shared_sq[tx][tz] = sum_sq;
  ucl::SyncThreads<WorkGroup, Local>();
  if (!in_range) {
    return;
  }
REDUCE_2D_CODE
  float inv_rms = rsqrt(total_sq * args.inv_c + args.epsilon);
  for (int S = tz; S < args.dst_tensor.Slices(); S += WG_Z) {
    float4 v = ucl::Convert<float4>(args.src_tensor.Read(X, Y, S));
    float4 g = READ_SCALE_EXPR;
    float4 res = v * inv_rms * g;
    CLAMP_FP16
    {
      args.dst_tensor::type lrt_wv =
          ucl::Convert<args.dst_tensor::type>(res);
      args.dst_tensor.Write(lrt_wv, X, Y, S);
    }
  }
}
)",
        {{"WG_X", absl::StrCat(wg_x)},
         {"WG_Z_STRIDE", absl::StrCat(wg_z + 1)},
         {"WG_Z", absl::StrCat(wg_z)},
         {"REDUCE_2D_CODE", reduce_2d},
         {"SET_SCALE_BATCH_EXPR", set_scale_batch_expr},
         {"READ_SCALE_EXPR", read_scale_expr},
         {"CLAMP_FP16", clamp_fp16}});
  } else {
    const bool use_apple_simd =
        gpu_info.IsApiMetal() && gpu_info.IsApple() &&
        !gpu_info.apple_info.IsFamilyOrLower(
            ml_drift::AppleInfo::Family::kApple6) &&
        gpu_info.metal_info.IsMslVersionEqualOrHigher(2, 2);
    std::string local_decl;
    std::string reduce_sq_code;
    if (use_apple_simd && wg_z == 32) {
      reduce_sq_code = "  float total_sq = simd_sum(sum_sq);";
    } else if (use_apple_simd && wg_z == 64) {
      local_decl = "  __local float shared_sq[2];";
      reduce_sq_code = R"(  sum_sq = simd_sum(sum_sq);
  if ((lane & 31) == 0) {
    shared_sq[lane >> 5] = sum_sq;
  }
  ucl::SyncThreads<WorkGroup, Local>();
  float total_sq = shared_sq[0] + shared_sq[1];)";
    } else if (wg_z == 64) {
      local_decl = "  __local float shared_sq[64];";
      reduce_sq_code = R"(  shared_sq[lane] = sum_sq;
  ucl::SyncThreads<WorkGroup, Local>();
  if (lane < 8) {
    shared_sq[lane] += shared_sq[lane + 8] + shared_sq[lane + 16] +
                       shared_sq[lane + 24] + shared_sq[lane + 32] +
                       shared_sq[lane + 40] + shared_sq[lane + 48] +
                       shared_sq[lane + 56];
  }
  ucl::SyncThreads<WorkGroup, Local>();
  float total_sq = shared_sq[0] + shared_sq[1] + shared_sq[2] + shared_sq[3] +
                   shared_sq[4] + shared_sq[5] + shared_sq[6] + shared_sq[7];)";
    } else {
      local_decl = "  __local float shared_sq[32];";
      reduce_sq_code = R"(  shared_sq[lane] = sum_sq;
  ucl::SyncThreads<WorkGroup, Local>();
  if (lane < 8) {
    shared_sq[lane] += shared_sq[lane + 8] + shared_sq[lane + 16] +
                       shared_sq[lane + 24];
  }
  ucl::SyncThreads<WorkGroup, Local>();
  float total_sq = shared_sq[0] + shared_sq[1] + shared_sq[2] + shared_sq[3] +
                   shared_sq[4] + shared_sq[5] + shared_sq[6] + shared_sq[7];)";
    }

    // Out-of-range threads stay alive through the barriers of REDUCE_SQ_CODE:
    // WGSL only allows barriers in uniform control flow.
    gpu_op->code_ = absl::StrReplaceAll(
        R"(
MAIN_FUNCTION($0) {
LOCAL_DECL
  // A work group spans the lanes of one (X, Y) (`wg_x == 1`): reading them
  // from the group ids keeps the early return in uniform control flow, which
  // WGSL requires before barriers.
  int linear_xb = ucl::GetGroupId<0>();
  int X = linear_xb / args.dst_tensor.Batch();
  int B = linear_xb % args.dst_tensor.Batch();
  int Y = ucl::GetGroupId<1>();
  int lane = ucl::GetLocalId<2>();
  bool in_range = true;
  if (X >= args.dst_tensor.Width() || Y >= args.dst_tensor.Height()) {
    in_range = false;
  }
  float sum_sq = 0.0f;
  if (in_range) {
    args.src_tensor.SetBatchRef(B);
    args.dst_tensor.SetBatchRef(B);
    SET_SCALE_BATCH_EXPR
    for (int S = lane; S < args.src_tensor.Slices(); S += WG_Z) {
      float4 v = ucl::Convert<float4>(args.src_tensor.Read(X, Y, S));
      sum_sq += dot(v, v);
    }
  }
REDUCE_SQ_CODE
  if (!in_range) {
    return;
  }
  float inv_rms = rsqrt(total_sq * args.inv_c + args.epsilon);
  for (int S = lane; S < args.dst_tensor.Slices(); S += WG_Z) {
    float4 v = ucl::Convert<float4>(args.src_tensor.Read(X, Y, S));
    float4 g = READ_SCALE_EXPR;
    float4 res = v * inv_rms * g;
    CLAMP_FP16
    {
      args.dst_tensor::type lrt_wv =
          ucl::Convert<args.dst_tensor::type>(res);
      args.dst_tensor.Write(lrt_wv, X, Y, S);
    }
  }
}
)",
        {{"WG_Z", absl::StrCat(wg_z)},
         {"LOCAL_DECL", local_decl},
         {"REDUCE_SQ_CODE", reduce_sq_code},
         {"SET_SCALE_BATCH_EXPR", set_scale_batch_expr},
         {"READ_SCALE_EXPR", read_scale_expr},
         {"CLAMP_FP16", clamp_fp16}});
  }

  ctx.gpu_model_builder->AddGpuOperation(src_handles, {output},
                                         std::move(gpu_op), "rms_norm");
  LRT_TENSOR_RETURN_IF_ERROR(CheckGpuOpOk(ctx, op));
  return true;
}

}  // namespace

absl::Status OpMixin<RotaryEmbeddingOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto input,
                              GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto segment_pos,
                              GetTensorHandle(ctx, op.inputs[1]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const RotaryEmbeddingOperation& data,
                              op.As<RotaryEmbeddingOperation>());
  ml_drift::RoPEAttributes attr = {
      .min_timescale = data.min_timescale,
      .max_timescale = data.max_timescale,
  };
  auto pos_float = segment_pos;
  if (segment_pos.tensor_desc.GetDataType() == ml_drift::DataType::kInt32) {
    pos_float =
        ctx.gpu_model_builder->Cast(segment_pos, ml_drift::DataType::kFloat32);
  }
  auto output = ctx.gpu_model_builder->SplitRoPEConcat(input, pos_float, attr);
  ctx.graph_tensor_to_handle.insert({outputs[0], output});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<RmsNormOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  if (op.inputs.size() < 2 || op.inputs.size() > 3) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "RmsNorm expects 2 or 3 inputs, got %d", op.inputs.size()));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto input,
                              GetTensorHandle(ctx, op.inputs.at(0)));

  const graph::Tensor& scale_tensor = op.inputs.at(1);
  bool has_scale = scale_tensor.group != nullptr;
  if (has_scale) {
    LRT_TENSOR_RETURN_IF_ERROR(graph::GetStatus(scale_tensor));
  }

  float epsilon = 1e-6f;
  bool has_epsilon = op.inputs.size() > 2 && op.inputs[2].group != nullptr;
  if (has_epsilon) {
    LRT_TENSOR_RETURN_IF_ERROR(graph::GetStatus(op.inputs[2]));
    LRT_TENSOR_RETURN_IF_ERROR(
        ValidateScalarOrSize1Tensor(op.inputs[2], "epsilon", "RmsNorm"));
    LRT_TENSOR_ASSIGN_OR_RETURN(auto info, graph::GetInfo(op.inputs[2]));
    if (info.buffer) {
      LockedBufferSpan<const float> epsilon_lock =
          info.buffer->Lock().As<const float>();
      epsilon = epsilon_lock.data()[0];
    }
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(const RmsNormOperation& data,
                                op.As<RmsNormOperation>());
    epsilon = data.epsilon;
  }

  const ml_drift::BHWC in_shape = input.tensor_desc.GetBHWCShape();
  if (!input.tensor_desc.HasAxis(ml_drift::Axis::kDepth) && in_shape.c > 0 &&
      in_shape.c % 4 == 0) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        bool fused, TryBuildFusedRmsNormGpuOp(op, ctx, input, has_scale,
                                              epsilon, outputs[0]));
    if (fused) {
      return absl::OkStatus();
    }
  }

  if (!has_scale) {
    auto output = ctx.gpu_model_builder->RMSNormalization(input, epsilon);
    ctx.graph_tensor_to_handle.insert({outputs[0], output});
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(auto scale_info, graph::GetInfo(op.inputs[1]));
    if (scale_info.buffer &&
        !ctx.external_weight_names.contains(scale_info.name)) {
      ml_drift::Tensor<ml_drift::Linear, ml_drift::DataType::kFloat32> gamma;
      gamma.shape = ml_drift::Linear(scale_info.GetSize());
      auto lock = scale_info.buffer->Lock();
      auto span = std::move(lock).As<const float>();
      gamma.data.assign(span.begin(), span.end());

      auto output =
          ctx.gpu_model_builder->RMSNormalization(input, epsilon, &gamma);
      ctx.graph_tensor_to_handle.insert({outputs[0], output});
    } else {
      LRT_TENSOR_ASSIGN_OR_RETURN(const auto scale,
                                  GetTensorHandle(ctx, op.inputs[1]));
      auto rms_norm_output =
          ctx.gpu_model_builder->RMSNormalization(input, epsilon);
      auto output =
          ctx.gpu_model_builder->Multiplication(rms_norm_output, scale);
      ctx.graph_tensor_to_handle.insert({outputs[0], output});
    }
  }
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<FillSegmentPosOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto params,
                              GetTensorHandle(ctx, op.inputs[0],
                                              /*create_if_not_found=*/true,
                                              /*create_linear_tensor=*/true));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_info,
                              graph::GetInfo(outputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto data_type,
                              GetMlDriftDataType(output_info.type));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto shape, ShapeToBHWC(output_info.shape));
  auto output = ctx.gpu_model_builder->AddTensor(shape, data_type);

  LRT_TENSOR_ASSIGN_OR_RETURN(const FillSegmentPosOperation& data,
                              op.As<FillSegmentPosOperation>());
  ml_drift::GPUOperation fill_op;
  ml_drift::BufferDescriptor buffer_desc;
  buffer_desc.element_type = ml_drift::DataType::kInt32;
  buffer_desc.element_size = 1;
  buffer_desc.memory_type = ml_drift::MemoryType::kGlobal;
  fill_op.AddSrcBuffer("src", buffer_desc);
  fill_op.AddDstTensor("dst", output.tensor_desc);
  fill_op.args_.AddInt("param_index", data.param_index);
  fill_op.tensor_to_grid_ = ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
  fill_op.code_ = R"(
  MAIN_FUNCTION($0) {
    int X = ucl::GetGlobalId<0>();
    int Y = ucl::GetGlobalId<1>();
    int S = ucl::GetGlobalId<2>();
    if (X >= args.dst.Width() || Y >= args.dst.Height() || S >= args.dst.Slices()) {
      return;
    }
    args.dst::type res_value;
    int offset = args.src.Read(args.param_index);
    res_value.x = ucl::Convert<args.dst::scalar_type>(offset + X);
    res_value.y = ucl::Convert<args.dst::scalar_type>(offset + X);
    res_value.z = ucl::Convert<args.dst::scalar_type>(offset + X);
    res_value.w = ucl::Convert<args.dst::scalar_type>(offset + X);
    args.dst.Write(res_value, X, Y, S);
  }
  )";
  ctx.gpu_model_builder->AddGpuOperation(
      {params}, output,
      std::make_unique<ml_drift::GPUOperation>(std::move(fill_op)),
      "fill_segment_pos");

  ctx.graph_tensor_to_handle.insert({outputs[0], output});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<FillAttentionMaskOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto params,
                              GetTensorHandle(ctx, op.inputs.at(0),
                                              /*create_if_not_found=*/true,
                                              /*create_linear_tensor=*/true));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_info,
                              graph::GetInfo(outputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto shape, ShapeToBHWC(output_info.shape));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto data_type,
      GetMlDriftDataType(output_info.type, ctx.default_float_type));
  auto output = ctx.gpu_model_builder->AddTensor(shape, data_type);

  LRT_TENSOR_ASSIGN_OR_RETURN(const FillAttentionMaskOperation& data,
                              op.As<FillAttentionMaskOperation>());

  ml_drift::GPUOperation mask_op;
  ml_drift::BufferDescriptor params_buffer;
  params_buffer.element_type = ml_drift::DataType::kInt32;
  params_buffer.element_size = 1;
  mask_op.AddSrcBuffer("params", params_buffer);
  mask_op.AddDstTensor("dst", output.tensor_desc);
  const bool is_decode = (output_info.shape[output_info.shape.size() - 2] == 1);
  mask_op.args_.AddInt("is_local", data.is_local);
  mask_op.args_.AddInt("sliding_window_size", data.sliding_window_size);
  mask_op.args_.AddInt("is_decode", is_decode ? 1 : 0);
  mask_op.args_.AddFloat("neg_inf", -10000.0f);
  mask_op.tensor_to_grid_ = ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
  mask_op.code_ = R"(
    MAIN_FUNCTION($0) {
      int linear_xb = ucl::GetGlobalId<0>();
      int X = linear_xb / args.dst.Batch();  // query_pos
      int B = linear_xb % args.dst.Batch();
      int Y = ucl::GetGlobalId<1>();  // head index (height)
      int S = ucl::GetGlobalId<2>();  // channel slice

      if (X >= args.dst.Width() || Y >= args.dst.Height() || S >= args.dst.Slices()) {
        return;
      }

      args.dst.SetBatchRef(B);

      int time_step = args.params.Read(0);
      int query_index = time_step + X;
      int base_key = S * 4;

      float mask0 = 0.0f;
      int key0 = base_key + 0;
      if (key0 < args.dst.Channels()) {
        int actual_key0 = key0;
        bool masked0 = (actual_key0 < 0) || (actual_key0 > query_index);
        if (args.is_local != 0 && args.sliding_window_size > 0 &&
            (query_index - actual_key0) >= args.sliding_window_size) {
          masked0 = true;
        }
        mask0 = masked0 ? args.neg_inf : 0.0f;
      }

      float mask1 = 0.0f;
      int key1 = base_key + 1;
      if (key1 < args.dst.Channels()) {
        int actual_key1 = key1;
        bool masked1 = (actual_key1 < 0) || (actual_key1 > query_index);
        if (args.is_local != 0 && args.sliding_window_size > 0 &&
            (query_index - actual_key1) >= args.sliding_window_size) {
          masked1 = true;
        }
        mask1 = masked1 ? args.neg_inf : 0.0f;
      }

      float mask2 = 0.0f;
      int key2 = base_key + 2;
      if (key2 < args.dst.Channels()) {
        int actual_key2 = key2;
        bool masked2 = (actual_key2 < 0) || (actual_key2 > query_index);
        if (args.is_local != 0 && args.sliding_window_size > 0 &&
            (query_index - actual_key2) >= args.sliding_window_size) {
          masked2 = true;
        }
        mask2 = masked2 ? args.neg_inf : 0.0f;
      }

      float mask3 = 0.0f;
      int key3 = base_key + 3;
      if (key3 < args.dst.Channels()) {
        int actual_key3 = key3;
        bool masked3 = (actual_key3 < 0) || (actual_key3 > query_index);
        if (args.is_local != 0 && args.sliding_window_size > 0 &&
            (query_index - actual_key3) >= args.sliding_window_size) {
          masked3 = true;
        }
        mask3 = masked3 ? args.neg_inf : 0.0f;
      }

      args.dst::type res_value;
      res_value.x = ucl::Convert<args.dst::scalar_type>(mask0);
      res_value.y = ucl::Convert<args.dst::scalar_type>(mask1);
      res_value.z = ucl::Convert<args.dst::scalar_type>(mask2);
      res_value.w = ucl::Convert<args.dst::scalar_type>(mask3);
      args.dst.Write(res_value, X, Y, S);
    }
  )";

  ctx.gpu_model_builder->AddGpuOperation(
      {params}, {output},
      std::make_unique<ml_drift::GPUOperation>(std::move(mask_op)),
      "apply_attention_mask");
  ctx.graph_tensor_to_handle.insert({outputs[0], output});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<FillRopeCosSinOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(RopeCosSinTensors cos_sin,
                              PopulateFillRopeCosSinBuffers(op));
  LRT_TENSOR_RETURN_IF_ERROR(GetTensorHandle(ctx, cos_sin.cos).status());
  LRT_TENSOR_RETURN_IF_ERROR(GetTensorHandle(ctx, cos_sin.sin).status());
  return absl::OkStatus();
}

absl::Status OpMixin<AddValuesToKvCacheOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto key_cache,
                              GetTensorHandle(ctx, op.inputs.at(0),
                                              /*create_if_not_found=*/true,
                                              /*create_linear_tensor=*/false,
                                              /*force_buffer_storage=*/false));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const auto value_cache,
      GetTensorHandle(ctx, op.inputs.at(1),
                      /*create_if_not_found=*/true,
                      /*create_linear_tensor=*/false,
                      /*force_buffer_storage=*/false,
                      ml_drift::TensorDescriptor::PhysicalLayout1D::kDHWBCC4));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto key,
                              GetTensorHandle(ctx, op.inputs.at(2)));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto value,
                              GetTensorHandle(ctx, op.inputs.at(3)));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto params,
                              GetTensorHandle(ctx, op.inputs.at(4),
                                              /*create_if_not_found=*/true,
                                              /*create_linear_tensor=*/true));

  LRT_TENSOR_ASSIGN_OR_RETURN(const AddValuesToKvCacheOperation& data,
                              op.As<AddValuesToKvCacheOperation>());

  // Note: Unlike `AddValuesToCacheOperation` (which delegates to
  // `litert::ml_drift::CreateAddValuesToCache` and writes packed linear buffers
  // in `kOSpatialIOGroupO4I4` / `kOSpatialIOGroupI4O4` layout),
  // `AddValuesToKvCacheOperation` stores `cache_k` and `cache_v` as standard 4D
  // `BHWC` tensors (`[batch, kv_heads, cache_size, head_dim]`) consumed by
  // `MatMulWithCacheOperation` and `ExtractLocalCacheOperation`.
  std::string code =
      absl::Substitute(R"(
MAIN_FUNCTION($$0) {
  int X = ucl::GetGlobalId<0>();
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.src_k.Width() || Y >= args.batch_size || S >= args.src_k.Slices()) {
    return;
  }
  int token_index_offset = args.params.Read($0);
  int active_tokens = args.params.Read($1);
  int token_index = token_index_offset + X;
  if (token_index >= args.cache_size || token_index >= active_tokens) {
    return;
  }

  int target_head = Y % args.cache_heads;
  int b = Y / args.cache_heads;
  int src_y;
  if (args.cache_heads >= args.src_k.Height()) {
    int group_size = max(1, args.cache_heads / args.src_k.Height());
    src_y = min(target_head / group_size, args.src_k.Height() - 1);
  } else {
    int group_size = max(1, args.src_k.Height() / args.cache_heads);
    src_y = min(target_head * group_size, args.src_k.Height() - 1);
  }

  args.src_k::type value_k = args.src_k.Read(X, src_y, S);
  args.src_v::type value_v = args.src_v.Read(X, src_y, S);
  {
    // cache_k stored as BHWC: [batch, kv_heads, cache_size, head_dim]
    args.cache_k.SetBatchRef(b);
    args.cache_k.Write(value_k, token_index, target_head, S);
  }
  {
    // cache_v stored as BHWC: [batch, kv_heads, cache_size, head_dim]
    args.cache_v.SetBatchRef(b);
    args.cache_v.Write(value_v, token_index, target_head, S);
  }
})",
                       data.token_index_offset, data.active_tokens);

  class AddValuesToKvCacheOp : public ml_drift::GPUOperation {
   public:
    AddValuesToKvCacheOp() = default;
    ml_drift::int3 GetGridSize() const override {
      return ml_drift::int3(src_[0]->Width(), batch_size_, src_[0]->Slices());
    }

    // Move only
    AddValuesToKvCacheOp(AddValuesToKvCacheOp&& operation) = default;
    AddValuesToKvCacheOp& operator=(AddValuesToKvCacheOp&& operation) = default;
    AddValuesToKvCacheOp(const AddValuesToKvCacheOp&) = delete;
    AddValuesToKvCacheOp& operator=(const AddValuesToKvCacheOp&) = delete;

    int batch_size_ = 1;
  };

  AddValuesToKvCacheOp custom_op;
  const int kv_heads_count = data.num_of_kv_heads;
  custom_op.batch_size_ = data.kv_cache_batch_size * kv_heads_count;
  custom_op.args_.AddInt("batch_size", custom_op.batch_size_);
  custom_op.args_.AddInt("cache_heads", kv_heads_count);
  custom_op.args_.AddInt("cache_size", data.cache_size);
  custom_op.args_.AddInt("head_size", data.head_dimension);
  custom_op.AddSrcTensor("src_k", key.tensor_desc);
  custom_op.AddSrcTensor("src_v", value.tensor_desc);
  ml_drift::BufferDescriptor params_buffer;
  params_buffer.element_type = ml_drift::DataType::kInt32;
  params_buffer.element_size = 1;
  custom_op.AddSrcBuffer("params", params_buffer);
  custom_op.AddDstTensor("cache_k", key_cache.tensor_desc);
  custom_op.AddDstTensor("cache_v", value_cache.tensor_desc);
  custom_op.code_ = code;

  ctx.gpu_model_builder->AddGpuOperation(
      {key, value, params}, {key_cache, value_cache},
      std::make_unique<AddValuesToKvCacheOp>(std::move(custom_op)),
      "cache_update");

  ctx.graph_tensor_to_handle.insert({outputs[0], key_cache});
  ctx.graph_tensor_to_handle.insert({outputs[1], value_cache});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<AddValuesToCacheOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto key_cache,
                              GetTensorHandle(ctx, op.inputs.at(0),
                                              /*create_if_not_found=*/true,
                                              /*create_linear_tensor=*/false,
                                              /*force_buffer_storage=*/true));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto value_cache,
                              GetTensorHandle(ctx, op.inputs.at(1),
                                              /*create_if_not_found=*/true,
                                              /*create_linear_tensor=*/false,
                                              /*force_buffer_storage=*/true));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto key,
                              GetTensorHandle(ctx, op.inputs.at(2)));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto value,
                              GetTensorHandle(ctx, op.inputs.at(3)));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto params,
                              GetTensorHandle(ctx, op.inputs.at(4),
                                              /*create_if_not_found=*/true,
                                              /*create_linear_tensor=*/true));

  LRT_TENSOR_ASSIGN_OR_RETURN(const AddValuesToCacheOperation& data,
                              op.As<AddValuesToCacheOperation>());

  // `CreateAddValuesToCache` writes one cache row per (batch, KV head) index
  // y < kv_cache_batch_size * num_of_kv_heads, read from height y % height of
  // batch 0 of the new keys and values (`head_size` channels). So they must be
  // [1, kv_cache_batch_size * num_of_kv_heads, seq_len, head_dimension], or
  // [1, 1, seq_len, head_dimension] to write the same row to every head.
  const int rows = data.kv_cache_batch_size * data.num_of_kv_heads;
  auto check_shape = [&](absl::string_view name,
                         const ml_drift::GpuModelBuilder::TensorHandle& t) {
    const ml_drift::BHWC shape = t.tensor_desc.GetBHWCShape();
    if (shape.b != 1 || (shape.h != rows && shape.h != 1) ||
        shape.c != data.head_dimension) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "AddValuesToCache expects the %s to have shape [1, %d, seq_len, %d] "
          "(1, kv_cache_batch_size * num_of_kv_heads, seq_len, "
          "head_dimension) or [1, 1, seq_len, %d], got [%d, %d, %d, %d].",
          name, rows, data.head_dimension, data.head_dimension, shape.b,
          shape.h, shape.w, shape.c));
    }
    return absl::OkStatus();
  };
  LRT_TENSOR_RETURN_IF_ERROR(check_shape("key", key));
  LRT_TENSOR_RETURN_IF_ERROR(check_shape("value", value));

  litert::ml_drift::AddValuesToCacheAttributes attr;
  attr.kv_cache_batch_size = rows;
  attr.cache_size = data.cache_size;
  attr.head_size = data.head_dimension;
  attr.token_index_offset_param_idx = data.token_index_offset;
  attr.active_tokens_param_idx = data.active_tokens;

  ml_drift::OperationDef op_def;
  op_def.src_tensors = {key.tensor_desc, value.tensor_desc, params.tensor_desc};
  op_def.dst_tensors = {key_cache.tensor_desc, value_cache.tensor_desc};

  ctx.gpu_model_builder->AddGpuOperation(
      {key, value, params}, {key_cache, value_cache},
      litert::ml_drift::CreateAddValuesToCache(op_def, attr), "cache_update");

  ctx.graph_tensor_to_handle.insert({outputs[0], key_cache});
  ctx.graph_tensor_to_handle.insert({outputs[1], value_cache});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<QkNormOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  if (op.inputs.size() < 2 || op.inputs.size() > 3) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "QkNorm expects 2 or 3 inputs, got %d", op.inputs.size()));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto input,
                              GetTensorHandle(ctx, op.inputs.at(0)));

  const graph::Tensor& scale_tensor = op.inputs.at(1);
  bool has_scale = scale_tensor.group != nullptr;
  if (has_scale) {
    LRT_TENSOR_RETURN_IF_ERROR(graph::GetStatus(scale_tensor));
  }

  float epsilon = 1e-6f;
  bool has_epsilon = op.inputs.size() > 2 && op.inputs[2].group != nullptr;
  if (has_epsilon) {
    LRT_TENSOR_RETURN_IF_ERROR(graph::GetStatus(op.inputs[2]));
    LRT_TENSOR_RETURN_IF_ERROR(
        ValidateScalarOrSize1Tensor(op.inputs[2], "epsilon", "QkNorm"));
    LRT_TENSOR_ASSIGN_OR_RETURN(auto info, graph::GetInfo(op.inputs[2]));
    if (info.buffer) {
      LockedBufferSpan<const float> epsilon_lock =
          info.buffer->Lock().As<const float>();
      epsilon = epsilon_lock.data()[0];
    }
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(const QkNormOperation& data,
                                op.As<QkNormOperation>());
    epsilon = data.epsilon;
  }

  const ml_drift::BHWC in_shape = input.tensor_desc.GetBHWCShape();
  if (!input.tensor_desc.HasAxis(ml_drift::Axis::kDepth) && in_shape.c > 0 &&
      in_shape.c % 4 == 0) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        bool fused, TryBuildFusedRmsNormGpuOp(op, ctx, input, has_scale,
                                              epsilon, outputs[0]));
    if (fused) {
      return absl::OkStatus();
    }
  }

  if (!has_scale) {
    auto output = ctx.gpu_model_builder->RMSNormalization(input, epsilon);
    ctx.graph_tensor_to_handle.insert({outputs[0], output});
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(auto scale_info, graph::GetInfo(op.inputs[1]));
    if (scale_info.buffer &&
        !ctx.external_weight_names.contains(scale_info.name)) {
      ml_drift::Tensor<ml_drift::Linear, ml_drift::DataType::kFloat32> gamma;
      gamma.shape = ml_drift::Linear(scale_info.GetSize());
      auto lock = scale_info.buffer->Lock();
      auto span = std::move(lock).As<const float>();
      gamma.data.assign(span.begin(), span.end());

      auto output =
          ctx.gpu_model_builder->RMSNormalization(input, epsilon, &gamma);
      ctx.graph_tensor_to_handle.insert({outputs[0], output});
    } else {
      LRT_TENSOR_ASSIGN_OR_RETURN(const auto scale,
                                  GetTensorHandle(ctx, op.inputs[1]));
      auto rms_norm_output =
          ctx.gpu_model_builder->RMSNormalization(input, epsilon);
      auto output =
          ctx.gpu_model_builder->Multiplication(rms_norm_output, scale);
      ctx.graph_tensor_to_handle.insert({outputs[0], output});
    }
  }
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<ActivationSparsityOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto input,
                              GetTensorHandle(ctx, op.inputs.at(0)));
  LRT_TENSOR_ASSIGN_OR_RETURN(const ActivationSparsityOperation& data,
                              op.As<ActivationSparsityOperation>());

  // This is a simplified version of the activation sparsity kernel.
  // A real implementation would have a more complex reduction to calculate
  // the threshold.
  ml_drift::GPUOperation sparsity_op;
  sparsity_op.AddSrcTensor("src", input.tensor_desc);
  sparsity_op.AddDstTensor("dst", input.tensor_desc);
  sparsity_op.args_.AddFloat("stddev_multiplier", data.stddev_multiplier);
  sparsity_op.tensor_to_grid_ = ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
  sparsity_op.code_ = R"(
  MAIN_FUNCTION($0) {
    int X = ucl::GetGlobalId<0>();
    int Y = ucl::GetGlobalId<1>();
    int S = ucl::GetGlobalId<2>();
    if (X >= args.dst.Width() || Y >= args.dst.Height() || S >= args.dst.Slices()) {
      return;
    }
    args.dst::type res_value = args.src.Read(X, Y, S);
    // A real implementation would calculate the threshold based on the input.
    float threshold = args.stddev_multiplier * 0.1;
    if (res_value.x < threshold) {
      res_value.x = 0.0f;
    }
    if (res_value.y < threshold) {
      res_value.y = 0.0f;
    }
    if (res_value.z < threshold) {
      res_value.z = 0.0f;
    }
    if (res_value.w < threshold) {
      res_value.w = 0.0f;
    }
    args.dst.Write(res_value, X, Y, S);
  }
  )";
  ctx.gpu_model_builder->AddGpuOperation(
      {input}, {input},
      std::make_unique<ml_drift::GPUOperation>(std::move(sparsity_op)),
      "activation_sparsity");

  ctx.graph_tensor_to_handle.insert({outputs[0], input});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<SelectMaskOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto scores,
                              GetTensorHandle(ctx, op.inputs.at(0)));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto mask,
                              GetTensorHandle(ctx, op.inputs.at(1)));

  auto masked_scores = ctx.gpu_model_builder->AddTensor(scores.tensor_desc);
  ml_drift::ElementwiseDescriptor op_desc;
  if (scores.tensor_desc.GetDataType() == ml_drift::DataType::kFloat32) {
    op_desc.args.AddFloat("min_float",
                          std::numeric_limits<float>::max() * -0.7f);
  } else {
    op_desc.args.AddHalf("min_float",
                         static_cast<ml_drift::half>(65504 * -0.7f));
  }
  op_desc.code = R"(
      out_value.x = in2_value.x != 0.0f ? args.min_float : in_value.x;
      out_value.y = in2_value.y != 0.0f ? args.min_float : in_value.y;
      out_value.z = in2_value.z != 0.0f ? args.min_float : in_value.z;
      out_value.w = in2_value.w != 0.0f ? args.min_float : in_value.w;
  )";

  ml_drift::OperationDef definition;
  definition.src_tensors.push_back(scores.tensor_desc);
  definition.src_tensors.push_back(mask.tensor_desc);
  definition.dst_tensors.push_back(masked_scores.tensor_desc);

  ctx.gpu_model_builder->AddGpuOperation(
      {scores, mask}, {masked_scores},
      std::make_unique<ml_drift::GPUOperation>(ml_drift::CreateGpuOperation(
          definition, std::move(op_desc), mask.tensor_desc.GetBHWCShape(),
          masked_scores.tensor_desc.GetBHWCShape())),
      "select_mask");

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  ctx.graph_tensor_to_handle.insert({outputs[0], masked_scores});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<WriteCurrentTokensOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto input,
                              GetTensorHandle(ctx, op.inputs.at(0)));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto params,
                              GetTensorHandle(ctx, op.inputs.at(1),
                                              /*create_if_not_found=*/true,
                                              /*create_linear_tensor=*/true));

  ml_drift::GPUOperation write_op;
  write_op.AddSrcTensor("src", input.tensor_desc);
  ml_drift::BufferDescriptor params_buffer;
  params_buffer.element_type = ml_drift::DataType::kInt32;
  params_buffer.element_size = 1;
  write_op.AddDstBuffer("dst", params_buffer);
  write_op.tensor_to_grid_ = ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
  write_op.code_ = R"(
    MAIN_FUNCTION($0) {
      int X = ucl::GetGlobalId<0>();
      int Y = ucl::GetGlobalId<1>();
      if (X >= args.src.Width() || Y >= args.src.Height()) {
        return;
      }
      args.src.SetBatchRef(Y);
      int token = args.src.Read(X, 0, 0).x;
      args.dst.Write(token, Y * args.src.Width() + X + 2);
    }
  )";
  ctx.gpu_model_builder->AddGpuOperation(
      {input}, {params},
      std::make_unique<ml_drift::GPUOperation>(std::move(write_op)),
      "write_current_tokens");

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_info,
                              graph::GetInfo(outputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto data_type,
      GetMlDriftDataType(output_info.type, ctx.default_float_type));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto shape, ShapeToBHWC(output_info.shape));
  auto output = ctx.gpu_model_builder->AddTensor(shape, data_type);
  ctx.graph_tensor_to_handle.insert({outputs[0], output});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<MatMulWithCacheOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::MatMulWithCacheOperation& op_data,
                              op.As<graph::MatMulWithCacheOperation>());

  bool is_k = !op_data.is_v;
  bool is_local = op_data.is_local;
  int sliding_window_size = op_data.sliding_window_size;

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto lhs,
                              GetTensorHandle(ctx, op.inputs.at(0)));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const auto rhs,
      GetTensorHandle(
          ctx, op.inputs.at(1),
          /*create_if_not_found=*/true,
          /*create_linear_tensor=*/false,
          /*force_buffer_storage=*/false,
          is_k ? ml_drift::TensorDescriptor::PhysicalLayout1D::kDCHWBC4
               : ml_drift::TensorDescriptor::PhysicalLayout1D::kDHWBCC4));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto params,
                              GetTensorHandle(ctx, op.inputs.at(2),
                                              /*create_if_not_found=*/true,
                                              /*create_linear_tensor=*/true));

  auto lhs_shape = lhs.tensor_desc.GetBHWCShape();
  auto rhs_shape = rhs.tensor_desc.GetBHWCShape();
  int cache_size = rhs_shape.w;
  int head_dim = rhs_shape.c;

  auto custom_op = std::make_unique<ml_drift::GPUOperation>();
  custom_op->AddSrcTensor("src_tensor_0", lhs.tensor_desc);
  custom_op->AddSrcTensor("src_tensor_1", rhs.tensor_desc);
  custom_op->args_.AddInt("is_local", is_local ? 1 : 0);
  custom_op->args_.AddInt("sliding_window_size", sliding_window_size);

  ml_drift::BufferDescriptor params_buffer;
  params_buffer.element_type = ml_drift::DataType::kInt32;
  params_buffer.element_size = 1;
  custom_op->AddSrcBuffer("src_buffer_0", params_buffer);

  ml_drift::BHWC output_shape;
  if (is_k) {
    output_shape =
        ml_drift::BHWC(lhs_shape.b, lhs_shape.h, lhs_shape.w, cache_size);
  } else {
    output_shape =
        ml_drift::BHWC(lhs_shape.b, lhs_shape.h, lhs_shape.w, head_dim);
  }
  auto output = ctx.gpu_model_builder->AddTensor(output_shape,
                                                 lhs.tensor_desc.GetDataType());
  custom_op->AddDstTensor("dst_tensor_0", output.tensor_desc);

  if (is_k) {
    custom_op->code_ = R"(
      MAIN_FUNCTION($0) {
        int X = ucl::GetGlobalId<0>(); // Slice index of output (token_index / 4)
        int Y = ucl::GetGlobalId<1>(); // Head index
        int Z = ucl::GetGlobalId<2>(); // Query token index

        int active_tokens = args.src_buffer_0.Read(1);

        if (X >= args.dst_tensor_0.Slices() || Y >= args.dst_tensor_0.Height() || Z >= args.dst_tensor_0.Width()) return;

        int start_token = args.is_local ? max(0, active_tokens - args.sliding_window_size) : 0;
        if (X * 4 + 3 < start_token) {
          args.dst_tensor_0::type lrt_wv = ucl::Init<args.dst_tensor_0::type>(-10000.0f);
          args.dst_tensor_0.Write(lrt_wv, Z, Y, X);
          return;
        }

        float4 sum = ucl::Init<float4>(0.0f);
        int channel_slices = args.src_tensor_0.Slices();
        int group_size = max(1, args.dst_tensor_0.Height() / args.src_tensor_1.Height());
        int src_y = min(Y / group_size, args.src_tensor_1.Height() - 1);

        for (int s = 0; s < channel_slices; ++s) {
          float4 q = ucl::Convert<float4>(args.src_tensor_0.Read(Z, Y, s));

          float4 k_0 = ucl::Convert<float4>(args.src_tensor_1.Read(X * 4 + 0, src_y, s));
          float4 k_1 = ucl::Convert<float4>(args.src_tensor_1.Read(X * 4 + 1, src_y, s));
          float4 k_2 = ucl::Convert<float4>(args.src_tensor_1.Read(X * 4 + 2, src_y, s));
          float4 k_3 = ucl::Convert<float4>(args.src_tensor_1.Read(X * 4 + 3, src_y, s));

          sum.x += q.x * k_0.x + q.y * k_0.y + q.z * k_0.z + q.w * k_0.w;
          sum.y += q.x * k_1.x + q.y * k_1.y + q.z * k_1.z + q.w * k_1.w;
          sum.z += q.x * k_2.x + q.y * k_2.y + q.z * k_2.z + q.w * k_2.w;
          sum.w += q.x * k_3.x + q.y * k_3.y + q.z * k_3.z + q.w * k_3.w;
        }

        if (X * 4 + 0 < start_token || X * 4 + 0 >= active_tokens) sum.x = -10000.0f;
        if (X * 4 + 1 < start_token || X * 4 + 1 >= active_tokens) sum.y = -10000.0f;
        if (X * 4 + 2 < start_token || X * 4 + 2 >= active_tokens) sum.z = -10000.0f;
        if (X * 4 + 3 < start_token || X * 4 + 3 >= active_tokens) sum.w = -10000.0f;

        args.dst_tensor_0::type lrt_wv = ucl::Convert<args.dst_tensor_0::type>(sum);
        args.dst_tensor_0.Write(lrt_wv, Z, Y, X);
      }
    )";
  } else {
    custom_op->code_ = R"(
      MAIN_FUNCTION($0) {
        int X = ucl::GetGlobalId<0>(); // Channel slice index
        int Y = ucl::GetGlobalId<1>(); // Head index
        int Z = ucl::GetGlobalId<2>(); // Query token index

        int active_tokens = args.src_buffer_0.Read(1);

        if (X >= args.dst_tensor_0.Slices() || Y >= args.dst_tensor_0.Height() || Z >= args.dst_tensor_0.Width()) {
          return;
        }

        float4 sum = ucl::Init<float4>(0.0f);
        int group_size = max(1, args.dst_tensor_0.Height() / args.src_tensor_1.Height());
        int src_y = min(Y / group_size, args.src_tensor_1.Height() - 1);
        int active_tokens_four = active_tokens / 4;

        int start_token = args.is_local ? max(0, active_tokens - args.sliding_window_size) : 0;
        int start_token_four = start_token / 4;

        for (int k = start_token_four; k < active_tokens_four; ++k) {
          float4 score_four = ucl::Convert<float4>(args.src_tensor_0.Read(Z, Y, k));

          float4 v_0 = ucl::Convert<float4>(args.src_tensor_1.Read(k * 4 + 0, src_y, X));
          float4 v_1 = ucl::Convert<float4>(args.src_tensor_1.Read(k * 4 + 1, src_y, X));
          float4 v_2 = ucl::Convert<float4>(args.src_tensor_1.Read(k * 4 + 2, src_y, X));
          float4 v_3 = ucl::Convert<float4>(args.src_tensor_1.Read(k * 4 + 3, src_y, X));

          sum += score_four.x * v_0;
          sum += score_four.y * v_1;
          sum += score_four.z * v_2;
          sum += score_four.w * v_3;
        }

        int remainder = active_tokens % 4;
        if (remainder > 0 && active_tokens_four >= start_token_four) {
          float4 score_four = ucl::Convert<float4>(args.src_tensor_0.Read(Z, Y, active_tokens_four));
          int base_t = active_tokens_four * 4;
          if (remainder >= 1 && base_t + 0 >= start_token) {
            float4 v_0 = ucl::Convert<float4>(args.src_tensor_1.Read(base_t + 0, src_y, X));
            sum += score_four.x * v_0;
          }
          if (remainder >= 2 && base_t + 1 >= start_token) {
            float4 v_1 = ucl::Convert<float4>(args.src_tensor_1.Read(base_t + 1, src_y, X));
            sum += score_four.y * v_1;
          }
          if (remainder >= 3 && base_t + 2 >= start_token) {
            float4 v_2 = ucl::Convert<float4>(args.src_tensor_1.Read(base_t + 2, src_y, X));
            sum += score_four.z * v_2;
          }
        }
        args.dst_tensor_0::type lrt_wv = ucl::Convert<args.dst_tensor_0::type>(sum);
        args.dst_tensor_0.Write(lrt_wv, Z, Y, X);
      }
    )";
  }

  class MatMulOp : public ml_drift::GPUOperation {
   public:
    MatMulOp() = default;
    ml_drift::int3 GetGridSize() const override {
      return ml_drift::int3(dst_[0]->Slices(), dst_[0]->Height(),
                            dst_[0]->Width());
    }
  };

  MatMulOp matmul_op;
  matmul_op.args_ = std::move(custom_op->args_);
  matmul_op.code_ = custom_op->code_;
  matmul_op.AddSrcTensor("src_tensor_0", lhs.tensor_desc);
  matmul_op.AddSrcTensor("src_tensor_1", rhs.tensor_desc);
  matmul_op.AddSrcBuffer("src_buffer_0", params_buffer);
  matmul_op.AddDstTensor("dst_tensor_0", output.tensor_desc);

  ctx.gpu_model_builder->AddGpuOperation(
      {lhs, rhs, params}, output,
      std::make_unique<MatMulOp>(std::move(matmul_op)),
      is_k ? "matmul_with_cache_k" : "matmul_with_cache_v");

  ctx.graph_tensor_to_handle.insert({outputs[0], output});
  return CheckGpuOpOk(ctx, op);
}

class ExtractLocalKCacheOp : public ml_drift::GPUOperation {
 public:
  ExtractLocalKCacheOp(int local_cache_size, int kv_heads_count,
                       int slices_count)
      : local_cache_size_(local_cache_size),
        kv_heads_count_(kv_heads_count),
        slices_count_(slices_count) {}

  ml_drift::int3 GetGridSize() const override {
    return ml_drift::int3(local_cache_size_, kv_heads_count_, slices_count_);
  }

 private:
  int local_cache_size_;
  int kv_heads_count_;
  int slices_count_;
};

class ExtractLocalVCacheOp : public ml_drift::GPUOperation {
 public:
  ExtractLocalVCacheOp(int head_size, int kv_heads_count,
                       int local_cache_slices)
      : head_size_(head_size),
        kv_heads_count_(kv_heads_count),
        local_cache_slices_(local_cache_slices) {}

  ml_drift::int3 GetGridSize() const override {
    return ml_drift::int3(head_size_, kv_heads_count_, local_cache_slices_);
  }

 private:
  int head_size_;
  int kv_heads_count_;
  int local_cache_slices_;
};

absl::Status OpMixin<ExtractLocalCacheOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::ExtractLocalCacheOperation& op_data,
                              op.As<graph::ExtractLocalCacheOperation>());

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const auto k,
      GetTensorHandle(ctx, op.inputs.at(0),
                      /*create_if_not_found=*/true,
                      /*create_linear_tensor=*/false,
                      /*force_buffer_storage=*/false,
                      ml_drift::TensorDescriptor::PhysicalLayout1D::kDCHWBC4));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const auto v,
      GetTensorHandle(ctx, op.inputs.at(1),
                      /*create_if_not_found=*/true,
                      /*create_linear_tensor=*/false,
                      /*force_buffer_storage=*/false,
                      ml_drift::TensorDescriptor::PhysicalLayout1D::kDHWBCC4));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto params,
                              GetTensorHandle(ctx, op.inputs.at(2),
                                              /*create_if_not_found=*/true,
                                              /*create_linear_tensor=*/true));

  int local_cache_size = op_data.local_cache_size;
  int kv_heads_count = op_data.kv_heads_count;
  int head_size = op_data.head_size;
  int window_size = op_data.window_size;
  int global_cache_size = op_data.global_cache_size;
  int slices_count = (head_size + 3) / 4;
  int local_cache_slices = (local_cache_size + 3) / 4;

  auto k_shape = k.tensor_desc.GetBHWCShape();
  int ringbuffer_size = k_shape.w;

  auto k_local_bhwc =
      ml_drift::BHWC(1, kv_heads_count, local_cache_size, head_size);
  ml_drift::TensorDescriptor k_local_desc(
      k.tensor_desc.GetDataType(), ctx.gpu_model_builder->default_storage(),
      ml_drift::Layout::kHWC,
      ml_drift::TensorDescriptor::PhysicalLayout1D::kDCHWBC4);
  k_local_desc.SetBHWCShape(k_local_bhwc);
  auto k_local = ctx.gpu_model_builder->AddTensor(k_local_desc);

  auto v_local_bhwc =
      ml_drift::BHWC(1, kv_heads_count, head_size, local_cache_size);
  ml_drift::TensorDescriptor v_local_desc(
      v.tensor_desc.GetDataType(), ctx.gpu_model_builder->default_storage(),
      ml_drift::Layout::kHWC,
      ml_drift::TensorDescriptor::PhysicalLayout1D::kDCHWBC4);
  v_local_desc.SetBHWCShape(v_local_bhwc);
  auto v_local = ctx.gpu_model_builder->AddTensor(v_local_desc);

  // 1. K Cache Extraction
  auto k_op = std::make_unique<ExtractLocalKCacheOp>(
      local_cache_size, kv_heads_count, slices_count);
  k_op->args_.AddInt("ringbuffer_size", ringbuffer_size);
  k_op->args_.AddInt("local_cache_size", local_cache_size);
  k_op->args_.AddInt("window_size", window_size);
  k_op->args_.AddInt("global_cache_size", global_cache_size);
  k_op->args_.AddInt("kv_heads_count", kv_heads_count);
  k_op->args_.AddInt("slices_count", slices_count);
  k_op->AddSrcTensor("src_k", k.tensor_desc);
  ml_drift::BufferDescriptor params_buffer_k;
  params_buffer_k.element_type = ml_drift::DataType::kInt32;
  params_buffer_k.element_size = 1;
  k_op->AddSrcBuffer("params", params_buffer_k);
  k_op->AddDstTensor("local_k", k_local.tensor_desc);

  k_op->code_ = R"(
MAIN_FUNCTION($0) {
  int X = ucl::GetGlobalId<0>();
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.local_cache_size || Y >= args.kv_heads_count || S >= args.slices_count) {
    return;
  }

  int token_index_offset = args.params.Read(0);
  int dst_token_id = X;
  int start_step = max(0, token_index_offset - args.window_size + 1);
  int src_token_index = start_step + dst_token_id;
  if (src_token_index <= token_index_offset) {
    src_token_index %= args.ringbuffer_size;
    int group_size = max(1, args.kv_heads_count / args.src_k.Height());
    int src_kv_id = min(Y / group_size, args.src_k.Height() - 1);
    args.local_k::type lrt_wv = args.src_k.Read(src_token_index, src_kv_id, S);
    args.local_k.Write(lrt_wv, X, Y, S);
  } else {
    args.local_k::type lrt_wv = ucl::Init<args.local_k::type>(0.0f);
    args.local_k.Write(lrt_wv, X, Y, S);
  }
}
)";

  // 2. V Cache Extraction
  auto v_op = std::make_unique<ExtractLocalVCacheOp>(head_size, kv_heads_count,
                                                     local_cache_slices);
  v_op->args_.AddInt("ringbuffer_size", ringbuffer_size);
  v_op->args_.AddInt("local_cache_size", local_cache_size);
  v_op->args_.AddInt("window_size", window_size);
  v_op->args_.AddInt("global_cache_size", global_cache_size);
  v_op->args_.AddInt("kv_heads_count", kv_heads_count);
  v_op->args_.AddInt("local_cache_slices", local_cache_slices);
  v_op->AddSrcTensor("src_v", v.tensor_desc);
  ml_drift::BufferDescriptor params_buffer_v;
  params_buffer_v.element_type = ml_drift::DataType::kInt32;
  params_buffer_v.element_size = 1;
  v_op->AddSrcBuffer("params", params_buffer_v);
  v_op->AddDstTensor("local_v", v_local.tensor_desc);

  v_op->code_ = R"(
MAIN_FUNCTION($0) {
  int X = ucl::GetGlobalId<0>();
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.src_v.Channels() || Y >= args.kv_heads_count || S >= args.local_cache_slices) {
    return;
  }

  int token_index_offset = args.params.Read(0);
  int start_step = max(0, token_index_offset - args.window_size + 1);

  float val[4];
  for (int c4_idx = 0; c4_idx < 4; ++c4_idx) {
    int dst_token_id = S * 4 + c4_idx;
    int src_token_index = start_step + dst_token_id;
    if (src_token_index <= token_index_offset) {
      src_token_index %= args.ringbuffer_size;

      int group_size = max(1, args.kv_heads_count / args.src_v.Height());
      int src_kv_id = min(Y / group_size, args.src_v.Height() - 1);

      int src_channel_slice = X / 4;
      int src_channel_c4 = X % 4;
      float4 vec = ucl::Convert<float4>(args.src_v.Read(src_token_index, src_kv_id, src_channel_slice));
      val[c4_idx] = (src_channel_c4 == 0) ? vec.x : ((src_channel_c4 == 1) ? vec.y : ((src_channel_c4 == 2) ? vec.z : vec.w));
    } else {
      val[c4_idx] = 0.0f;
    }
  }

  args.local_v::type lrt_wv = ucl::Convert<args.local_v::type>(ucl::Init<float4>(val[0], val[1], val[2], val[3]));
  args.local_v.Write(lrt_wv, X, Y, S);
}
)";

  ctx.gpu_model_builder->AddGpuOperation({k, params}, k_local, std::move(k_op),
                                         "extract_local_k_cache");
  ctx.gpu_model_builder->AddGpuOperation({v, params}, v_local, std::move(v_op),
                                         "extract_local_v_cache");

  ctx.graph_tensor_to_handle.insert({outputs[0], k_local});
  ctx.graph_tensor_to_handle.insert({outputs[1], v_local});
  return CheckGpuOpOk(ctx, op);
}

absl::Status
OpMixin<SoftmaxWithRuntimeCheckOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto input,
                              GetTensorHandle(ctx, op.inputs.at(0)));

  const ml_drift::GpuModelBuilder::TensorHandle* runtime_check_tensor_ptr =
      nullptr;
  ml_drift::GpuModelBuilder::TensorHandle runtime_check_tensor;
  if (op.inputs.size() > 1) {
    LRT_TENSOR_ASSIGN_OR_RETURN(runtime_check_tensor,
                                GetTensorHandle(ctx, op.inputs.at(1),
                                                /*create_if_not_found=*/true,
                                                /*create_linear_tensor=*/true));
    runtime_check_tensor_ptr = &runtime_check_tensor;
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const SoftmaxWithRuntimeCheckOperation& data,
                              op.As<SoftmaxWithRuntimeCheckOperation>());

  ml_drift::SoftmaxRuntimeCheckDesc runtime_check_desc;
  if (data.end_ch_index.has_value()) {
    runtime_check_desc.end_ch_index = *data.end_ch_index;
  }

  auto output = ctx.gpu_model_builder->Softmax(input, runtime_check_desc,
                                               runtime_check_tensor_ptr);
  ctx.graph_tensor_to_handle.insert({outputs[0], output});
  return CheckGpuOpOk(ctx, op);
}

}  // namespace litert::tensor::graph
