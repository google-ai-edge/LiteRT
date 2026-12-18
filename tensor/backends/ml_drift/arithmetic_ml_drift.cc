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

#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/substitute.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernels/conv_wave_matrix_apple.h"  // from @ml_drift
#include "ml_drift/common/kernels/elementwise.h"  // from @ml_drift
#include "ml_drift/common/kernels/embedding_lookup.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected.h"  // from @ml_drift
#include "ml_drift/common/kernels/one_hot.h"  // from @ml_drift
#include "ml_drift/common/kernels/prelu.h"  // from @ml_drift
#include "ml_drift/common/kernels/quantize_and_dequantize.h"  // from @ml_drift
#include "ml_drift/common/kernels/reduce.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/model_hints.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/selectors/convolution_selector.h"  // from @ml_drift
#include "ml_drift/common/selectors/simple_selectors.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/tiled_quantized_fully_connected_kernel.h"
#include "tensor/arithmetic.h"
#include "tensor/arithmetic_graph.h"
#include "tensor/backends/ml_drift/hoisted_quantized_fc.h"
#include "tensor/backends/ml_drift/metal_decode_quantized_fc.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/backends/ml_drift/prefill_tiled_quantized_fc.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {

namespace ml_drift = ::ml_drift;

namespace {

bool IsQuantized(Type type) {
  return type == Type::kI8 || type == Type::kI4 || type == Type::kI2 ||
         type == Type::kU8 || type == Type::kU4;
}

template <typename T>
absl::StatusOr<ml_drift::BHWC> ShapeToBHWC(const T& shape, int fill_value = 1) {
  switch (shape.size()) {
    case 0:
      return ml_drift::BHWC(fill_value, fill_value, fill_value, fill_value);
    case 1:
      return ml_drift::BHWC(fill_value, fill_value, fill_value, shape[0]);
    case 2:
      return ml_drift::BHWC(shape[0], fill_value, fill_value, shape[1]);
    case 3:
      return ml_drift::BHWC(fill_value, shape[0], shape[1], shape[2]);
    case 4:
      return ml_drift::BHWC(shape[0], shape[1], shape[2], shape[3]);
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Cannot convert shape ", ShapeStr(shape), " to MlDrift BHWC."));
  }
}

template <typename T>
absl::StatusOr<ml_drift::OHWI> ShapeToOHWI(const T& shape) {
  switch (shape.size()) {
    case 2:
      return ml_drift::OHWI(shape[0], 1, 1, shape[1]);
    case 4:
      return ml_drift::OHWI(shape[0], shape[1], shape[2], shape[3]);
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Cannot convert shape ", ShapeStr(shape), " to MlDrift OHWI."));
  }
}

absl::StatusOr<ml_drift::Axis> GetMlDriftAxis(const std::vector<int>& shape,
                                              int axis) {
  switch (shape.size()) {
    case 1:
      return ml_drift::Axis::kChannels;
    case 2:
      if (axis == 0) {
        return ml_drift::Axis::kBatch;
      } else if (axis == 1) {
        return ml_drift::Axis::kChannels;
      } else {
        return absl::InvalidArgumentError(
            absl::StrCat("Cannot convert axis ", axis,
                         " to MlDrift Axis for shape ", ShapeStr(shape)));
      }
    case 3:
      return ml_drift::GetAxis(ml_drift::Layout::kHWC, axis);
    case 4:
      return ml_drift::GetAxis(ml_drift::Layout::kBHWC, axis);
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Cannot convert axis ", axis,
                       " to MlDrift Axis for shape ", ShapeStr(shape)));
  }
}

absl::StatusOr<ml_drift::GpuModelBuilder::TensorHandle> ApplyFusedActivation(
    MlDriftBuildContext& ctx, ml_drift::GpuModelBuilder::TensorHandle t,
    litert::tensor::FusedActivation fa) {
  switch (fa) {
    case litert::tensor::FusedActivation::kActNone:
      return t;
    case litert::tensor::FusedActivation::kActRelu: {
      return ctx.gpu_model_builder->ReLU(t, ml_drift::ReLUAttributes());
    }
    default:
      return absl::UnimplementedError("Unsupported activation function.");
  }
}

// Returns the range of the given `type`.
absl::StatusOr<std::pair<float, float>> GetMinMax(Type type) {
  switch (type) {
    case Type::kI8:
      return std::make_pair(
          static_cast<float>(std::numeric_limits<int8_t>::lowest()),
          static_cast<float>(std::numeric_limits<int8_t>::max()));
    case Type::kU8:
      return std::make_pair(
          static_cast<float>(std::numeric_limits<uint8_t>::lowest()),
          static_cast<float>(std::numeric_limits<uint8_t>::max()));
    default:
      return absl::UnimplementedError(
          absl::StrCat(type, " range has not been implemented."));
  }
}

// Returns the scale and zero point of the per-tensor quantized tensor `info`.
// A missing zero point is 0.
absl::StatusOr<std::pair<float, int64_t>> GetPerTensorQuantization(
    const graph::TensorInformation& info, absl::string_view op_name) {
  if (info.quantization == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat(op_name, " requires quantization parameters."));
  }
  auto pcq = info.quantization->As<const PerChannelAffineQuantization>();
  if (!pcq.ok() || pcq->scales.size() != 1) {
    return absl::UnimplementedError(absl::StrCat(
        op_name, " only supports per-tensor quantization in ML Drift."));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const int64_t zero_point, pcq->zero_points.Scalar<int64_t>(),
      _ << op_name << " needs a single integer zero point.");
  return std::make_pair(pcq->scales[0], zero_point);
}

// Adds an elementwise `op_type` operation of `lhs` and `rhs`, which is
// broadcast to the shape of `lhs`, writing to `out`.
void AddBroadcastBinaryOp(MlDriftBuildContext& ctx,
                          const ml_drift::GpuModelBuilder::TensorHandle& lhs,
                          const ml_drift::GpuModelBuilder::TensorHandle& rhs,
                          const ml_drift::GpuModelBuilder::TensorHandle& out,
                          ml_drift::OperationType op_type,
                          absl::string_view op_name) {
  ml_drift::OperationDef op_def = {
      .src_tensors = {lhs.tensor_desc, rhs.tensor_desc},
      .dst_tensors = {out.tensor_desc}};
  ctx.gpu_model_builder->AddGpuOperation(
      {lhs.id, rhs.id}, {out.id},
      std::make_unique<ml_drift::GPUOperation>(
          ml_drift::CreateElementwiseTwoInputWithBroadcast(
              ctx.gpu_model_builder->gpu_info(), op_def, op_type,
              lhs.tensor_desc.GetBHWCShape(), rhs.tensor_desc.GetBHWCShape(),
              out.tensor_desc.GetBHWCShape(),
              ml_drift::ElementwiseAttributes())),
      std::string(op_name));
}

// Adds the conversion of `in` to the type of `out`, writing to `out`.
void AddConversion(MlDriftBuildContext& ctx,
                   const ml_drift::GpuModelBuilder::TensorHandle& in,
                   const ml_drift::GpuModelBuilder::TensorHandle& out,
                   absl::string_view op_name) {
  ml_drift::ElementwiseDescriptor op_desc;
  op_desc.code = absl::Substitute(
      "out_value = ucl::Convert<$0>(in_value);",
      ml_drift::ToUclDataType(out.tensor_desc.GetDataType(), 4));
  ml_drift::OperationDef op_def = {.src_tensors = {in.tensor_desc},
                                   .dst_tensors = {out.tensor_desc}};
  ctx.gpu_model_builder->AddGpuOperation(
      {in.id}, {out.id},
      std::make_unique<ml_drift::GPUOperation>(
          ml_drift::CreateGpuOperation(op_def, std::move(op_desc))),
      std::string(op_name));
}

// Adds the dequantization `out = (in - zero_point) * scale` of the 8-bit
// integer tensor `in` of shape `shape`, quantized per tensor or per channel by
// `quantization`.
absl::Status AddDequantization(
    MlDriftBuildContext& ctx, const ml_drift::GpuModelBuilder::TensorHandle& in,
    const ml_drift::GpuModelBuilder::TensorHandle& out,
    const std::vector<int>& shape,
    const PerChannelAffineQuantization& quantization) {
  const std::vector<float>& scales = quantization.scales;
  if (scales.empty()) {
    return absl::InvalidArgumentError(
        "Dequantize expects at least 1 scale, got 0.");
  }
  LRT_TENSOR_RETURN_IF_ERROR(
      quantization.zero_points.Validate<int64_t>(scales.size()));
  if (scales.size() == 1) {
    // A single kernel: out = (in - zero_point) * scale, computed in fp32.
    LRT_TENSOR_ASSIGN_OR_RETURN(const int64_t zero_point,
                                quantization.zero_points.Scalar<int64_t>());
    ml_drift::ElementwiseDescriptor op_desc;
    op_desc.args.AddFloat("scale", scales[0], ml_drift::DataType::kFloat32);
    op_desc.args.AddFloat("zero_point", static_cast<float>(zero_point),
                          ml_drift::DataType::kFloat32);
    op_desc.code = absl::Substitute(
        R"(
out_value = ucl::Convert<$1>(
    (ucl::Convert<$0>(in_value) - ucl::Init<$0>(args.zero_point)) *
    ucl::Init<$0>(args.scale));
)",
        ml_drift::ToUclDataType(ml_drift::DataType::kFloat32, 4),
        ml_drift::ToUclDataType(out.tensor_desc.GetDataType(), 4));
    ml_drift::OperationDef op_def = {.src_tensors = {in.tensor_desc},
                                     .dst_tensors = {out.tensor_desc}};
    ctx.gpu_model_builder->AddGpuOperation(
        {in.id}, {out.id},
        std::make_unique<ml_drift::GPUOperation>(
            ml_drift::CreateGpuOperation(op_def, std::move(op_desc))),
        "dequantize");
    return absl::OkStatus();
  }

  // Per channel: the scales and zero points are broadcast along the other
  // dimensions.
  const int dim = quantization.quantized_dimension;
  if (dim < 0 || dim >= static_cast<int>(shape.size()) ||
      shape[dim] != static_cast<int>(scales.size())) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Dequantize expects ", scales.size(), " scales along dimension ", dim,
        " of a tensor of shape ", ShapeStr(shape), "."));
  }
  std::vector<int> params_shape(shape.size(), 1);
  params_shape[dim] = scales.size();
  LRT_TENSOR_ASSIGN_OR_RETURN(ml_drift::BHWC params_bhwc,
                              ShapeToBHWC(params_shape));
  ml_drift::TensorFloat32 scales_tensor;
  scales_tensor.shape = params_bhwc;
  scales_tensor.data = scales;
  // Computed in fp32, like the per-tensor kernel, so that fp16 models don't
  // round the scales, and converted to the type of `out` at the end.
  constexpr ml_drift::DataType kComputeType = ml_drift::DataType::kFloat32;
  auto scales_handle =
      ctx.gpu_model_builder->AddConstantTensor(scales_tensor, kComputeType);
  auto values = ctx.gpu_model_builder->Cast(in, kComputeType);
  auto centered = values;

  // We only subtract zero points if they are non-zero.
  if (!quantization.zero_points.IsSymmetric()) {
    ml_drift::TensorFloat32 zero_points_tensor;
    zero_points_tensor.shape = params_bhwc;
    LRT_TENSOR_ASSIGN_OR_RETURN(
        zero_points_tensor.data,
        quantization.zero_points.CopyAs<float>(scales.size()));
    auto zero_points_handle = ctx.gpu_model_builder->AddConstantTensor(
        zero_points_tensor, kComputeType);

    centered = ctx.gpu_model_builder->AddTensor(
        values.tensor_desc.GetBHWCShape(), kComputeType);
    AddBroadcastBinaryOp(ctx, values, zero_points_handle, centered,
                         ml_drift::OperationType::kSub, "dequantize_sub");
  }

  // The multiplication writes to `out` if it's fp32, else to an fp32 tensor
  // that is then converted to the type of `out`.
  const bool needs_conversion = out.tensor_desc.GetDataType() != kComputeType;
  auto scaled = needs_conversion
                    ? ctx.gpu_model_builder->AddTensor(
                          values.tensor_desc.GetBHWCShape(), kComputeType)
                    : out;
  AddBroadcastBinaryOp(ctx, centered, scales_handle, scaled,
                       ml_drift::OperationType::kMul, "dequantize_mul");
  if (needs_conversion) {
    AddConversion(ctx, scaled, out, "dequantize_convert");
  }
  return absl::OkStatus();
}

absl::Status CreateUnaryElementwiseOp(MlDriftBuildContext& ctx,
                                      const graph::Operation& operation,
                                      ml_drift::OperationType op_type,
                                      absl::string_view op_name) {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(operation));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input,
                              GetTensorHandle(ctx, operation.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));
  auto gpu_info = ctx.gpu_model_builder->gpu_info();
  ml_drift::OperationDef op_def = {.src_tensors = {input.tensor_desc},
                                   .dst_tensors = {out.tensor_desc}};
  ml_drift::GPUOperation elementwise;
  if (input.tensor_desc.GetBHWCShape() == out.tensor_desc.GetBHWCShape()) {
    elementwise =
        ml_drift::CreateElementwiseOneInput(gpu_info, op_def, op_type);
  } else {
    elementwise = ml_drift::CreateElementwiseOneInputWithBroadcast(
        gpu_info, op_def, op_type, input.tensor_desc.GetBHWCShape(),
        out.tensor_desc.GetBHWCShape());
  }
  ctx.gpu_model_builder->AddGpuOperation(
      {input.id}, {out.id},
      std::make_unique<ml_drift::GPUOperation>(std::move(elementwise)),
      std::string(op_name));
  return CheckGpuOpOk(ctx, operation);
}

bool SupportsScalarElementwise(ml_drift::OperationType op_type) {
  switch (op_type) {
    case ml_drift::OperationType::kAdd:
    case ml_drift::OperationType::kSub:
    case ml_drift::OperationType::kMul:
    case ml_drift::OperationType::kDiv:
    case ml_drift::OperationType::kMaximum:
    case ml_drift::OperationType::kMinimum:
    case ml_drift::OperationType::kPow:
      return true;
    default:
      return false;
  }
}

std::optional<float> TryReadConstantFloatScalar(const MlDriftBuildContext& ctx,
                                                const graph::Tensor& tensor) {
  if (ctx.graph_tensor_to_handle.contains(tensor)) {
    return std::nullopt;
  }
  absl::StatusOr<const graph::TensorInformation&> info = graph::GetInfo(tensor);
  if (!info.ok()) return std::nullopt;
  if (info->buffer == nullptr || info->quantization != nullptr ||
      (!info->buffer->As<OwningCpuBuffer>().ok() &&
       !info->buffer->As<SpanCpuBuffer>().ok())) {
    return std::nullopt;
  }
  if (!info->name.empty() && ctx.external_weight_names.contains(info->name)) {
    return std::nullopt;
  }
  if (!absl::c_all_of(info->shape, [](int d) { return d == 1; })) {
    return std::nullopt;
  }
  auto locked = info->buffer->Lock();
  if (locked.data() == nullptr) {
    return std::nullopt;
  }
  if (info->type == Type::kFP32) {
    if (locked.size() < sizeof(float)) return std::nullopt;
    float val = 0.0f;
    std::memcpy(&val, locked.data(), sizeof(val));
    return val;
  }
  if (info->type == Type::kBF16) {
    if (locked.size() < sizeof(bf16_t)) return std::nullopt;
    bf16_t val{};
    std::memcpy(&val, locked.data(), sizeof(val));
    return Conversion<Type::kFP32, Type::kBF16>::Call(val);
  }
  if (info->type == Type::kFP16) {
    if (locked.size() < sizeof(fp16_t)) return std::nullopt;
    fp16_t val{};
    std::memcpy(&val, locked.data(), sizeof(val));
    return Conversion<Type::kFP32, Type::kFP16>::Call(val);
  }
  return std::nullopt;
}

absl::Status CreateBinaryElementwiseOp(MlDriftBuildContext& ctx,
                                       const graph::Operation& operation,
                                       ml_drift::OperationType op_type,
                                       absl::string_view op_name) {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(operation));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));
  const auto gpu_info = ctx.gpu_model_builder->gpu_info();

  // Lower 1-element constant float operands (e.g. Gemma 4 `layer_scalar`) as
  // linkable scalar `CreateElementwise` ops rather than non-linkable broadcast
  // two-input ops, so `LinkNodes` fuses them into the producer kernel.
  if (SupportsScalarElementwise(op_type) &&
      (out.tensor_desc.GetDataType() == ml_drift::DataType::kFloat32 ||
       out.tensor_desc.GetDataType() == ml_drift::DataType::kFloat16)) {
    const std::optional<float> rhs_scalar =
        TryReadConstantFloatScalar(ctx, operation.inputs[1]);
    // `ml_drift::CreateElementwise` ignores `runtime_tensor_is_second` on its
    // `kPow` fast paths for `2.0f`/`3.0f`/`1.5f`, so keep LHS-scalar `Pow` on
    // the two-input path.
    const std::optional<float> lhs_scalar =
        (rhs_scalar.has_value() || op_type == ml_drift::OperationType::kPow)
            ? std::nullopt
            : TryReadConstantFloatScalar(ctx, operation.inputs[0]);
    if (rhs_scalar.has_value() || lhs_scalar.has_value()) {
      const bool scalar_is_lhs = lhs_scalar.has_value();
      const float scalar = scalar_is_lhs ? *lhs_scalar : *rhs_scalar;
      const graph::Tensor& runtime_tensor =
          operation.inputs[scalar_is_lhs ? 1 : 0];
      LRT_TENSOR_ASSIGN_OR_RETURN(auto runtime_handle,
                                  GetTensorHandle(ctx, runtime_tensor));
      if (runtime_handle.tensor_desc.GetBHWCShape() ==
              out.tensor_desc.GetBHWCShape() &&
          runtime_handle.tensor_desc.GetDataType() ==
              out.tensor_desc.GetDataType()) {
        ml_drift::OperationDef op_def = {
            .src_tensors = {runtime_handle.tensor_desc},
            .dst_tensors = {out.tensor_desc}};
        ml_drift::ElementwiseAttributes attr;
        attr.param = ml_drift::ScalarValue(scalar);
        attr.runtime_tensor_is_second = scalar_is_lhs;
        ml_drift::GPUOperation elementwise =
            ml_drift::CreateElementwise(gpu_info, op_def, op_type, attr);
        ctx.gpu_model_builder->AddGpuOperation(
            {runtime_handle.id}, {out.id},
            std::make_unique<ml_drift::GPUOperation>(std::move(elementwise)),
            std::string(op_name));
        return CheckGpuOpOk(ctx, operation);
      }
    }
  }

  const bool lhs_existed =
      ctx.graph_tensor_to_handle.contains(operation.inputs[0]);
  const bool rhs_existed =
      ctx.graph_tensor_to_handle.contains(operation.inputs[1]);
  LRT_TENSOR_ASSIGN_OR_RETURN(auto lhs,
                              GetTensorHandle(ctx, operation.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto rhs,
                              GetTensorHandle(ctx, operation.inputs[1]));
  const ml_drift::BHWC out_shape = out.tensor_desc.GetBHWCShape();
  if (op_type == ml_drift::OperationType::kMul ||
      op_type == ml_drift::OperationType::kAdd) {
    const bool lhs_matches = lhs.tensor_desc.GetBHWCShape() == out_shape;
    const bool rhs_matches = rhs.tensor_desc.GetBHWCShape() == out_shape;
    // Prefer putting the full-shape operand first, and when both match prefer
    // the already-produced op output (or the later-produced one when both
    // already exist) so `CreateElementwiseTwoInput` links into its producer via
    // `LinkNodes` even when the other operand is a lazily-registered input.
    const bool prefer_rhs_same_shape =
        (!lhs_existed && rhs_existed) ||
        (lhs_existed == rhs_existed && lhs.id < rhs.id);
    if ((!lhs_matches && rhs_matches) ||
        (lhs_matches && rhs_matches && prefer_rhs_same_shape)) {
      std::swap(lhs, rhs);
    }
  }

  if (lhs.tensor_desc.GetDataType() != rhs.tensor_desc.GetDataType()) {
    if (lhs.tensor_desc.GetDataType() == ml_drift::DataType::kFloat32 &&
        rhs.tensor_desc.GetDataType() == ml_drift::DataType::kFloat16) {
      lhs = ctx.gpu_model_builder->Cast(lhs, ml_drift::DataType::kFloat16);
    } else if (lhs.tensor_desc.GetDataType() == ml_drift::DataType::kFloat16 &&
               rhs.tensor_desc.GetDataType() == ml_drift::DataType::kFloat32) {
      rhs = ctx.gpu_model_builder->Cast(rhs, ml_drift::DataType::kFloat16);
    }
  }

  ml_drift::OperationDef op_def = {
      .src_tensors = {lhs.tensor_desc, rhs.tensor_desc},
      .dst_tensors = {out.tensor_desc}};
  ml_drift::GPUOperation elementwise;
  const ml_drift::BHWC lhs_shape = lhs.tensor_desc.GetBHWCShape();
  const ml_drift::BHWC rhs_shape = rhs.tensor_desc.GetBHWCShape();
  const bool rhs_unit_broadcast =
      (rhs_shape.b == 1 || rhs_shape.b == out_shape.b) &&
      (rhs_shape.h == 1 || rhs_shape.h == out_shape.h) &&
      (rhs_shape.w == 1 || rhs_shape.w == out_shape.w) &&
      (rhs_shape.c == 1 || rhs_shape.c == out_shape.c);
  if (lhs_shape == out_shape && rhs_unit_broadcast) {
    elementwise = ml_drift::CreateElementwiseTwoInput(gpu_info, op_def, op_type,
                                                      rhs_shape, out_shape);
  } else {
    elementwise = ml_drift::CreateElementwiseTwoInputWithBroadcast(
        gpu_info, op_def, op_type, lhs_shape, rhs_shape, out_shape,
        ml_drift::ElementwiseAttributes());
  }
  ctx.gpu_model_builder->AddGpuOperation(
      {lhs.id, rhs.id}, {out.id},
      std::make_unique<ml_drift::GPUOperation>(std::move(elementwise)),
      std::string(op_name));
  return CheckGpuOpOk(ctx, operation);
}

// Smallest magnitude kept in FP16 for quantized FC weight scales: 2^-13 gives
// a 2x margin above the IEEE-754 binary16 smallest normal (2^-14 = 6.1035e-5).
// Scales below this threshold are FP16 subnormals that GPUs with FP16 FTZ
// (e.g. Adreno 750 under `-cl-fast-relaxed-math`) flush to 0.0 and other GPUs
// round with reduced mantissa precision.
constexpr float kMinNormalFp16Scale = 1.220703125e-4f;

bool HasSubnormalFp16Scale(absl::Span<const float> values) {
  return absl::c_any_of(values, [](float v) {
    const float abs_v = std::fabs(v);
    return abs_v > 0.0f && abs_v < kMinNormalFp16Scale;
  });
}

struct ScaleZpInfo {
  ml_drift::GpuModelBuilder::TensorHandle scale_handle;
  std::optional<ml_drift::GpuModelBuilder::TensorHandle> zero_point_handle;
  ml_drift::OHWI scale_zp_shape;
};

// Largest power-of-two shift applied to FP16-subnormal FC scales on the
// multi-token path (see `CreatePow2RescaledFp16ScaleTensor`). Capping at 4
// (16x) keeps FP16 output headroom at least +-4094 before multiplying by
// `2^-shift`, avoiding FP16 accumulation overflow.
constexpr int kMaxFp16ScalePow2Shift = 4;

float MaxQuantizedWeightMagnitude(Type weight_type) {
  switch (weight_type) {
    case Type::kI2:
      return 2.0f;
    case Type::kI4:
      return 8.0f;
    case Type::kI8:
      return 128.0f;
    default:
      return 0.0f;
  }
}

std::string Pow2RescaledFp16ScaleKey(absl::string_view weights_name,
                                     int shift) {
  return absl::StrCat(weights_name, ":scale_p2_", shift, ":",
                      static_cast<int>(ml_drift::DataType::kFloat16));
}

struct Pow2ScaleDesc {
  int shift = 0;
  ml_drift::TensorDescriptor desc;
};

// Builds an FP16 scale descriptor holding `scale * 2^shift`, with the smallest
// `shift` that lifts every nonzero scale to at least `kMinNormalFp16Scale`.
// Returns std::nullopt when the scales need no shift, or when no shift <=
// `kMaxFp16ScalePow2Shift` keeps the largest rescaled dequantized weight
// (`max_abs * max_q * 2^shift`) <= 1.0.
std::optional<Pow2ScaleDesc> BuildPow2RescaledFp16ScaleDesc(
    const ml_drift::GpuInfo& gpu_info, absl::Span<const float> raw_scales,
    const ml_drift::OHWI& scale_zp_shape, Type weight_type) {
  const float max_q = MaxQuantizedWeightMagnitude(weight_type);
  if (raw_scales.empty() || max_q <= 0.0f) {
    return std::nullopt;
  }
  float min_abs = std::numeric_limits<float>::infinity();
  float max_abs = 0.0f;
  for (const float v : raw_scales) {
    const float abs_v = std::fabs(v);
    if (abs_v > 0.0f) {
      min_abs = std::min(min_abs, abs_v);
      max_abs = std::max(max_abs, abs_v);
    }
  }
  if (!(min_abs < kMinNormalFp16Scale)) {
    return std::nullopt;
  }
  int shift = 0;
  while (shift < kMaxFp16ScalePow2Shift &&
         std::ldexp(min_abs, shift) < kMinNormalFp16Scale) {
    ++shift;
  }
  if (std::ldexp(min_abs, shift) < kMinNormalFp16Scale ||
      std::ldexp(max_abs, shift) * max_q > 1.0f) {
    return std::nullopt;
  }
  ml_drift::Tensor<ml_drift::OHWI, ml_drift::DataType::kFloat32> scale_values;
  scale_values.shape = scale_zp_shape;
  const size_t num_scales =
      static_cast<size_t>(scale_zp_shape.DimensionsProduct());
  scale_values.data.resize(num_scales);
  for (size_t idx = 0; idx < num_scales; ++idx) {
    // A per-tensor scale is repeated for each output channel.
    const float v = raw_scales.size() == 1 ? raw_scales[0] : raw_scales[idx];
    scale_values.data[idx] = std::ldexp(v, shift);
  }
  Pow2ScaleDesc result;
  result.shift = shift;
  result.desc = ScaleOrZeroPointToTensorDesc(gpu_info, scale_values,
                                             ml_drift::DataType::kFloat16);
  result.desc
      .UpdateToSupportedStorageType(gpu_info, result.desc.GetBHWDCShape())
      .IgnoreError();
  return result;
}

absl::StatusOr<ScaleZpInfo> CreateScaleAndZeroPointToFCTensor(
    MlDriftBuildContext& ctx, const graph::Tensor& weights,
    ml_drift::DataType float_type, bool allow_f32_scale_promotion = false) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& out_info, graph::GetInfo(weights));
  if (out_info.quantization == nullptr) {
    return absl::InvalidArgumentError("Weights tensor (" + out_info.name +
                                      ")is not quantized.");
  }

  ml_drift::OHWI scale_zp_shape;
  const PerChannelAffineQuantization* pcq_ptr = nullptr;
  const BlockwiseQuantization* bwq_ptr = nullptr;
  bool is_bufferless_blockwise_stub = false;
  if (auto pcq =
          out_info.quantization->As<const PerChannelAffineQuantization>();
      pcq.ok()) {
    pcq_ptr = &(*pcq);
    int num_scales = pcq_ptr->scales.size();
    if (num_scales == 1) {
      // ML Drift's FC kernels read a single scale from a scalar argument that
      // external weights can't set, so a per-tensor scale is repeated for each
      // output channel. A single output channel would still have one scale.
      LRT_TENSOR_ASSIGN_OR_RETURN(auto ohwi, ShapeToOHWI(out_info.shape));
      if (ohwi.o == 1) {
        return absl::UnimplementedError(absl::StrCat(
            "Weights tensor (", out_info.name,
            ") has a single output channel, whose scale ML Drift can't read."));
      }
      num_scales = ohwi.o;
    }
    scale_zp_shape = ml_drift::OHWI(num_scales, 1, 1, 1);
  } else if (auto bwq =
                 out_info.quantization->As<const BlockwiseQuantization>();
             bwq.ok()) {
    bwq_ptr = &(*bwq);
    if (bwq_ptr->quantized_dimension != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Weights tensor (", out_info.name,
          ") has unsupported blockwise quantized_dimension ",
          bwq_ptr->quantized_dimension, "; expected 0."));
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(auto ohwi, ShapeToOHWI(out_info.shape));
    if (bwq_ptr->block_size <= 0 || ohwi.i % bwq_ptr->block_size != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Weights tensor (", out_info.name, ") has invalid block_size ",
          bwq_ptr->block_size, " for input dimension ", ohwi.i, "."));
    }
    if (ohwi.o == 1) {
      return absl::UnimplementedError(absl::StrCat(
          "Weights tensor (", out_info.name,
          ") has a single output channel, whose blockwise scale ML Drift "
          "can't read."));
    }
    const int num_blocks = ohwi.i / bwq_ptr->block_size;
    if (num_blocks > 1 && bwq_ptr->block_size % 4 != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Weights tensor (", out_info.name, ") has block_size ",
          bwq_ptr->block_size, " which must be a multiple of 4 when ",
          "num_blocks > 1."));
    }
    scale_zp_shape = ml_drift::OHWI(ohwi.o, 1, 1, num_blocks);
    const std::string precheck_zp_key =
        !out_info.name.empty()
            ? absl::StrCat(out_info.name, ":zp:", static_cast<int>(float_type))
            : std::string();
    if (bwq_ptr->scales.empty() && !bwq_ptr->IsMaterialized()) {
      // Unmaterialized or evicted lazy blockwise weights can reuse cached
      // descriptors directly without rematerializing host scales or payloads.
      if (!out_info.name.empty()) {
        const bool weight_is_cached =
            ctx.shared_weight_descriptors != nullptr &&
            ctx.shared_weight_descriptors->contains(out_info.name);
        const bool needs_zp =
            weight_is_cached
                ? ctx.shared_weight_descriptors->contains(precheck_zp_key)
                : (!bwq_ptr->zero_points.IsSymmetric() ||
                   bwq_ptr->MayHaveFloatZeroPoints());
        const auto try_precheck_scale = [&](ml_drift::DataType cand_type)
            -> std::optional<ScaleZpInfo> {
          const std::string cand_key = absl::StrCat(
              out_info.name, ":scale:", static_cast<int>(cand_type));
          auto scale_it = ctx.weight_name_to_handle.find(cand_key);
          auto zp_it = ctx.weight_name_to_handle.find(precheck_zp_key);
          if (scale_it != ctx.weight_name_to_handle.end() &&
              (!needs_zp || zp_it != ctx.weight_name_to_handle.end())) {
            std::optional<ml_drift::GpuModelBuilder::TensorHandle> cached_zp =
                needs_zp ? std::make_optional(zp_it->second) : std::nullopt;
            return ScaleZpInfo{scale_it->second, cached_zp, scale_zp_shape};
          }
          if (ctx.shared_weight_descriptors != nullptr) {
            auto shared_scale_it =
                ctx.shared_weight_descriptors->find(cand_key);
            auto shared_zp_it =
                ctx.shared_weight_descriptors->find(precheck_zp_key);
            if (shared_scale_it != ctx.shared_weight_descriptors->end() &&
                (!needs_zp ||
                 shared_zp_it != ctx.shared_weight_descriptors->end())) {
              auto scale_handle = ctx.gpu_model_builder->AddConstantTensor(
                  CopyDescriptorWithoutData(shared_scale_it->second));
              ctx.weight_name_to_handle.insert({cand_key, scale_handle});
              std::optional<ml_drift::GpuModelBuilder::TensorHandle> cached_zp;
              if (needs_zp) {
                cached_zp = ctx.gpu_model_builder->AddConstantTensor(
                    CopyDescriptorWithoutData(shared_zp_it->second));
                ctx.weight_name_to_handle.insert({precheck_zp_key, *cached_zp});
              }
              return ScaleZpInfo{scale_handle, cached_zp, scale_zp_shape};
            }
          }
          return std::nullopt;
        };
        if (allow_f32_scale_promotion &&
            float_type == ml_drift::DataType::kFloat16) {
          if (auto cached = try_precheck_scale(ml_drift::DataType::kFloat32);
              cached.has_value()) {
            return *cached;
          }
        }
        if (auto cached = try_precheck_scale(float_type); cached.has_value()) {
          return *cached;
        }
      }
      bwq_ptr->EnsureMaterialized();
    }
    // Bufferless blockwise stubs carry no scales; their scale / zero-point
    // descriptors come from the shared weights cache below.
    is_bufferless_blockwise_stub = out_info.buffer == nullptr &&
                                   bwq_ptr->IsMaterialized() &&
                                   bwq_ptr->scales.empty();
    const size_t num_scales =
        static_cast<size_t>(scale_zp_shape.DimensionsProduct());
    if (!is_bufferless_blockwise_stub && bwq_ptr->NumBlocks() != num_scales) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Weights tensor (", out_info.name, ") has ", bwq_ptr->NumBlocks(),
          " blockwise scales, expected ", num_scales, "."));
    }
  } else {
    return absl::InvalidArgumentError("Unsupported quantization type");
  }

  const bool is_bufferless_stub = (out_info.buffer == nullptr);
  const std::string zp_key =
      out_info.name.empty()
          ? std::string()
          : absl::StrCat(out_info.name, ":zp:", static_cast<int>(float_type));
  // When the weight's own quantization parameters are materialized (and it is
  // not a bufferless cached-weight stub whose placeholder zero points should be
  // ignored), require `:zp:` to be cached too whenever `zero_points` is
  // non-symmetric so a partial cache entry with only `:scale:` falls through
  // instead of silently dropping zero points.
  const bool is_cached_weight_stub =
      is_bufferless_stub && weights.group != nullptr &&
      weights.group->producer == nullptr && !out_info.name.empty() &&
      !ctx.external_weight_names.contains(out_info.name) &&
      ctx.shared_weight_descriptors != nullptr &&
      ctx.shared_weight_descriptors->contains(out_info.name);
  const bool requires_zp =
      !is_cached_weight_stub &&
      (pcq_ptr != nullptr
           ? !pcq_ptr->zero_points.IsSymmetric()
           : (bwq_ptr->IsMaterialized() &&
              !bwq_ptr->zero_points.IsSymmetric()));
  if (!out_info.name.empty()) {
    const auto try_find_cached = [&](ml_drift::DataType candidate_scale_type)
        -> std::optional<ScaleZpInfo> {
      const std::string candidate_scale_key = absl::StrCat(
          out_info.name, ":scale:", static_cast<int>(candidate_scale_type));
      auto scale_it = ctx.weight_name_to_handle.find(candidate_scale_key);
      if (scale_it != ctx.weight_name_to_handle.end()) {
        auto zp_it = ctx.weight_name_to_handle.find(zp_key);
        if (!requires_zp || zp_it != ctx.weight_name_to_handle.end()) {
          std::optional<ml_drift::GpuModelBuilder::TensorHandle> cached_zp =
              zp_it != ctx.weight_name_to_handle.end()
                  ? std::make_optional(zp_it->second)
                  : std::nullopt;
          return ScaleZpInfo{scale_it->second, cached_zp, scale_zp_shape};
        }
      }
      if (ctx.shared_weight_descriptors != nullptr) {
        auto shared_scale_it =
            ctx.shared_weight_descriptors->find(candidate_scale_key);
        if (shared_scale_it != ctx.shared_weight_descriptors->end()) {
          auto shared_zp_it = ctx.shared_weight_descriptors->find(zp_key);
          if (!requires_zp ||
              shared_zp_it != ctx.shared_weight_descriptors->end()) {
            auto scale_handle = ctx.gpu_model_builder->AddConstantTensor(
                CopyDescriptorWithoutData(shared_scale_it->second));
            ctx.weight_name_to_handle.insert(
                {candidate_scale_key, scale_handle});
            std::optional<ml_drift::GpuModelBuilder::TensorHandle>
                zero_point_handle;
            if (shared_zp_it != ctx.shared_weight_descriptors->end()) {
              zero_point_handle = ctx.gpu_model_builder->AddConstantTensor(
                  CopyDescriptorWithoutData(shared_zp_it->second));
              ctx.weight_name_to_handle.insert({zp_key, *zero_point_handle});
            }
            return ScaleZpInfo{scale_handle, zero_point_handle, scale_zp_shape};
          }
        }
      }
      return std::nullopt;
    };
    // Probe for a previously promoted FP32 scale descriptor first so warm-cache
    // bufferless stubs (both per-channel stubs carrying dummy `1.0f` scales and
    // blockwise stubs carrying empty scales) resolve the cached FP32 scale
    // before falling back to `float_type`.
    if (allow_f32_scale_promotion &&
        float_type == ml_drift::DataType::kFloat16) {
      if (auto cached = try_find_cached(ml_drift::DataType::kFloat32);
          cached.has_value()) {
        return *cached;
      }
    }
    if (auto cached = try_find_cached(float_type); cached.has_value()) {
      return *cached;
    }
  }
  if (is_bufferless_blockwise_stub) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Bufferless blockwise weight stub '", out_info.name,
        "' is missing cached scale/zero-point descriptors in shared weights"));
  }

  if (bwq_ptr != nullptr) {
    bwq_ptr->EnsureMaterialized();
    if (bwq_ptr->scales.size() !=
        static_cast<size_t>(scale_zp_shape.DimensionsProduct())) {
      return absl::InvalidArgumentError(
          absl::StrCat("Weights tensor (", out_info.name, ") has ",
                       bwq_ptr->scales.size(), " blockwise scales, expected ",
                       scale_zp_shape.DimensionsProduct(), "."));
    }
  }
  const std::vector<float>& raw_scales =
      pcq_ptr != nullptr ? pcq_ptr->scales : bwq_ptr->scales;
  const ZeroPoints& zero_points =
      pcq_ptr != nullptr ? pcq_ptr->zero_points : bwq_ptr->zero_points;
  const size_t expected_zp_count =
      (pcq_ptr != nullptr && raw_scales.size() == 1)
          ? static_cast<size_t>(scale_zp_shape.o)
          : raw_scales.size();
  LRT_TENSOR_RETURN_IF_ERROR(
      zero_points.Validate<float>(expected_zp_count),
      _ << "Invalid zero points for weights tensor (" << out_info.name << ")");
  const bool has_non_zero_zp = !zero_points.IsSymmetric();
  const bool promote_scale_to_f32 =
      allow_f32_scale_promotion && float_type == ml_drift::DataType::kFloat16 &&
      !is_bufferless_stub && HasSubnormalFp16Scale(raw_scales);
  const ml_drift::DataType scale_float_type =
      promote_scale_to_f32 ? ml_drift::DataType::kFloat32 : float_type;
  const std::string scale_key =
      out_info.name.empty()
          ? std::string()
          : absl::StrCat(out_info.name,
                         ":scale:", static_cast<int>(scale_float_type));

  ml_drift::Tensor<ml_drift::OHWI, ml_drift::DataType::kFloat32> scale_values;
  scale_values.shape = scale_zp_shape;
  scale_values.data = raw_scales;
  if (pcq_ptr != nullptr && scale_values.data.size() == 1) {
    // A per-tensor scale is repeated for each output channel, see above.
    scale_values.data.assign(scale_zp_shape.o, scale_values.data[0]);
  }

  auto scale_desc = ScaleOrZeroPointToTensorDesc(
      ctx.gpu_model_builder->gpu_info(), scale_values, scale_float_type);
  scale_desc
      .UpdateToSupportedStorageType(ctx.gpu_model_builder->gpu_info(),
                                    scale_desc.GetBHWDCShape())
      .IgnoreError();
  ml_drift::GpuModelBuilder::TensorHandle scale_handle;
  std::optional<ml_drift::GpuModelBuilder::TensorHandle> zero_point_handle;
  if (!out_info.name.empty() && ctx.shared_weight_descriptors != nullptr) {
    auto [shared_scale_it, _] = ctx.shared_weight_descriptors->try_emplace(
        scale_key, std::move(scale_desc));
    scale_handle = ctx.gpu_model_builder->AddConstantTensor(
        CopyDescriptorWithoutData(shared_scale_it->second));
  } else {
    scale_handle =
        ctx.gpu_model_builder->AddConstantTensor(std::move(scale_desc));
  }
  if (!out_info.name.empty()) {
    ctx.weight_name_to_handle.insert({scale_key, scale_handle});
  }
  if (promote_scale_to_f32 && !out_info.name.empty() &&
      ctx.shared_weight_descriptors != nullptr) {
    // Publish the power-of-two rescaled FP16 scale while the scales are still
    // available: the runners build the decode signature first and may release
    // the weights' host data before the multi-token signatures are lowered.
    if (std::optional<Pow2ScaleDesc> pow2 = BuildPow2RescaledFp16ScaleDesc(
            ctx.gpu_model_builder->gpu_info(), scale_values.data,
            scale_zp_shape, out_info.type);
        pow2.has_value()) {
      ctx.shared_weight_descriptors->try_emplace(
          Pow2RescaledFp16ScaleKey(out_info.name, pow2->shift),
          std::move(pow2->desc));
    }
  }

  if (has_non_zero_zp) {
    ml_drift::Tensor<ml_drift::OHWI, ml_drift::DataType::kFloat32> zp_values;
    zp_values.shape = scale_zp_shape;
    LRT_TENSOR_ASSIGN_OR_RETURN(
        zp_values.data, zero_points.CopyAs<float>(scale_values.data.size()));
    auto zero_point_desc = ScaleOrZeroPointToTensorDesc(
        ctx.gpu_model_builder->gpu_info(), zp_values, float_type);
    zero_point_desc
        .UpdateToSupportedStorageType(ctx.gpu_model_builder->gpu_info(),
                                      zero_point_desc.GetBHWDCShape())
        .IgnoreError();
    if (!out_info.name.empty() && ctx.shared_weight_descriptors != nullptr) {
      auto [shared_zp_it, _] = ctx.shared_weight_descriptors->try_emplace(
          zp_key, std::move(zero_point_desc));
      zero_point_handle = ctx.gpu_model_builder->AddConstantTensor(
          CopyDescriptorWithoutData(shared_zp_it->second));
    } else {
      zero_point_handle =
          ctx.gpu_model_builder->AddConstantTensor(std::move(zero_point_desc));
    }
    if (!out_info.name.empty()) {
      ctx.weight_name_to_handle.insert({zp_key, *zero_point_handle});
    }
  }
  return ScaleZpInfo{scale_handle, zero_point_handle, scale_zp_shape};
}

struct Pow2ScaleInfo {
  ml_drift::GpuModelBuilder::TensorHandle scale_handle;
  int shift = 0;
};

// For FP16-precision FullyConnected layers whose quantized scales fall in the
// FP16 subnormal range (`< 6.1e-5`), the default path promotes the scale tensor
// to `kFloat32` to avoid flush-to-zero / precision loss. However, ML Drift's
// fast FP16 tiled/convolution GEMM kernels (`AddQuantizedFullyConnected`)
// require FP16 scales; keeping `kFloat32` scales therefore forces those layers
// onto our decode-oriented `HoistedQuantizedFullyConnected` GEMV kernel (~5x
// slower at 1024-token prefill on Adreno 750).
//
// This helper instead returns an FP16 scale tensor holding `scale * 2^shift`
// shifted into the normal FP16 range (see `BuildPow2RescaledFp16ScaleDesc`), so
// multi-token prefills can use `AddQuantizedFullyConnected`'s fast FP16
// tiled/conv kernels while the caller multiplies the FC output by `2^-shift`.
// Both power-of-two products only adjust the binary exponent and are exact.
// Returns std::nullopt when no rescaled descriptor is cached (e.g. because the
// scales can't be rescaled) and the weights have no data to build one from.
std::optional<Pow2ScaleInfo> CreatePow2RescaledFp16ScaleTensor(
    MlDriftBuildContext& ctx, const graph::Tensor& weights,
    const ml_drift::OHWI& scale_zp_shape) {
  absl::StatusOr<const graph::TensorInformation&> info =
      graph::GetInfo(weights);
  if (!info.ok()) {
    return std::nullopt;
  }
  if (info->name.empty() || info->quantization == nullptr) {
    return std::nullopt;
  }
  for (int shift = 1; shift <= kMaxFp16ScalePow2Shift; ++shift) {
    const std::string key = Pow2RescaledFp16ScaleKey(info->name, shift);
    if (auto it = ctx.weight_name_to_handle.find(key);
        it != ctx.weight_name_to_handle.end()) {
      return Pow2ScaleInfo{it->second, shift};
    }
    if (ctx.shared_weight_descriptors != nullptr) {
      if (auto it = ctx.shared_weight_descriptors->find(key);
          it != ctx.shared_weight_descriptors->end()) {
        auto handle = ctx.gpu_model_builder->AddConstantTensor(
            CopyDescriptorWithoutData(it->second));
        ctx.weight_name_to_handle.insert({key, handle});
        return Pow2ScaleInfo{handle, shift};
      }
    }
  }
  if (info->buffer == nullptr) {
    return std::nullopt;
  }
  absl::Span<const float> raw_scales;
  if (auto pcq = info->quantization->As<const PerChannelAffineQuantization>();
      pcq.ok()) {
    raw_scales = pcq->scales;
  } else if (auto bwq = info->quantization->As<const BlockwiseQuantization>();
             bwq.ok()) {
    raw_scales = bwq->scales;
  }
  std::optional<Pow2ScaleDesc> pow2 =
      BuildPow2RescaledFp16ScaleDesc(ctx.gpu_model_builder->gpu_info(),
                                     raw_scales, scale_zp_shape, info->type);
  if (!pow2.has_value()) {
    return std::nullopt;
  }
  const std::string key = Pow2RescaledFp16ScaleKey(info->name, pow2->shift);
  ml_drift::GpuModelBuilder::TensorHandle scale_handle;
  if (ctx.shared_weight_descriptors != nullptr) {
    auto [shared_it, _] =
        ctx.shared_weight_descriptors->try_emplace(key, std::move(pow2->desc));
    scale_handle = ctx.gpu_model_builder->AddConstantTensor(
        CopyDescriptorWithoutData(shared_it->second));
  } else {
    scale_handle =
        ctx.gpu_model_builder->AddConstantTensor(std::move(pow2->desc));
  }
  ctx.weight_name_to_handle.insert({key, scale_handle});
  return Pow2ScaleInfo{scale_handle, pow2->shift};
}

// Maximum output channel width (`weights.shape.o`) for forcing single-dispatch
// inline-quantized `ConvWaveMatrixApple` on Apple Metal 4 (`kApple10+`) during
// multi-token prefill, avoiding a separate `WeightsConversion` dispatch and
// temporary dequantized weight buffer on narrow dense projections (e.g. GDN
// `ba` N=64, router N=256, HC N=260, shared expert N=512). Controlled via
// `LRT_APPLE_INLINE_MPP_MAX_N` (`0` disables; default `512`).
int AppleInlineMppMaxN() {
  if (const char* env = std::getenv("LRT_APPLE_INLINE_MPP_MAX_N");
      env != nullptr && env[0] != '\0') {
    int parsed = 0;
    if (absl::SimpleAtoi(env, &parsed)) {
      return std::max(0, parsed);
    }
  }
  return 512;
}

// Converts `GpuModelBuilder::Weights` into `ml_drift::ExternalWeights` for
// direct `ConvWaveMatrixApple` eligibility checks and creation.
ml_drift::ExternalWeights ToMlDriftExternalWeights(
    const ml_drift::GpuModelBuilder::Weights& weights) {
  ml_drift::ExternalWeights ext;
  ext.desc = weights.desc;
  ext.shape = weights.shape;
  ext.scale_zp_shape = weights.scale_zp_shape;
  if (weights.scale.has_value()) {
    ext.scale = &weights.scale->tensor_desc;
  }
  if (weights.zero_point.has_value()) {
    ext.zero_point = &weights.zero_point->tensor_desc;
  }
  return ext;
}

// Emits a single-dispatch FP16 `ConvWaveMatrixApple` with built-in threadgroup
// weight dequantization on Apple Metal 4 (`kApple10+`) for narrow quantized
// prefill projections (`weights.shape.o <= AppleInlineMppMaxN()`), bypassing
// `GpuModelBuilder`'s `conversion_cost > 20` cutoff (which otherwise emits an
// extra `WeightsConversion` dispatch + FP16 weight buffer at `M >= 1024`).
std::optional<ml_drift::GpuModelBuilder::TensorHandle>
TryAddAppleInlineQuantizedMppFullyConnected(
    MlDriftBuildContext& ctx,
    const ml_drift::GpuModelBuilder::TensorHandle& input,
    const ml_drift::GpuModelBuilder::Weights& external_weights,
    const ml_drift::GpuModelBuilder::TensorHandle* bias_ptr,
    bool scale_is_f32_in_f16) {
  const int max_n = AppleInlineMppMaxN();
  if (max_n <= 0 || scale_is_f32_in_f16 ||
      !external_weights.scale.has_value() ||
      external_weights.weights.tensor_desc.GetStorageType() !=
          ml_drift::TensorStorageType::kBuffer ||
      external_weights.shape.o <= 0 || external_weights.shape.o > max_n) {
    return std::nullopt;
  }
  const ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  if (!gpu_info.IsApple() || !gpu_info.IsApiMetal() ||
      gpu_info.metal_info.is_simulator) {
    return std::nullopt;
  }
  const ml_drift::BHWC src_shape = input.tensor_desc.GetBHWCShape();
  ml_drift::BHWC dst_shape = src_shape;
  dst_shape.c = external_weights.shape.o;
  const ml_drift::CalculationsPrecision conv_precision =
      ctx.gpu_model_builder->GetConvPrecision(input.tensor_desc.GetDataType());
  if (ml_drift::IsFullyConnectedRecommended(
          gpu_info, conv_precision, external_weights.shape, dst_shape)) {
    return std::nullopt;
  }
  const ml_drift::ExternalWeights ext_w =
      ToMlDriftExternalWeights(external_weights);
  const ml_drift::Layout dst_layout =
      dst_shape.b == 1 ? ml_drift::Layout::kHWC : ml_drift::Layout::kBHWC;
  const ml_drift::TensorDescriptor dst_probe(
      input.tensor_desc.GetDataType(), ctx.gpu_model_builder->default_storage(),
      dst_layout);
  if (!ml_drift::SupportsConvWaveMatrixApple(
          gpu_info, input.tensor_desc, dst_probe, conv_precision, ext_w)) {
    return std::nullopt;
  }
  const ml_drift::GpuModelBuilder::TensorHandle dst =
      ctx.gpu_model_builder->AddTensor(dst_shape,
                                       input.tensor_desc.GetDataType());
  const ml_drift::TensorDescriptor* bias_td =
      bias_ptr != nullptr ? &bias_ptr->tensor_desc : nullptr;
  auto conv_op = ml_drift::CreateConvWaveMatrixAppleExternalWeights(
      gpu_info, input.tensor_desc, dst.tensor_desc, ext_w, bias_td,
      /*src_exp=*/nullptr,
      /*different_weights_for_height=*/external_weights.shape.h != 1,
      /*runtime_check=*/{}, &dst_shape);
  const uint64_t flops = static_cast<uint64_t>(dst_shape.b) * dst_shape.h *
                         dst_shape.w * external_weights.shape.o *
                         external_weights.shape.i * 2ULL /
                         std::max(1, external_weights.shape.h);
  conv_op.flops_ = flops;
  std::vector<ml_drift::GpuModelBuilder::TensorHandle> srcs = {
      input, external_weights.weights, *external_weights.scale};
  if (external_weights.zero_point.has_value()) {
    srcs.push_back(*external_weights.zero_point);
  }
  if (bias_ptr != nullptr) {
    srcs.push_back(*bias_ptr);
  }
  ctx.gpu_model_builder->AddGpuOperation(
      srcs, dst,
      std::make_unique<ml_drift::ConvWaveMatrixApple>(std::move(conv_op)),
      "convolution_wave_matrix_apple_inline");
  return dst;
}

// Emits a single-dispatch INT8 `ConvWaveMatrixApple` (with inline threadgroup
// weight unpacking and linked output dequantization) on Apple Metal 4
// (`kApple10+`) for narrow per-channel quantized projections when dynamically
// INT8-quantized activations are active, avoiding a separate
// `WeightsConversion` dispatch at `M >= 256`.
std::optional<ml_drift::GpuModelBuilder::TensorHandle>
TryAddAppleInlineInt8MppFullyConnected(
    MlDriftBuildContext& ctx,
    const ml_drift::GpuModelBuilder::TensorHandle& input,
    const ml_drift::GpuModelBuilder::Weights& external_weights,
    const ml_drift::GpuModelBuilder::TensorHandle* bias_ptr) {
  const int max_n = AppleInlineMppMaxN();
  if (max_n <= 0 || external_weights.shape.h != 1 ||
      ctx.hints.Check(ml_drift::ModelHints::kDisallow8bitConvs) ||
      external_weights.scale_zp_shape.i != 1 ||
      !external_weights.scale.has_value() ||
      !external_weights.sum_i.has_value() ||
      external_weights.weights.tensor_desc.GetStorageType() !=
          ml_drift::TensorStorageType::kBuffer ||
      external_weights.shape.o <= 0 || external_weights.shape.o > max_n) {
    return std::nullopt;
  }
  const ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  if (!gpu_info.IsApple() || !gpu_info.IsApiMetal() ||
      gpu_info.metal_info.is_simulator ||
      !ml_drift::SupportsConvWaveMatrixAppleInt8(gpu_info)) {
    return std::nullopt;
  }
  const ml_drift::BHWC src_shape = input.tensor_desc.GetBHWCShape();
  const ml_drift::BHWC dst_shape(src_shape.b, src_shape.h, src_shape.w,
                                 external_weights.shape.o);
  ml_drift::TensorDescriptor src_q_probe = input.tensor_desc;
  src_q_probe.SetDataType(ml_drift::DataType::kInt8);
  const ml_drift::Layout dst_layout =
      dst_shape.b == 1 ? ml_drift::Layout::kHWC : ml_drift::Layout::kBHWC;
  const ml_drift::TensorDescriptor interm_dst_probe(
      ml_drift::DataType::kInt32, ctx.gpu_model_builder->default_storage(),
      dst_layout);
  const ml_drift::ExternalWeights ext_w =
      ToMlDriftExternalWeights(external_weights);
  if (!ml_drift::SupportsConvWaveMatrixAppleInt8(gpu_info, src_q_probe,
                                                 interm_dst_probe, ext_w)) {
    return std::nullopt;
  }
  const bool calculate_sum = external_weights.zero_point.has_value();
  std::vector<ml_drift::GpuModelBuilder::TensorHandle> quant_outs =
      ctx.gpu_model_builder->Quantize(input, ml_drift::PackedType::kInt8C4,
                                      calculate_sum);
  const ml_drift::GpuModelBuilder::TensorHandle& src_quantized = quant_outs[0];
  const ml_drift::GpuModelBuilder::TensorHandle& src_params = quant_outs[1];

  ml_drift::GpuModelBuilder::TensorHandle dst =
      ctx.gpu_model_builder->AddTensor(dst_shape,
                                       input.tensor_desc.GetDataType());
  ml_drift::TensorDescriptor interm_dst(ml_drift::DataType::kInt32,
                                        dst.tensor_desc.GetStorageType(),
                                        dst.tensor_desc.GetLayout());
  interm_dst.SetBHWCShape(dst_shape);

  auto conv_int8 = ml_drift::CreateConvWaveMatrixAppleInt8(
      gpu_info, src_quantized.tensor_desc, interm_dst, ext_w);
  const ml_drift::TensorDescriptor* zero_point_td =
      external_weights.zero_point.has_value()
          ? &external_weights.zero_point->tensor_desc
          : nullptr;
  auto dequant_op = ml_drift::CreateDequantization(
      external_weights.shape, gpu_info, interm_dst, dst.tensor_desc,
      src_params.tensor_desc, external_weights.sum_i->tensor_desc,
      external_weights.scale->tensor_desc, zero_point_td);
  ABSL_CHECK_OK(conv_int8.AddOperation(gpu_info, &dequant_op));
  const uint64_t flops = static_cast<uint64_t>(dst_shape.b) * dst_shape.h *
                         dst_shape.w * external_weights.shape.o *
                         external_weights.shape.i * 2ULL /
                         std::max(1, external_weights.shape.h);
  conv_int8.flops_ += flops;

  std::vector<ml_drift::GpuModelBuilder::TensorHandle> srcs = {
      src_quantized, external_weights.weights, src_params,
      *external_weights.sum_i, *external_weights.scale};
  if (external_weights.zero_point.has_value()) {
    srcs.push_back(*external_weights.zero_point);
  }
  ctx.gpu_model_builder->AddGpuOperation(
      srcs, dst,
      std::make_unique<ml_drift::ConvWaveMatrixApple>(std::move(conv_int8)),
      absl::StrCat(
          "convolution_int8_wave_matrix_apple_inline -> dequantize_to_",
          ml_drift::ToString(dst.tensor_desc.GetDataType())));
  if (bias_ptr != nullptr) {
    dst = ctx.gpu_model_builder->Add(dst, *bias_ptr);
  }
  return dst;
}

// Emits a quantized FullyConnected layer that runs on FP16-dequantized weights
// (not on INT8-quantized activations). On Apple Metal, `b == h == 1` inputs
// with `w` in `[1..5]` (including FP32-promoted scales) are lowered first via
// `TryAddMetalDecodeQuantizedFullyConnected`. Remaining multi-token inputs with
// FP32-promoted (FP16-subnormal) scales run through
// `AddQuantizedFullyConnected`'s FullyConnected / tiled / convolution kernels
// on power-of-two rescaled FP16 scales, and single-token decode falls back to
// `HoistedQuantizedFullyConnected`.
ml_drift::GpuModelBuilder::TensorHandle AddDequantizedQuantizedFullyConnected(
    MlDriftBuildContext& ctx, const graph::Tensor& weights_tensor,
    const ml_drift::GpuModelBuilder::TensorHandle& input,
    const ml_drift::GpuModelBuilder::TensorHandle& weights,
    const ml_drift::WeightsDescription& weights_desc,
    const ml_drift::OHWI& weights_ohwi, const ml_drift::OHWI& scale_zp_shape,
    const ml_drift::GpuModelBuilder::TensorHandle& scale_handle,
    const std::optional<ml_drift::GpuModelBuilder::TensorHandle>&
        zero_point_handle,
    const ml_drift::GpuModelBuilder::TensorHandle* bias_ptr,
    ml_drift::DataType float_type, int total_spatial,
    absl::string_view op_name) {
  const ml_drift::GpuModelBuilder::TensorHandle* zp_ptr =
      zero_point_handle.has_value() ? &(*zero_point_handle) : nullptr;
  const bool scale_is_f32_in_f16 =
      float_type == ml_drift::DataType::kFloat16 &&
      scale_handle.tensor_desc.GetDataType() == ml_drift::DataType::kFloat32;
  const ml_drift::GpuModelBuilder::Weights external_weights =
      CreateExternalWeights(weights, weights_desc, weights_ohwi, scale_zp_shape,
                            &scale_handle, zp_ptr);
  if (auto metal_out = TryAddMetalDecodeQuantizedFullyConnected(
          ctx.gpu_model_builder, input, external_weights, bias_ptr, op_name);
      metal_out.has_value()) {
    return *metal_out;
  }
  if (scale_is_f32_in_f16 && total_spatial > 1 && bias_ptr == nullptr) {
    if (std::optional<Pow2ScaleInfo> pow2 = CreatePow2RescaledFp16ScaleTensor(
            ctx, weights_tensor, scale_zp_shape);
        pow2.has_value()) {
      const ml_drift::GpuModelBuilder::Weights rescaled_weights =
          CreateExternalWeights(weights, weights_desc, weights_ohwi,
                                scale_zp_shape, &pow2->scale_handle, zp_ptr);
      ml_drift::GpuModelBuilder::TensorHandle out;
      if (auto apple_inline = TryAddAppleInlineQuantizedMppFullyConnected(
              ctx, input, rescaled_weights, /*bias_ptr=*/nullptr,
              /*scale_is_f32_in_f16=*/false);
          apple_inline.has_value()) {
        out = *apple_inline;
      } else if (auto prefill_tiled = TryAddPrefillTiledQuantizedFullyConnected(
                     ctx.gpu_model_builder, input, rescaled_weights,
                     /*biases=*/nullptr, op_name);
                 prefill_tiled.has_value()) {
        out = *prefill_tiled;
      } else {
        out = litert::ml_drift::AddQuantizedFullyConnected(
            ctx.gpu_model_builder, input, rescaled_weights,
            /*biases=*/nullptr, op_name);
      }
      return ctx.gpu_model_builder->Multiplication(
          out, std::ldexp(1.0f, -pow2->shift));
    }
  }
  if (auto apple_inline = TryAddAppleInlineQuantizedMppFullyConnected(
          ctx, input, external_weights, bias_ptr, scale_is_f32_in_f16);
      apple_inline.has_value()) {
    return *apple_inline;
  }
  if (auto prefill_tiled = TryAddPrefillTiledQuantizedFullyConnected(
          ctx.gpu_model_builder, input, external_weights, bias_ptr, op_name);
      prefill_tiled.has_value()) {
    return *prefill_tiled;
  }
  if (auto hoisted = TryAddHoistedQuantizedFullyConnected(
          ctx.gpu_model_builder, input, external_weights, bias_ptr, op_name,
          scale_is_f32_in_f16);
      hoisted.has_value()) {
    return *hoisted;
  }
  return litert::ml_drift::AddQuantizedFullyConnected(
      ctx.gpu_model_builder, input, external_weights, bias_ptr, op_name);
}

// Token count from which per-channel quantized FullyConnected layers with
// `sum_i` execute with dynamically INT8-quantized activations. On Apple Metal 4
// (`kApple10+`, MSL >= 4.0) with `Type::kI4` weights and `src_slices % 8 == 0`,
// `CreateConvAppleMPPInt8` reads packed `kUint4` directly without runtime
// `WeightsConversion`, making INT8 MPP profitable from 64 tokens (`pp64`);
// other paths materialize an INT8 weight buffer per call and cross over at 128
// tokens, except Intel GPUs where dynamic INT8 `WeightsConversion` adds large
// cold OpenCL compile overhead while FP16 `fc1x1_*` stays faster through 1024
// tokens (`LRT_INT8_CONV_MIN_TOKENS` overrides for benchmarking).
int Int8ActivationFcMinTokens(const ml_drift::GpuInfo& gpu_info,
                              const ml_drift::BHWC& src_shape,
                              Type weights_type) {
  if (const char* env = std::getenv("LRT_INT8_CONV_MIN_TOKENS");
      env != nullptr) {
    int parsed = 0;
    if (absl::SimpleAtoi(env, &parsed) && parsed > 0) {
      return parsed;
    }
  }
  const int src_slices = ml_drift::DivideRoundUp(src_shape.c, 4);
  if (weights_type == Type::kI4 && (src_slices % 8 == 0) &&
      gpu_info.IsApiMetal() && gpu_info.IsApple() &&
      gpu_info.apple_info.gpu_family >= ml_drift::AppleInfo::Family::kApple10 &&
      gpu_info.metal_info.IsMslVersionEqualOrHigher(4, 0)) {
    return 64;
  }
  if (gpu_info.IsIntel()) {
    return 2048;
  }
  return 128;
}

// The additive float zero points `-scale * zero_point` (per output channel) of
// per-channel quantized FullyConnected `weights`, as ML Drift's INT8
// convolution dequantization takes them.
absl::StatusOr<ml_drift::GpuModelBuilder::TensorHandle>
CreateAdditiveZeroPointTensor(MlDriftBuildContext& ctx,
                              const graph::Tensor& weights,
                              ml_drift::DataType float_type,
                              const ml_drift::OHWI& scale_zp_shape) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& info, graph::GetInfo(weights));
  if (info.quantization == nullptr) {
    return absl::InvalidArgumentError("Weights tensor is not quantized.");
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const PerChannelAffineQuantization& pcq,
      info.quantization->As<const PerChannelAffineQuantization>());
  const auto try_find_cached = [&](ml_drift::DataType candidate_type)
      -> std::optional<ml_drift::GpuModelBuilder::TensorHandle> {
    if (info.name.empty()) return std::nullopt;
    const std::string candidate_key =
        absl::StrCat(info.name, ":zp_add:", static_cast<int>(candidate_type));
    if (auto it = ctx.weight_name_to_handle.find(candidate_key);
        it != ctx.weight_name_to_handle.end()) {
      return it->second;
    }
    if (ctx.shared_weight_descriptors != nullptr) {
      if (auto it = ctx.shared_weight_descriptors->find(candidate_key);
          it != ctx.shared_weight_descriptors->end()) {
        auto handle = ctx.gpu_model_builder->AddConstantTensor(
            CopyDescriptorWithoutData(it->second));
        ctx.weight_name_to_handle.insert({candidate_key, handle});
        return handle;
      }
    }
    return std::nullopt;
  };
  if (float_type == ml_drift::DataType::kFloat16) {
    if (auto cached = try_find_cached(ml_drift::DataType::kFloat32);
        cached.has_value()) {
      return *cached;
    }
  }
  if (auto cached = try_find_cached(float_type); cached.has_value()) {
    return *cached;
  }
  if (info.buffer == nullptr) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Bufferless weight stub '", info.name,
        "' is missing a cached additive zero-point descriptor."));
  }
  ml_drift::Tensor<ml_drift::OHWI, ml_drift::DataType::kFloat32> values;
  values.shape = scale_zp_shape;
  LRT_TENSOR_ASSIGN_OR_RETURN(values.data,
                              AdditiveZeroPoints(pcq, scale_zp_shape.o));
  const ml_drift::DataType zp_add_type =
      (float_type == ml_drift::DataType::kFloat16 &&
       HasSubnormalFp16Scale(values.data))
          ? ml_drift::DataType::kFloat32
          : float_type;
  const std::string key =
      info.name.empty()
          ? std::string()
          : absl::StrCat(info.name, ":zp_add:", static_cast<int>(zp_add_type));
  auto desc = ScaleOrZeroPointToTensorDesc(ctx.gpu_model_builder->gpu_info(),
                                           values, zp_add_type);
  ml_drift::GpuModelBuilder::TensorHandle handle;
  if (!key.empty() && ctx.shared_weight_descriptors != nullptr) {
    auto [it, _] =
        ctx.shared_weight_descriptors->try_emplace(key, std::move(desc));
    handle = ctx.gpu_model_builder->AddConstantTensor(
        CopyDescriptorWithoutData(it->second));
  } else {
    handle = ctx.gpu_model_builder->AddConstantTensor(std::move(desc));
  }
  if (!key.empty()) ctx.weight_name_to_handle.insert({key, handle});
  return handle;
}

// Returns an error if `tensor` is a quantized constant, e.g. quantized weights,
// or has a sub-byte type. Lowerings that don't dequantize their inputs upload
// the integers of quantized constants as their values, and the generic ML
// Drift kernels can't read sub-byte types.
absl::Status CheckIsNotQuantizedConstant(const graph::Tensor& tensor,
                                         absl::string_view op_name) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& info, graph::GetInfo(tensor));
  const bool sub_byte = BitSize(info.type) < 8;
  const bool quantized_constant =
      info.buffer != nullptr && info.quantization != nullptr;
  if (quantized_constant || sub_byte) {
    return absl::UnimplementedError(absl::StrCat(
        op_name,
        " doesn't support quantized constant or sub-byte inputs in ML Drift."));
  }
  return absl::OkStatus();
}

}  // namespace

bool ShouldLowerFcAsConstConv(const graph::Operation& op,
                              const MlDriftBuildContext& ctx,
                              const ml_drift::BHWC& input_shape,
                              ml_drift::DataType input_float_type) {
  if (op.inputs.size() < 2 || ctx.gpu_model_builder == nullptr) return false;
  // Never duplicate weights that are already mapped to a GPU handle (e.g.
  // mixed-consumer or pre-packed weights) or cached in `SharedWeightsCache`.
  if (ctx.graph_tensor_to_handle.contains(op.inputs[1])) return false;
  const auto is_const_host_fp32 = [&](const graph::Tensor& tensor,
                                      const graph::TensorInformation& info) {
    return info.type == Type::kFP32 && info.buffer != nullptr &&
           !IsMlDriftBuffer(*info.buffer) &&
           (tensor.group == nullptr || tensor.group->producer == nullptr) &&
           !ctx.external_weight_names.contains(info.name);
  };
  auto weights_info = graph::GetInfo(op.inputs[1]);
  if (!weights_info.ok() || !is_const_host_fp32(op.inputs[1], *weights_info) ||
      weights_info->shape.size() != 2) {
    return false;
  }
  if (ctx.shared_weight_descriptors != nullptr && !weights_info->name.empty() &&
      ctx.shared_weight_descriptors->contains(weights_info->name)) {
    return false;
  }
  const int o = weights_info->shape[0];
  const int i = weights_info->shape[1];
  if (o <= 0 || i <= 0 || input_shape.c != i) return false;
  if (op.inputs.size() >= 3) {
    auto bias_info = graph::GetInfo(op.inputs[2]);
    if (!bias_info.ok() || !is_const_host_fp32(op.inputs[2], *bias_info) ||
        bias_info->shape.size() != 1 || bias_info->shape[0] != o) {
      return false;
    }
  }
  const ml_drift::OHWI weights_ohwi(o, 1, 1, i);
  ml_drift::BHWC dst_shape = input_shape;
  dst_shape.c = o;
  return !ml_drift::IsFullyConnectedRecommended(
      ctx.gpu_model_builder->gpu_info(),
      ctx.gpu_model_builder->GetConvPrecision(input_float_type), weights_ohwi,
      dst_shape);
}

namespace graph {

absl::Status OpMixin<AbsOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kAbs,
                                  "abs");
}

absl::Status OpMixin<ReluOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  auto out = ctx.gpu_model_builder->ReLU(input, ml_drift::ReLUAttributes());
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<Relu6Operation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  ml_drift::ReLUAttributes attr;
  attr.activation_max = 6.0f;
  auto out = ctx.gpu_model_builder->ReLU(input, attr);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<LeakyReluOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(const LeakyReluOperation& data,
                              op.As<LeakyReluOperation>());
  ml_drift::ReLUAttributes attr;
  attr.alpha = data.alpha;
  auto out = ctx.gpu_model_builder->ReLU(input, attr);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<ClampOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const ClampOperation& data,
                              op.As<ClampOperation>());
  // ML Drift's ReLU is a linkable elementwise `clamp(x, min, max)`, treating
  // `activation_max <= 0` as unset (`max(x, min)`). Avoid forwarding infinite
  // uniforms because Metal / fused OpenCL shaders compile with fast-math.
  if (!std::isfinite(data.min)) {
    return absl::UnimplementedError(
        absl::StrCat("Clamp with non-finite min isn't supported in ML Drift, "
                     "got [",
                     data.min, ", ", data.max, "]."));
  }
  const bool unbounded_max = std::isinf(data.max) && data.max > 0.0f;
  if (!unbounded_max && (!std::isfinite(data.max) || !(data.max > 0.0f))) {
    return absl::UnimplementedError(
        absl::StrCat("Clamp with max <= 0 isn't supported in ML Drift, got [",
                     data.min, ", ", data.max, "]."));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  ml_drift::ReLUAttributes attr;
  attr.activation_min = data.min;
  attr.activation_max = unbounded_max ? 0.0f : data.max;
  attr.alpha = 0.0f;
  auto out = ctx.gpu_model_builder->ReLU(input, attr);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<EluOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kElu,
                                  "elu");
}

absl::Status OpMixin<HardSwishOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kHardSwish,
                                  "hardswish");
}

absl::Status OpMixin<PReluOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& alpha_info,
                              graph::GetInfo(op.inputs[1]));
  if (alpha_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        "PRelu alpha must be a constant tensor in ML Drift.");
  }

  ml_drift::PReLUAttributes attr;
  auto alpha_data = alpha_info.buffer->Lock().As<const float>();

  if (alpha_info.shape.size() <= 1) {
    ml_drift::Tensor<ml_drift::Linear, ml_drift::DataType::kFloat32>
        alpha_tensor;
    alpha_tensor.shape =
        ml_drift::Linear(alpha_info.shape.empty() ? 1 : alpha_info.shape[0]);
    alpha_tensor.data.assign(alpha_data.begin(), alpha_data.end());
    attr.alpha = alpha_tensor;
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(auto bhwc_shape,
                                ShapeToBHWC(alpha_info.shape, 1));
    ml_drift::Tensor<ml_drift::HWC, ml_drift::DataType::kFloat32> alpha_tensor;
    alpha_tensor.shape =
        ml_drift::HWC(bhwc_shape.h, bhwc_shape.w, bhwc_shape.c);
    alpha_tensor.data.assign(alpha_data.begin(), alpha_data.end());
    attr.alpha = alpha_tensor;
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));
  auto gpu_info = ctx.gpu_model_builder->gpu_info();
  ml_drift::OperationDef op_def = {.src_tensors = {input.tensor_desc},
                                   .dst_tensors = {out.tensor_desc}};
  auto prelu_op = ml_drift::CreatePReLU(gpu_info, op_def, attr);
  ctx.gpu_model_builder->AddGpuOperation(
      {input.id}, {out.id},
      std::make_unique<ml_drift::GPUOperation>(std::move(prelu_op)), "prelu");
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<L2NormalizationOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return absl::UnimplementedError(
      "L2Normalization is not supported in ML Drift.");
}

absl::Status OpMixin<AddOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateBinaryElementwiseOp(ctx, op, ml_drift::OperationType::kAdd,
                                   "add");
}

absl::Status OpMixin<SubOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateBinaryElementwiseOp(ctx, op, ml_drift::OperationType::kSub,
                                   "subtract");
}

absl::Status OpMixin<MulOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateBinaryElementwiseOp(ctx, op, ml_drift::OperationType::kMul,
                                   "mul");
}

absl::Status OpMixin<DivOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateBinaryElementwiseOp(ctx, op, ml_drift::OperationType::kDiv,
                                   "div");
}

absl::Status OpMixin<RsqrtOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kRsqrt,
                                  "rsqrt");
}

absl::Status OpMixin<SqrtOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kSqrt,
                                  "sqrt");
}

absl::Status OpMixin<ExpOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kExp,
                                  "exp");
}

absl::Status OpMixin<LogOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kLog,
                                  "log");
}

absl::Status OpMixin<SquareOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kSquare,
                                  "square");
}

absl::Status OpMixin<NegOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kNeg,
                                  "negate");
}

absl::Status OpMixin<CeilOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kCeil,
                                  "ceil");
}

absl::Status OpMixin<FloorOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kFloor,
                                  "floor");
}

absl::Status OpMixin<FloorDivOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateBinaryElementwiseOp(ctx, op, ml_drift::OperationType::kFloorDiv,
                                   "floor_div");
}

absl::Status OpMixin<FloorModOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateBinaryElementwiseOp(ctx, op, ml_drift::OperationType::kFloorMod,
                                   "floor_mod");
}

absl::Status OpMixin<SignOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kSign,
                                  "sign");
}

absl::Status OpMixin<RoundOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kRound,
                                  "round");
}

absl::Status OpMixin<GreaterEqualOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateBinaryElementwiseOp(
      ctx, op, ml_drift::OperationType::kGreaterEqual, "greater_equal");
}

absl::Status OpMixin<LessOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateBinaryElementwiseOp(ctx, op, ml_drift::OperationType::kLess,
                                   "less");
}

absl::Status OpMixin<LogicalAndOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateBinaryElementwiseOp(
      ctx, op, ml_drift::OperationType::kLogicalAnd, "logical_and");
}

absl::Status OpMixin<LogicalNotOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kLogicalNot,
                                  "logical_not");
}

absl::Status OpMixin<MaximumOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateBinaryElementwiseOp(ctx, op, ml_drift::OperationType::kMaximum,
                                   "maximum");
}

absl::Status OpMixin<EqualOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateBinaryElementwiseOp(ctx, op, ml_drift::OperationType::kEqual,
                                   "equal");
}

absl::Status OpMixin<NotEqualOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateBinaryElementwiseOp(ctx, op, ml_drift::OperationType::kNotEqual,
                                   "not_equal");
}

absl::Status OpMixin<QuantizeOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& out_info, graph::GetInfo(outputs[0]));
  if (out_info.type != Type::kI8 && out_info.type != Type::kU8) {
    return absl::UnimplementedError(
        absl::StrCat(op.GetName(), " only supports 8-bit integer outputs."));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      (auto [q_min, q_max]), GetMinMax(out_info.type),
      _ << op.GetName() << " can't get its output type range.");
  LRT_TENSOR_ASSIGN_OR_RETURN((auto [scale, zero_point]),
                              GetPerTensorQuantization(out_info, op.GetName()));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  if (!ml_drift::IsFloatType(input.tensor_desc.GetDataType())) {
    return absl::UnimplementedError(
        absl::StrCat(op.GetName(), " only supports float inputs in ML Drift."));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));

  // q = clamp(round(x / scale) + zero_point, q_min, q_max), computed in fp32
  // to round fp16 inputs like fp32 ones.
  ml_drift::ElementwiseDescriptor op_desc;
  op_desc.args.AddFloat("scale", scale, ml_drift::DataType::kFloat32);
  op_desc.args.AddFloat("zero_point", static_cast<float>(zero_point),
                        ml_drift::DataType::kFloat32);
  op_desc.args.AddFloat("q_min", q_min, ml_drift::DataType::kFloat32);
  op_desc.args.AddFloat("q_max", q_max, ml_drift::DataType::kFloat32);
  op_desc.code = absl::Substitute(
      R"(
$0 quantize_q = round(ucl::Convert<$0>(in_value) / ucl::Init<$0>(args.scale)) +
                ucl::Init<$0>(args.zero_point);
quantize_q = min(ucl::Init<$0>(args.q_max),
                 max(ucl::Init<$0>(args.q_min), quantize_q));
out_value = ucl::Convert<$1>(quantize_q);
)",
      ml_drift::ToUclDataType(ml_drift::DataType::kFloat32, 4),
      ml_drift::ToUclDataType(out.tensor_desc.GetDataType(), 4));
  ml_drift::OperationDef op_def = {.src_tensors = {input.tensor_desc},
                                   .dst_tensors = {out.tensor_desc}};
  ctx.gpu_model_builder->AddGpuOperation(
      {input.id}, {out.id},
      std::make_unique<ml_drift::GPUOperation>(
          ml_drift::CreateGpuOperation(op_def, std::move(op_desc))),
      "quantize");
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<DequantizeOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& in_info,
                              graph::GetInfo(op.inputs[0]));
  if (in_info.quantization == nullptr &&
      (in_info.type == Type::kFP32 || in_info.type == Type::kFP16)) {
    // Already a float: only converted to the type of the output.
    LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        auto out_type, GetMlDriftDataType(Type::kFP32, ctx.default_float_type));
    if (input.tensor_desc.GetDataType() == out_type ||
        out_type == ml_drift::DataType::kUnknown) {
      ctx.graph_tensor_to_handle.insert({outputs[0], input});
      return absl::OkStatus();
    }
    ctx.graph_tensor_to_handle.insert(
        {outputs[0], ctx.gpu_model_builder->Cast(input, out_type)});
    return CheckGpuOpOk(ctx, op);
  }
  if (in_info.quantization == nullptr) {
    return absl::InvalidArgumentError(
        "Dequantize requires quantization parameters.");
  }
  // ML Drift's generic kernels can't read sub-byte types.
  if (in_info.type != Type::kI8 && in_info.type != Type::kU8) {
    return absl::UnimplementedError(
        "Dequantize only supports 8-bit integers in ML Drift.");
  }
  auto quantization =
      in_info.quantization->As<const PerChannelAffineQuantization>();
  if (!quantization.ok()) {
    return absl::UnimplementedError(
        "Dequantize only supports per-tensor and per-channel quantization in "
        "ML Drift.");
  }
  ml_drift::GpuModelBuilder::TensorHandle input;
  if (in_info.buffer != nullptr) {
    // Constants, e.g. quantized weights, may have been uploaded in the layout
    // of another consumer, like the packed weights of a fully connected op.
    LRT_TENSOR_ASSIGN_OR_RETURN(
        input, GetConstantTensorHandleInTensorLayout(ctx, op.inputs[0]));
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(input, GetTensorHandle(ctx, op.inputs[0]));
  }
  if (ml_drift::IsFloatType(input.tensor_desc.GetDataType())) {
    // The input holds the dequantized values, e.g. a `Quantize` output lowered
    // as a float `QuantizeAndDequantize`.
    ctx.graph_tensor_to_handle.insert({outputs[0], input});
    return absl::OkStatus();
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));
  LRT_TENSOR_RETURN_IF_ERROR(
      AddDequantization(ctx, input, out, in_info.shape, *quantization));
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<Conv2DOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const Conv2DOperation& data,
                              op.As<Conv2DOperation>());

  ml_drift::Convolution2DAttributes attr;
  attr.strides = ml_drift::HW(data.stride_h, data.stride_w);
  attr.dilations = ml_drift::HW(data.dilation_h_factor, data.dilation_w_factor);

  LRT_TENSOR_ASSIGN_OR_RETURN(auto filter_info, graph::GetInfo(op.inputs[1]));
  ml_drift::Tensor<ml_drift::OHWI, ml_drift::DataType::kFloat32> float_weights;
  float_weights.shape.o = filter_info.shape[0];
  float_weights.shape.h = filter_info.shape[1];
  float_weights.shape.w = filter_info.shape[2];
  float_weights.shape.i = filter_info.shape[3];

  LRT_TENSOR_ASSIGN_OR_RETURN(auto input_info, graph::GetInfo(op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input_bhwc, ShapeToBHWC(input_info.shape));

  // Determine if bias is provided and its value
  bool has_bias = op.inputs.size() >= 3;
  graph::TensorInformation bias_info;
  if (has_bias) {
    LRT_TENSOR_ASSIGN_OR_RETURN(bias_info, graph::GetInfo(op.inputs[2]));
  }

  // Need to set `attr.weights` initially to make CalculateSamePadding work
  attr.weights = float_weights;

  if (data.padding == kPaddingSame) {
    attr.padding = ml_drift::CalculateSamePadding(input_bhwc, attr);
  } else {
    attr.padding.prepended = ml_drift::HW(0, 0);
    attr.padding.appended = ml_drift::HW(0, 0);
  }

  ml_drift::GpuModelBuilder::TensorHandle out;
  if (filter_info.buffer != nullptr &&
      (!has_bias || bias_info.buffer != nullptr)) {
    // Both weights and bias are constants, so use static Conv2D
    auto locked_weights = filter_info.buffer->Lock();
    const float* weights_ptr =
        reinterpret_cast<const float*>(locked_weights.data());
    const size_t num_elements = filter_info.shape[0] * filter_info.shape[1] *
                                filter_info.shape[2] * filter_info.shape[3];
    const size_t extra_elements = 16 / sizeof(float);
    float_weights.data.resize(num_elements + extra_elements);
    std::memcpy(float_weights.data.data(), weights_ptr,
                num_elements * sizeof(float));
    attr.weights = std::move(float_weights);

    if (has_bias) {
      auto locked_bias = bias_info.buffer->Lock();
      const float* bias_ptr =
          reinterpret_cast<const float*>(locked_bias.data());
      attr.bias.shape.v = bias_info.shape[0];
      attr.bias.data.resize(bias_info.shape[0] + extra_elements);
      std::memcpy(attr.bias.data.data(), bias_ptr,
                  bias_info.shape[0] * sizeof(float));
    }

    out = ctx.gpu_model_builder->Convolution(input, attr);
  } else {
    // Use dynamic Conv2D
    LRT_TENSOR_ASSIGN_OR_RETURN(auto filter,
                                GetTensorHandle(ctx, op.inputs[1]));

    std::optional<ml_drift::GpuModelBuilder::TensorHandle> bias = std::nullopt;
    if (has_bias) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          auto bias_ref, GetTensorHandle(ctx, op.inputs[2], true, true));
      bias = bias_ref;
    }
    const ml_drift::GpuModelBuilder::TensorHandle* bias_ptr =
        bias.has_value() ? &bias.value() : nullptr;

    LRT_TENSOR_ASSIGN_OR_RETURN(
        out, ctx.gpu_model_builder->Convolution(input, filter, bias_ptr, attr));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(out,
                              ApplyFusedActivation(ctx, out, data.activation));
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<DepthwiseConv2DOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const DepthwiseConv2DOperation& data,
                              op.As<DepthwiseConv2DOperation>());

  ml_drift::DepthwiseConvolution2DAttributes attr;
  attr.strides = ml_drift::HW(data.stride_h, data.stride_w);
  attr.dilations = ml_drift::HW(data.dilation_h_factor, data.dilation_w_factor);

  LRT_TENSOR_ASSIGN_OR_RETURN(auto filter_info, graph::GetInfo(op.inputs[1]));
  ml_drift::Tensor<ml_drift::OHWI, ml_drift::DataType::kFloat32> float_weights;
  float_weights.shape.o = filter_info.shape[0];
  float_weights.shape.h = filter_info.shape[1];
  float_weights.shape.w = filter_info.shape[2];
  float_weights.shape.i = filter_info.shape[3];

  LRT_TENSOR_ASSIGN_OR_RETURN(auto input_info, graph::GetInfo(op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input_bhwc, ShapeToBHWC(input_info.shape));

  // Determine if bias is provided and its value
  bool has_bias = op.inputs.size() >= 3;
  graph::TensorInformation bias_info;
  if (has_bias) {
    LRT_TENSOR_ASSIGN_OR_RETURN(bias_info, graph::GetInfo(op.inputs[2]));
  }

  // Need to set `attr.weights` initially to make CalculateSamePadding work
  attr.weights = float_weights;

  if (data.padding == kPaddingSame) {
    attr.padding = ml_drift::CalculateSamePadding(input_bhwc, attr);
  } else {
    attr.padding.prepended = ml_drift::HW(0, 0);
    attr.padding.appended = ml_drift::HW(0, 0);
  }

  attr.groups = float_weights.shape.o / data.depth_multiplier;

  ml_drift::GpuModelBuilder::TensorHandle out;
  const bool share_const_filter =
      !filter_info.name.empty() && !has_bias && filter_info.shape.size() == 4 &&
      filter_info.shape[0] == 1 && ctx.shared_weight_descriptors != nullptr &&
      !ctx.external_weight_names.contains(filter_info.name);
  if (filter_info.buffer != nullptr &&
      (!has_bias || bias_info.buffer != nullptr) && !share_const_filter) {
    // Both weights and bias are constants, so use static DepthwiseConv2D
    auto locked_weights = filter_info.buffer->Lock();
    const float* weights_ptr =
        reinterpret_cast<const float*>(locked_weights.data());
    const size_t num_elements = filter_info.shape[0] * filter_info.shape[1] *
                                filter_info.shape[2] * filter_info.shape[3];
    const size_t extra_elements = 16 / sizeof(float);
    float_weights.data.resize(num_elements + extra_elements);
    std::memcpy(float_weights.data.data(), weights_ptr,
                num_elements * sizeof(float));
    attr.weights = std::move(float_weights);

    if (has_bias) {
      auto locked_bias = bias_info.buffer->Lock();
      const float* bias_ptr =
          reinterpret_cast<const float*>(locked_bias.data());
      attr.bias.shape.v = bias_info.shape[0];
      attr.bias.data.resize(bias_info.shape[0] + extra_elements);
      std::memcpy(attr.bias.data.data(), bias_ptr,
                  bias_info.shape[0] * sizeof(float));
    }

    out = ctx.gpu_model_builder->DepthwiseConvolution(input, attr);
  } else {
    // Use dynamic DepthwiseConv2D
    LRT_TENSOR_ASSIGN_OR_RETURN(auto filter,
                                GetTensorHandle(ctx, op.inputs[1]));

    if (has_bias) {
      return absl::UnimplementedError(
          "Dynamic DepthwiseConv2D with dynamic bias is not supported");
    }

    LRT_TENSOR_ASSIGN_OR_RETURN(
        out, ctx.gpu_model_builder->DepthwiseConvolution(input, filter, attr));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(out,
                              ApplyFusedActivation(ctx, out, data.activation));
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<AveragePool2DOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const AveragePool2DOperation& data,
                              op.As<AveragePool2DOperation>());

  ml_drift::Pooling2DAttributes attr;
  attr.type = ml_drift::PoolingType::kAverage;
  attr.strides = ml_drift::HW(data.stride_h, data.stride_w);
  attr.kernel = ml_drift::HW(data.filter_height, data.filter_width);

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input_bhwc, ShapeToBHWC(input_info.shape));

  if (data.padding == kPaddingSame) {
    attr.padding = ml_drift::CalculateSamePadding(input_bhwc, attr);
  } else {
    attr.padding.prepended = ml_drift::HW(0, 0);
    attr.padding.appended = ml_drift::HW(0, 0);
  }

  auto out = ctx.gpu_model_builder->Pooling(input, attr);
  LRT_TENSOR_ASSIGN_OR_RETURN(out,
                              ApplyFusedActivation(ctx, out, data.activation));
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<MaxPool2DOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const MaxPool2DOperation& data,
                              op.As<MaxPool2DOperation>());

  ml_drift::Pooling2DAttributes attr;
  attr.type = ml_drift::PoolingType::kMax;
  attr.strides = ml_drift::HW(data.stride_h, data.stride_w);
  attr.kernel = ml_drift::HW(data.filter_height, data.filter_width);

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input_bhwc, ShapeToBHWC(input_info.shape));

  if (data.padding == kPaddingSame) {
    attr.padding = ml_drift::CalculateSamePadding(input_bhwc, attr);
  } else {
    attr.padding.prepended = ml_drift::HW(0, 0);
    attr.padding.appended = ml_drift::HW(0, 0);
  }

  auto out = ctx.gpu_model_builder->Pooling(input, attr);
  LRT_TENSOR_ASSIGN_OR_RETURN(out,
                              ApplyFusedActivation(ctx, out, data.activation));
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<FullyConnectedOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  // Reserve the tensor handles for the op.inputs and outputs to avoid rehashing
  // during the conversion, which would invalidate the references.
  ctx.graph_tensor_to_handle.reserve(4);
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  ml_drift::DataType float_type = input.tensor_desc.GetDataType();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input_info, graph::GetInfo(op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto weights_info, graph::GetInfo(op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(ml_drift::OHWI weights_ohwi,
                              ShapeToOHWI(weights_info.shape));

  ml_drift::GpuModelBuilder::TensorHandle out;
  // When ML Drift would not run this as a fully connected kernel (large spatial
  // size), `FullyConnectedExternalWeights` runs a convolution whose weights
  // layout differs from the FC layout the weights were packed in, and re-lays
  // out the constant weights on every run (`weights_convert_*` nodes). Lowering
  // to `Convolution` with host weights lets ML Drift pack the weights once for
  // the selected kernel without creating unused FC-layout GPU tensors.
  if (ShouldLowerFcAsConstConv(op, ctx, input.tensor_desc.GetBHWCShape(),
                               float_type)) {
    ml_drift::Convolution2DAttributes attr;
    attr.padding.prepended = ml_drift::HW(0, 0);
    attr.padding.appended = ml_drift::HW(0, 0);
    auto& w = attr.weights.emplace<
        ml_drift::Tensor<ml_drift::OHWI, ml_drift::DataType::kFloat32>>();
    w.shape = weights_ohwi;
    {
      auto locked = weights_info.buffer->Lock();
      auto floats = std::move(locked).As<const float>();
      const size_t n = static_cast<size_t>(weights_ohwi.DimensionsProduct());
      if (floats.size() < n) {
        return absl::InvalidArgumentError("FC weight buffer too small");
      }
      w.data.assign(floats.data(), floats.data() + n);
    }
    if (op.inputs.size() >= 3) {
      LRT_TENSOR_ASSIGN_OR_RETURN(const auto& bias_info,
                                  graph::GetInfo(op.inputs[2]));
      auto locked = bias_info.buffer->Lock();
      auto floats = std::move(locked).As<const float>();
      const size_t bias_n = static_cast<size_t>(weights_ohwi.o);
      if (floats.size() < bias_n) {
        return absl::InvalidArgumentError("FC bias buffer too small");
      }
      attr.bias.shape = ml_drift::Linear(weights_ohwi.o);
      attr.bias.data.assign(floats.data(), floats.data() + bias_n);
    }
    out = ctx.gpu_model_builder->Convolution(input, attr);
  } else {
    // Constant host rank-2 FP32 weights must have been pre-packed into
    // `ctx.graph_tensor_to_handle`; otherwise `GetTensorHandle` with
    // `create_linear_tensor=true` would upload a 1D kLinear tensor of length
    // `o` and read out of bounds.
    if (weights_info.type == Type::kFP32 && weights_info.buffer != nullptr &&
        !IsMlDriftBuffer(*weights_info.buffer) &&
        (op.inputs[1].group == nullptr ||
         op.inputs[1].group->producer == nullptr) &&
        !ctx.external_weight_names.contains(weights_info.name) &&
        weights_info.shape.size() == 2 &&
        !ctx.graph_tensor_to_handle.contains(op.inputs[1])) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Constant FP32 FullyConnected weights '", weights_info.name,
          "' were not pre-packed into graph_tensor_to_handle before lowering "
          "via FullyConnectedExternalWeights."));
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        auto weights,
        GetTensorHandle(ctx, op.inputs[1], /*create_if_not_found=*/false,
                        /*create_linear_tensor=*/true,
                        /*force_buffer_storage=*/true));

    std::optional<ml_drift::GpuModelBuilder::TensorHandle> bias = std::nullopt;
    if (op.inputs.size() >= 3) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          auto bias_ref, GetTensorHandle(ctx, op.inputs[2], true, true));
      bias = bias_ref;
    }
    const ml_drift::GpuModelBuilder::TensorHandle* bias_ptr =
        bias.has_value() ? &bias.value() : nullptr;
    const auto has_additive_zp = [&](bool has_zero_point) {
      if (!has_zero_point || weights_info.buffer != nullptr) return true;
      if (weights_info.name.empty()) return false;
      const auto has_key = [&](ml_drift::DataType candidate_type) {
        const std::string key = absl::StrCat(
            weights_info.name, ":zp_add:", static_cast<int>(candidate_type));
        return ctx.weight_name_to_handle.contains(key) ||
               (ctx.shared_weight_descriptors != nullptr &&
                ctx.shared_weight_descriptors->contains(key));
      };
      if (float_type == ml_drift::DataType::kFloat16 &&
          has_key(ml_drift::DataType::kFloat32)) {
        return true;
      }
      return has_key(float_type);
    };
    if (weights_info.type == Type::kFP32) {
      auto actual_input = input;
      auto actual_float_type = float_type;
      bool needs_cast_back = false;
      if (weights.tensor_desc.GetDataType() == ml_drift::DataType::kFloat16) {
        actual_float_type = ml_drift::DataType::kFloat16;
      } else if (ctx.default_float_type == ml_drift::DataType::kFloat16 &&
                 input.tensor_desc.GetDataType() ==
                     ml_drift::DataType::kFloat16) {
        // When weights are FP32 but the context uses FP16 (e.g.,
        // ctx.default_float_type == ml_drift::DataType::FLOAT16 and input is
        // also FP16), cast the input to FP32 before
        // FullyConnectedExternalWeights and cast the output back to FP16. This
        // is because some FullyConnectedExternalWeights kernels may not support
        // FP32 weights with FP16 inputs directly.
        actual_input =
            ctx.gpu_model_builder->Cast(input, ml_drift::DataType::kFloat32);
        actual_float_type = ml_drift::DataType::kFloat32;
        needs_cast_back = true;
      }
      const ml_drift::GpuModelBuilder::Weights external_weights =
          CreateExternalWeights(
              weights,
              ctx.gpu_model_builder->GetFullyConnectedWeightsDesc(
                  actual_float_type, weights_ohwi),
              weights_ohwi);
      LRT_TENSOR_ASSIGN_OR_RETURN(
          out, ctx.gpu_model_builder->FullyConnectedExternalWeights(
                   actual_input, external_weights, bias_ptr));
      if (needs_cast_back) {
        out = ctx.gpu_model_builder->Cast(out, ml_drift::DataType::kFloat16);
      }
    } else if (weights_info.type == Type::kI8) {
      const bool allow_f32_scale = (weights_ohwi.h == 1 && weights_ohwi.w == 1);
      LRT_TENSOR_ASSIGN_OR_RETURN(
          (auto [scale_handle, zero_point_handle, scale_zp_shape]),
          CreateScaleAndZeroPointToFCTensor(ctx, op.inputs[1], float_type,
                                            allow_f32_scale));
      const auto sum_i_it = ctx.weight_sum_i.find(op.inputs[1]);
      const ml_drift::BHWC src_shape = input.tensor_desc.GetBHWCShape();
      const int total_spatial = src_shape.b * src_shape.h * src_shape.w;
      const ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
      ml_drift::BHWC dst_shape = src_shape;
      dst_shape.c = weights_ohwi.o;
      const int fc_spatial_size =
          weights_ohwi.h == 1 ? total_spatial : dst_shape.b * dst_shape.w;
      const int max_fc_spatial =
          ml_drift::GetRecommendedMaxTotalSpatialSize(
              gpu_info, ctx.gpu_model_builder->GetConvPrecision(
                            input.tensor_desc.GetDataType())) *
          ((gpu_info.IsAMD() && dst_shape.b > 1 && weights_ohwi.i >= 64) ? 40
                                                                         : 1);
      const bool int8_activations =
          ctx.allow_8bit_convs && sum_i_it != ctx.weight_sum_i.end() &&
          scale_zp_shape.i == 1 &&
          has_additive_zp(zero_point_handle.has_value()) &&
          total_spatial >= Int8ActivationFcMinTokens(gpu_info, src_shape,
                                                     weights_info.type) &&
          fc_spatial_size > max_fc_spatial &&
          ml_drift::SupportsConvolutionInt8(gpu_info, src_shape);
      if (int8_activations) {
        std::optional<ml_drift::GpuModelBuilder::TensorHandle> additive_zp;
        if (zero_point_handle.has_value()) {
          LRT_TENSOR_ASSIGN_OR_RETURN(
              additive_zp, CreateAdditiveZeroPointTensor(
                               ctx, op.inputs[1], float_type, scale_zp_shape));
        }
        const ml_drift::GpuModelBuilder::Weights external_weights =
            CreateExternalWeights(
                weights,
                ctx.gpu_model_builder->GetFullyConnectedInt8WeightsDesc(
                    weights_ohwi),
                weights_ohwi, scale_zp_shape, &scale_handle,
                additive_zp.has_value() ? &(*additive_zp) : nullptr,
                &sum_i_it->second);
        if (auto apple_inline = TryAddAppleInlineInt8MppFullyConnected(
                ctx, input, external_weights, bias_ptr);
            apple_inline.has_value()) {
          out = *apple_inline;
        } else {
          out = ctx.gpu_model_builder->FullyConnectedInt8ExternalWeights(
              input, external_weights, bias_ptr);
        }
      } else {
        out = AddDequantizedQuantizedFullyConnected(
            ctx, op.inputs[1], input, weights,
            ctx.gpu_model_builder->GetFullyConnectedInt8WeightsDesc(
                weights_ohwi),
            weights_ohwi, scale_zp_shape, scale_handle, zero_point_handle,
            bias_ptr, float_type, total_spatial, "fc1x1_int8_weights");
      }
    } else if (weights_info.type == Type::kI4) {
      const bool allow_f32_scale = (weights_ohwi.h == 1 && weights_ohwi.w == 1);
      LRT_TENSOR_ASSIGN_OR_RETURN(
          (auto [scale_handle, zero_point_handle, scale_zp_shape]),
          CreateScaleAndZeroPointToFCTensor(ctx, op.inputs[1], float_type,
                                            allow_f32_scale));

      // Long prefills of per-channel weights with `sum_i` (registered by the
      // runner when 8-bit convolutions are allowed) run as ML Drift INT8
      // convolutions on dynamically INT8-quantized activations (~2x the FP16
      // convolution throughput on Adreno 8xx and ~4.5x on Mali-G715).
      const auto sum_i_it = ctx.weight_sum_i.find(op.inputs[1]);
      const ml_drift::BHWC src_shape = input.tensor_desc.GetBHWCShape();
      const int total_spatial = src_shape.b * src_shape.h * src_shape.w;
      const ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
      ml_drift::BHWC dst_shape = src_shape;
      dst_shape.c = weights_ohwi.o;
      // Mirrors `ml_drift::IsFullyConnectedRecommended` using
      // `GetRecommendedMaxTotalSpatialSize` directly so OSS builds pinned to an
      // older `ml_drift` commit also compile: where
      // `FullyConnectedInt4ExternalWeights` still picks `fc1x1_int4_weights`
      // (e.g. up to 40x the usual token count on AMD GPUs), that kernel reads
      // zero points as subtractive, so additive ones must not reach it.
      const int fc_spatial_size =
          weights_ohwi.h == 1 ? total_spatial : dst_shape.b * dst_shape.w;
      const int max_fc_spatial =
          ml_drift::GetRecommendedMaxTotalSpatialSize(
              gpu_info, ctx.gpu_model_builder->GetConvPrecision(
                            input.tensor_desc.GetDataType())) *
          ((gpu_info.IsAMD() && dst_shape.b > 1 && weights_ohwi.i >= 64) ? 40
                                                                         : 1);
      const bool int8_activations =
          ctx.allow_8bit_convs && sum_i_it != ctx.weight_sum_i.end() &&
          scale_zp_shape.i == 1 &&
          has_additive_zp(zero_point_handle.has_value()) &&
          total_spatial >= Int8ActivationFcMinTokens(gpu_info, src_shape,
                                                     weights_info.type) &&
          fc_spatial_size > max_fc_spatial &&
          ml_drift::SupportsConvolutionInt8(gpu_info, src_shape);
      if (int8_activations) {
        // ML Drift's INT8 dequantization takes additive float zero points
        // (w = s * q + z), the Tensor API subtracted quantized ones
        // (w = s * (q - zp)).
        std::optional<ml_drift::GpuModelBuilder::TensorHandle> additive_zp;
        if (zero_point_handle.has_value()) {
          LRT_TENSOR_ASSIGN_OR_RETURN(
              additive_zp, CreateAdditiveZeroPointTensor(
                               ctx, op.inputs[1], float_type, scale_zp_shape));
        }
        const ml_drift::GpuModelBuilder::Weights external_weights =
            CreateExternalWeights(
                weights,
                ctx.gpu_model_builder->GetFullyConnectedInt4WeightsDesc(
                    weights_ohwi),
                weights_ohwi, scale_zp_shape, &scale_handle,
                additive_zp.has_value() ? &(*additive_zp) : nullptr,
                &sum_i_it->second);
        if (auto apple_inline = TryAddAppleInlineInt8MppFullyConnected(
                ctx, input, external_weights, bias_ptr);
            apple_inline.has_value()) {
          out = *apple_inline;
        } else {
          out = ctx.gpu_model_builder->FullyConnectedInt4ExternalWeights(
              input, external_weights, bias_ptr);
        }
      } else {
        out = AddDequantizedQuantizedFullyConnected(
            ctx, op.inputs[1], input, weights,
            ctx.gpu_model_builder->GetFullyConnectedInt4WeightsDesc(
                weights_ohwi),
            weights_ohwi, scale_zp_shape, scale_handle, zero_point_handle,
            bias_ptr, float_type, total_spatial, "fc1x1_int4_weights");
      }
    } else if (weights_info.type == Type::kI2) {
      const bool allow_f32_scale = (weights_ohwi.h == 1 && weights_ohwi.w == 1);
      LRT_TENSOR_ASSIGN_OR_RETURN(
          (auto [scale_handle, zero_point_handle, scale_zp_shape]),
          CreateScaleAndZeroPointToFCTensor(ctx, op.inputs[1], float_type,
                                            allow_f32_scale));
      const auto sum_i_it = ctx.weight_sum_i.find(op.inputs[1]);
      const ml_drift::BHWC src_shape = input.tensor_desc.GetBHWCShape();
      const int total_spatial = src_shape.b * src_shape.h * src_shape.w;
      const ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
      ml_drift::BHWC dst_shape = src_shape;
      dst_shape.c = weights_ohwi.o;
      const int fc_spatial_size =
          weights_ohwi.h == 1 ? total_spatial : dst_shape.b * dst_shape.w;
      const int max_fc_spatial =
          ml_drift::GetRecommendedMaxTotalSpatialSize(
              gpu_info, ctx.gpu_model_builder->GetConvPrecision(
                            input.tensor_desc.GetDataType())) *
          ((gpu_info.IsAMD() && dst_shape.b > 1 && weights_ohwi.i >= 64) ? 40
                                                                         : 1);
      const bool int8_activations =
          ctx.allow_8bit_convs && sum_i_it != ctx.weight_sum_i.end() &&
          scale_zp_shape.i == 1 &&
          has_additive_zp(zero_point_handle.has_value()) &&
          total_spatial >= Int8ActivationFcMinTokens(gpu_info, src_shape,
                                                     weights_info.type) &&
          fc_spatial_size > max_fc_spatial &&
          ml_drift::SupportsConvolutionInt8(gpu_info, src_shape);
      if (int8_activations) {
        std::optional<ml_drift::GpuModelBuilder::TensorHandle> additive_zp;
        if (zero_point_handle.has_value()) {
          LRT_TENSOR_ASSIGN_OR_RETURN(
              additive_zp, CreateAdditiveZeroPointTensor(
                               ctx, op.inputs[1], float_type, scale_zp_shape));
        }
        const ml_drift::GpuModelBuilder::Weights external_weights =
            CreateExternalWeights(
                weights,
                ctx.gpu_model_builder->GetFullyConnectedInt2WeightsDesc(
                    weights_ohwi),
                weights_ohwi, scale_zp_shape, &scale_handle,
                additive_zp.has_value() ? &(*additive_zp) : nullptr,
                &sum_i_it->second);
        if (auto apple_inline = TryAddAppleInlineInt8MppFullyConnected(
                ctx, input, external_weights, bias_ptr);
            apple_inline.has_value()) {
          out = *apple_inline;
        } else {
          out = ctx.gpu_model_builder->FullyConnectedInt2ExternalWeights(
              input, external_weights, bias_ptr);
        }
      } else {
        out = AddDequantizedQuantizedFullyConnected(
            ctx, op.inputs[1], input, weights,
            ctx.gpu_model_builder->GetFullyConnectedInt2WeightsDesc(
                weights_ohwi),
            weights_ohwi, scale_zp_shape, scale_handle, zero_point_handle,
            bias_ptr, float_type, total_spatial, "fc1x1_int2_weights");
      }
    }
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const FullyConnectedOperation& data,
                              op.As<FullyConnectedOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(out,
                              ApplyFusedActivation(ctx, out, data.activation));
  ctx.graph_tensor_to_handle.insert({outputs[0], out});

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<SoftmaxOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  auto out = ctx.gpu_model_builder->Softmax(input);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<BatchMatMulOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  for (const graph::Tensor& input : op.inputs) {
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckIsNotQuantizedConstant(input, op.GetName()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto lhs, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto rhs, GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& lhs_info,
                              graph::GetInfo(op.inputs[0]));
  // lhs cannot be constant tensor.
  if (lhs_info.buffer != nullptr) {
    return absl::UnimplementedError(
        absl::StrCat(op.GetName(), " with constant lhs is not supported."));
  }
  // lhs cannot have rank < 2.
  if (lhs_info.shape.size() < 2) {
    return absl::UnimplementedError(
        absl::StrCat(op.GetName(), " with rank < 2 lhs is not supported."));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& rhs_info,
                              graph::GetInfo(op.inputs[1]));
  // if rhs is constant, it has to be 2D.
  if (rhs_info.buffer != nullptr && rhs_info.shape.size() != 2) {
    return absl::UnimplementedError(absl::StrCat(
        op.GetName(), " with constant rhs is only supported for 2D tensors."));
  }
  // rhs cannot have rank < 2.
  if (rhs_info.shape.size() < 2) {
    return absl::UnimplementedError(
        absl::StrCat(op.GetName(), " with rank < 2 rhs is not supported."));
  }
  // ML Drift's BatchedMatMul indexes the rhs by the lhs batch position and
  // does not broadcast leading dimensions: batches beyond the rhs extent are
  // silently computed as zeros. Reject such graphs here; callers materialize
  // the broadcast (e.g. Tile / RepeatKVHeads for GQA) instead.
  if (rhs_info.shape.size() > 2) {
    const auto& lhs_shape = lhs_info.shape;
    const auto& rhs_shape = rhs_info.shape;
    const int lhs_batch_rank = static_cast<int>(lhs_shape.size()) - 2;
    const int rhs_batch_rank = static_cast<int>(rhs_shape.size()) - 2;
    const int batch_rank = std::max(lhs_batch_rank, rhs_batch_rank);
    for (int i = 0; i < batch_rank; ++i) {
      const int lhs_dim = i < batch_rank - lhs_batch_rank
                              ? 1
                              : lhs_shape[i - (batch_rank - lhs_batch_rank)];
      const int rhs_dim = i < batch_rank - rhs_batch_rank
                              ? 1
                              : rhs_shape[i - (batch_rank - rhs_batch_rank)];
      if (lhs_dim != rhs_dim) {
        return absl::UnimplementedError(absl::StrCat(
            "BatchMatMul with broadcast batch dimensions is not supported on "
            "ML Drift (lhs shape [",
            absl::StrJoin(lhs_shape, ", "), "], rhs shape [",
            absl::StrJoin(rhs_shape, ", "),
            "]). Materialize the broadcast with Tile / RepeatKVHeads."));
      }
    }
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const BatchMatMulOperation& data,
                              op.As<BatchMatMulOperation>());
  // `ShapeToBHWC` maps [R, C] to (R, 1, 1, C), but batched matmuls multiply
  // the (W, C) matrices of their operands, and don't broadcast their batch
  // dimensions. So a rank 2 right-hand side is reshaped to (1, 1, R, C), and
  // the left-hand side to a single (1, 1, rows, cols) matrix.
  const bool rank2_rhs = rhs_info.shape.size() == 2;
  if (rank2_rhs) {
    if (data.adj_x && lhs_info.shape.size() > 2) {
      return absl::UnimplementedError(
          "BatchMatMul with a transposed lhs of rank > 2 and a rank 2 rhs is "
          "not supported.");
    }
    const int lhs_rows =
        std::accumulate(lhs_info.shape.begin(), lhs_info.shape.end() - 1, 1,
                        std::multiplies<>());
    lhs = ctx.gpu_model_builder->Reshape(
        lhs, ml_drift::BHWC(1, 1, lhs_rows, lhs_info.shape.back()));
    rhs = ctx.gpu_model_builder->Reshape(
        rhs, ml_drift::BHWC(1, 1, rhs_info.shape[0], rhs_info.shape[1]));
  }
  ml_drift::BatchedMatMulAttributes attr;
  attr.transpose_left = data.adj_x;
  attr.transpose_right = data.adj_y;
  // ML Drift's BatchedMatMul multiplies the (W, C) matrices of a [1, H, W, C]
  // tensor: the BHWC batch must be 1 (a rank 4 [B, H, M, K] operand with B > 1
  // is silently mis-computed, e.g. every batch gets the same result). Fold the
  // batch into H on both sides and restore the output shape afterwards.
  bool folded_batch = false;
  if (!rank2_rhs) {
    const ml_drift::BHWC ls = lhs.tensor_desc.GetBHWCShape();
    const ml_drift::BHWC rs = rhs.tensor_desc.GetBHWCShape();
    if (ls.b > 1 && rs.b == ls.b && rs.h == ls.h) {
      lhs = ctx.gpu_model_builder->Reshape(
          lhs, ml_drift::BHWC(1, ls.b * ls.h, ls.w, ls.c));
      rhs = ctx.gpu_model_builder->Reshape(
          rhs, ml_drift::BHWC(1, rs.b * rs.h, rs.w, rs.c));
      folded_batch = true;
    }
  }
  if (attr.transpose_right) {
    const int k = rhs_info.shape.back();
    if (k % 4 != 0) {
      // Avoid the FC-optimized batched-matmul path which requires K % 4 == 0
      // by explicitly transposing the RHS and disabling transpose_right.
      rhs = ctx.gpu_model_builder->Transpose(rhs, ml_drift::BHWC(0, 1, 3, 2));
      attr.transpose_right = false;
    }
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto out, ctx.gpu_model_builder->BatchedMatMul(lhs, rhs, attr));
  if (rank2_rhs || folded_batch) {
    // The result is a single (1, 1, rows, N) matrix (rank 2 rhs) or a
    // batch-folded (1, B * H, M, N) tensor.
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& out_info,
                                graph::GetInfo(outputs[0]));
    LRT_TENSOR_ASSIGN_OR_RETURN(auto out_shape, ShapeToBHWC(out_info.shape));
    out = ctx.gpu_model_builder->Reshape(out, out_shape);
  }
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<TransposeOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_RETURN_IF_ERROR(
      CheckIsNotQuantizedConstant(op.inputs[0], op.GetName()));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& perm_info,
                              graph::GetInfo(op.inputs[1]));
  ABSL_CHECK(perm_info.buffer != nullptr);
  auto perm_data = perm_info.buffer->Lock().As<const int32_t>();
  std::vector<int32_t> perm(perm_data.data(),
                            perm_data.data() + perm_data.size());

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  const int rank = input_info.shape.size();
  std::vector<int32_t> adj_perm;
  if (rank > 5) {
    return absl::UnimplementedError(
        "Transpose with rank > 5 is not supported.");
  }
  switch (rank) {
    case 5:
      // Input shape is BHWDC, ML Drift shape is BHWDC.
      adj_perm = perm;
      break;
    case 4:
      // Input shape is BHWC, ML Drift shape is BHWC.
      adj_perm = perm;
      break;
    case 3:
      // Input shape is HWC, ML Drift shape is 1HWC.
      // Permutation values need to be shifted by 1.
      adj_perm = {0, perm[0] + 1, perm[1] + 1, perm[2] + 1};
      break;
    case 2: {
      // Input shape is BC, ML Drift shape is B11C.
      // Permutation is on B and C axes.
      auto map_axis = [](int axis) { return axis == 0 ? 0 : 3; };
      adj_perm = {map_axis(perm[0]), 1, 2, map_axis(perm[1])};
      break;
    }
    default:
      // For rank 1 or 0, no transpose is needed.
      adj_perm = {0, 1, 2, 3};
      break;
  }

  if (rank == 5) {
    if (adj_perm[0] != 0 || adj_perm[1] != 1) {
      return absl::UnimplementedError(
          "5D Transpose only supported if first 2 dims are preserved.");
    }
    // Map 5D perm to 4D: 0, 1, 2, 3, 4 -> 0, (merged), 1, 2, 3
    // adj_perm has indices from 0 to 4.
    // If indices match 0 and 1, we ignore them.
    // For indices 2, 3, 4, we map them to 1, 2, 3? No.
    // BHWC indices: 0(Batch), 1(Height), 2(Width), 3(Channel).
    // Our squashed tensor is [B*H, D2, D3, D4] -> [B_new, H_new, W_new, C_new]
    // B_new corresponds to original dims 0 and 1. Index 0 in 4D.
    // H_new corresponds to original dim 2. Index 1 in 4D.
    // W_new corresponds to original dim 3. Index 2 in 4D.
    // C_new corresponds to original dim 4. Index 3 in 4D.

    // We want output permutation.
    // adj_perm specifies output dim i comes from input dim adj_perm[i].
    // Since output dim 0 and 1 (in 5D) are 0 and 1, the new output dim 0
    // (in 4D) is just 0.
    // New output dim 1 (H_new) corresponds to 5D output dim 2. It comes
    // from 5D input dim adj_perm[2].
    // adj_perm[2] will be 2, 3, or 4 (since 0,1 are fixed).
    // If adj_perm[2] == 2, it maps to 4D index 1.
    // If adj_perm[2] == 3, it maps to 4D index 2.
    // If adj_perm[2] == 4, it maps to 4D index 3.
    // So map: x -> x - 1.
    ml_drift::BHWC perm_shape(0, adj_perm[2] - 1, adj_perm[3] - 1,
                              adj_perm[4] - 1);
    auto out = ctx.gpu_model_builder->Transpose(input, perm_shape);
    ctx.graph_tensor_to_handle.insert({outputs[0], out});
    return CheckGpuOpOk(ctx, op);
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto perm_shape, ShapeToBHWC(adj_perm));

  auto out = ctx.gpu_model_builder->Transpose(input, perm_shape);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<SqueezeOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_RETURN_IF_ERROR(op.As<SqueezeOperation>().status());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_info,
                              graph::GetInfo(outputs[0]));

  ml_drift::BHWC shape(1, 1, 1, 1);
  if (output_info.shape.size() == 5) {
    shape = ml_drift::BHWC(output_info.shape[0] * output_info.shape[1],
                           output_info.shape[2], output_info.shape[3],
                           output_info.shape[4]);
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(shape, ShapeToBHWC(output_info.shape));
  }
  auto out = ctx.gpu_model_builder->Reshape(input, shape);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<ExpandDimsOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));

  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError("ExpandDims expects 2 inputs");
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& axis_info,
                              graph::GetInfo(op.inputs[1]));
  if (axis_info.type != Type::kI32) {
    return absl::InvalidArgumentError("ExpandDims axis must be int32.");
  }
  if (axis_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        "ExpandDims axis must be a constant tensor");
  }
  auto locked_axis = axis_info.buffer->Lock().As<const int32_t>();
  int real_axis = locked_axis.data()[0];

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  std::vector<int> new_shape = input_info.shape;

  if (real_axis < 0) {
    real_axis += input_info.shape.size() + 1;
  }
  new_shape.insert(new_shape.begin() + real_axis, 1);

  if (new_shape.size() == 5) {
    ml_drift::BHWC shape(new_shape[0] * new_shape[1], new_shape[2],
                         new_shape[3], new_shape[4]);
    auto out = ctx.gpu_model_builder->Reshape(input, shape);
    ctx.graph_tensor_to_handle.insert({outputs[0], out});
    return CheckGpuOpOk(ctx, op);
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto shape_bhwc, ShapeToBHWC(new_shape));
  auto out = ctx.gpu_model_builder->Reshape(input, shape_bhwc);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<ReshapeOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const ReshapeOperation& data,
                              op.As<ReshapeOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  if (data.new_shape.size() == 5) {
    // ml_drift::Reshape only supports 4D (BHWC).
    // For 5D shapes [d0, d1, d2, d3, d4], we squash the first two dimensions
    // to map to [d0*d1, d2, d3, d4] in BHWC.
    ml_drift::BHWC shape(data.new_shape[0] * data.new_shape[1],
                         data.new_shape[2], data.new_shape[3],
                         data.new_shape[4]);
    auto out = ctx.gpu_model_builder->Reshape(input, shape);
    ctx.graph_tensor_to_handle.insert({outputs[0], out});
    return CheckGpuOpOk(ctx, op);
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto shape, ShapeToBHWC(data.new_shape));
  auto out = ctx.gpu_model_builder->Reshape(input, shape);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<GeluOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kGelu,
                                  "gelu");
}

absl::Status OpMixin<SinOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kSin,
                                  "sin");
}

absl::Status OpMixin<CosOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kCos,
                                  "cos");
}

absl::Status OpMixin<LogisticOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kSigmoid,
                                  "sigmoid");
}

absl::Status OpMixin<PowOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateBinaryElementwiseOp(ctx, op, ml_drift::OperationType::kPow,
                                   "pow");
}

absl::Status OpMixin<TanhOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kTanh,
                                  "tanh");
}

absl::Status OpMixin<ProbeOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  auto shape = input.tensor_desc.GetBHWCShape();
  auto out = ctx.gpu_model_builder->Reshape(input, shape);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<IdentityOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  return CreateUnaryElementwiseOp(ctx, op, ml_drift::OperationType::kCopy,
                                  "identity");
}

absl::Status OpMixin<ResizeBilinearOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& size_info,
                              graph::GetInfo(op.inputs[1]));
  ABSL_CHECK(size_info.buffer != nullptr)
      << "ResizeBilinear requires constant size for ML Drift backend.";
  auto size_data = size_info.buffer->Lock().As<const int32_t>();
  int new_height = size_data.data()[0];
  int new_width = size_data.data()[1];

  LRT_TENSOR_ASSIGN_OR_RETURN(const ResizeBilinearOperation& data,
                              op.As<ResizeBilinearOperation>());

  auto out = ctx.gpu_model_builder->ResizeBilinear(
      input, ml_drift::HW(new_height, new_width), data.align_corners,
      data.half_pixel_centers);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status
OpMixin<ResizeNearestNeighborOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& size_info,
                              graph::GetInfo(op.inputs[1]));
  ABSL_CHECK(size_info.buffer != nullptr)
      << "ResizeNearestNeighbor requires constant size for ML Drift backend.";
  auto size_data = size_info.buffer->Lock().As<const int32_t>();
  int new_height = size_data.data()[0];
  int new_width = size_data.data()[1];

  LRT_TENSOR_ASSIGN_OR_RETURN(const ResizeNearestNeighborOperation& data,
                              op.As<ResizeNearestNeighborOperation>());

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  // Input shape is BHWC (from graph info).
  int input_h = input_info.shape[1];
  int input_w = input_info.shape[2];

  if (new_height % input_h != 0 || new_width % input_w != 0) {
    return absl::UnimplementedError(absl::StrCat(
        "ML Drift ResizeNearestNeighbor only supports integer "
        "scaling. Input: ",
        input_h, "x", input_w, ", Output: ", new_height, "x", new_width));
  }
  int scale_h = new_height / input_h;
  int scale_w = new_width / input_w;
  if (scale_h != scale_w) {
    return absl::UnimplementedError(
        absl::StrCat("ML Drift ResizeNearestNeighbor only supports isotropic "
                     "scaling. Scales: ",
                     scale_h, " vs ", scale_w));
  }

  auto out = ctx.gpu_model_builder->ResizeNearest(
      input, scale_h, data.align_corners, data.half_pixel_centers);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<LstmOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto intermediate,
                              GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto prev_state,
                              GetTensorHandle(ctx, op.inputs[1]));

  auto dst_new_state =
      ctx.gpu_model_builder->AddTensor(prev_state.tensor_desc.GetBHWCShape(),
                                       prev_state.tensor_desc.GetDataType());
  auto dst_activation =
      ctx.gpu_model_builder->AddTensor(prev_state.tensor_desc.GetBHWCShape(),
                                       prev_state.tensor_desc.GetDataType());

  ml_drift::OperationDef op_def;
  op_def.src_tensors.push_back(intermediate.tensor_desc);
  op_def.src_tensors.push_back(prev_state.tensor_desc);
  op_def.dst_tensors.push_back(dst_new_state.tensor_desc);
  op_def.dst_tensors.push_back(dst_activation.tensor_desc);

  auto gpu_op = ml_drift::SelectLSTM(op_def, ctx.gpu_model_builder->gpu_info());
  ctx.gpu_model_builder->AddGpuOperation({intermediate.id, prev_state.id},
                                         {dst_new_state.id, dst_activation.id},
                                         std::move(gpu_op), "lstm");

  ctx.graph_tensor_to_handle.insert({outputs[0], dst_new_state});
  ctx.graph_tensor_to_handle.insert({outputs[1], dst_activation});

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<TransposeConvOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  // Inputs: output_shape (0), filter (1), input (2)
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[2]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const TransposeConvOperation& data,
                              op.As<TransposeConvOperation>());

  ml_drift::ConvolutionTransposedAttributes attr;
  attr.stride = ml_drift::HW(data.stride_h, data.stride_w);

  LRT_TENSOR_ASSIGN_OR_RETURN(auto filter_info, graph::GetInfo(op.inputs[1]));
  // TFLite weights for TransposeConv: [O, H, W, I]
  attr.weights.shape.o = filter_info.shape[0];
  attr.weights.shape.h = filter_info.shape[1];
  attr.weights.shape.w = filter_info.shape[2];
  attr.weights.shape.i = filter_info.shape[3];

  LRT_TENSOR_ASSIGN_OR_RETURN(auto input_info, graph::GetInfo(op.inputs[2]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input_bhwc, ShapeToBHWC(input_info.shape));

  if (data.padding == kPaddingSame) {
    attr.padding = ml_drift::CalculateSamePadding(input_bhwc, attr);
  } else {
    attr.padding.prepended = ml_drift::HW(0, 0);
    attr.padding.appended = ml_drift::HW(0, 0);
  }

  // Use output_shape tensor (input 0) to calculate adjacent.
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& out_shape_info,
                              graph::GetInfo(op.inputs[0]));
  if (out_shape_info.buffer != nullptr) {
    auto out_shape_data = out_shape_info.buffer->Lock().As<const int32_t>();
    int expected_h = out_shape_data.data()[1];
    int expected_w = out_shape_data.data()[2];

    ml_drift::BHWC calculated_out =
        ml_drift::CalculateOutputShape(input_bhwc, attr);
    attr.adjacent.h = std::max(0, expected_h - calculated_out.h);
    attr.adjacent.w = std::max(0, expected_w - calculated_out.w);
  }

  ml_drift::GpuModelBuilder::TensorHandle out;
  if (filter_info.buffer != nullptr) {
    auto locked_weights = filter_info.buffer->Lock();
    const float* weights_ptr =
        reinterpret_cast<const float*>(locked_weights.data());
    const size_t num_elements = filter_info.shape[0] * filter_info.shape[1] *
                                filter_info.shape[2] * filter_info.shape[3];
    // XNNPACK requires extra bytes at the end of weights.
    const size_t extra_elements = 16 / sizeof(float);
    attr.weights.data.resize(num_elements + extra_elements);
    std::memcpy(attr.weights.data.data(), weights_ptr,
                num_elements * sizeof(float));
    out = ctx.gpu_model_builder->ConvolutionTransposed(input, attr);
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(auto filter,
                                GetTensorHandle(ctx, op.inputs[1]));
    out = ctx.gpu_model_builder->ConvolutionTransposed(input, filter, attr);
  }

  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<TransposeConv2DOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  // Inputs: output_shape (0), filter (1), input (2)
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[2]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const TransposeConv2DOperation& data,
                              op.As<TransposeConv2DOperation>());

  ml_drift::ConvolutionTransposedAttributes attr;
  attr.stride = ml_drift::HW(data.stride_h, data.stride_w);

  LRT_TENSOR_ASSIGN_OR_RETURN(auto filter_info, graph::GetInfo(op.inputs[1]));
  // TFLite weights for TransposeConv: [O, H, W, I]
  attr.weights.shape.o = filter_info.shape[0];
  attr.weights.shape.h = filter_info.shape[1];
  attr.weights.shape.w = filter_info.shape[2];
  attr.weights.shape.i = filter_info.shape[3];

  LRT_TENSOR_ASSIGN_OR_RETURN(auto input_info, graph::GetInfo(op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input_bhwc, ShapeToBHWC(input_info.shape));

  if (data.padding == kPaddingSame) {
    attr.padding = ml_drift::CalculateSamePadding(input_bhwc, attr);
  } else {
    attr.padding.prepended = ml_drift::HW(0, 0);
    attr.padding.appended = ml_drift::HW(0, 0);
  }

  // Use output_shape tensor (input 0) to calculate adjacent.
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& out_shape_info,
                              graph::GetInfo(op.inputs[0]));
  if (out_shape_info.buffer != nullptr) {
    auto out_shape_data = out_shape_info.buffer->Lock().As<const int32_t>();
    int expected_h = out_shape_data.data()[1];
    int expected_w = out_shape_data.data()[2];

    ml_drift::BHWC calculated_out =
        ml_drift::CalculateOutputShape(input_bhwc, attr);
    attr.adjacent.h = std::max(0, expected_h - calculated_out.h);
    attr.adjacent.w = std::max(0, expected_w - calculated_out.w);
  }

  ml_drift::GpuModelBuilder::TensorHandle out;
  if (filter_info.buffer != nullptr) {
    auto locked_weights = filter_info.buffer->Lock();
    const float* weights_ptr =
        reinterpret_cast<const float*>(locked_weights.data());
    const size_t num_elements = filter_info.shape[0] * filter_info.shape[1] *
                                filter_info.shape[2] * filter_info.shape[3];
    // XNNPACK requires extra bytes at the end of weights.
    const size_t extra_elements = 16 / sizeof(float);
    attr.weights.data.resize(num_elements + extra_elements);
    std::memcpy(attr.weights.data.data(), weights_ptr,
                num_elements * sizeof(float));
    out = ctx.gpu_model_builder->ConvolutionTransposed(input, attr);
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(auto filter,
                                GetTensorHandle(ctx, op.inputs[1]));
    out = ctx.gpu_model_builder->ConvolutionTransposed(input, filter, attr);
  }

  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<CastOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(const CastOperation& data,
                              op.As<CastOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto to_type, GetMlDriftDataType(data.to, ctx.default_float_type));
  auto out = ctx.gpu_model_builder->Cast(input, to_type);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<OneHotOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const OneHotOperation& data,
                              op.As<OneHotOperation>());

  LRT_TENSOR_ASSIGN_OR_RETURN(auto indices, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_info,
                              graph::GetInfo(outputs[0]));
  int rank = output_info.shape.size();
  int resolved_axis = data.axis;
  if (resolved_axis < 0) {
    resolved_axis += rank;
  }
  if (resolved_axis != rank - 1) {
    return absl::UnimplementedError(
        "ML Drift OneHot only supports axis = -1 (last dimension).");
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& on_value_info,
                              graph::GetInfo(op.inputs[2]));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& off_value_info,
                              graph::GetInfo(op.inputs[3]));

  if (on_value_info.buffer == nullptr || off_value_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        "OneHot on_value and off_value must be constants in ML Drift.");
  }
  if (on_value_info.type != Type::kFP32 || off_value_info.type != Type::kFP32) {
    return absl::UnimplementedError(
        "ML Drift OneHot currently only supports float32 values.");
  }

  LockedBufferSpan<const float> on_lock =
      on_value_info.buffer->Lock().As<const float>();
  float on_value = on_lock.data()[0];
  LockedBufferSpan<const float> off_lock =
      off_value_info.buffer->Lock().As<const float>();
  float off_value = off_lock.data()[0];

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& indices_info,
                              graph::GetInfo(op.inputs[0]));
  int n = 1;
  for (int dim : indices_info.shape) {
    n *= dim;
  }
  int depth = output_info.shape.back();
  auto indices_flat =
      ctx.gpu_model_builder->Reshape(indices, ml_drift::BHWC(n, 1, 1, 1));
  auto out_flat = ctx.gpu_model_builder->AddTensor(
      ml_drift::BHWC(n, 1, 1, depth), out.tensor_desc.GetDataType());

  ml_drift::OneHotAttributes attr;
  attr.on_value = on_value;
  attr.off_value = off_value;

  auto gpu_info = ctx.gpu_model_builder->gpu_info();
  ml_drift::OperationDef op_def = {.src_tensors = {indices_flat.tensor_desc},
                                   .dst_tensors = {out_flat.tensor_desc}};

  auto gpu_op = ml_drift::CreateOneHot(op_def, attr);
  ctx.gpu_model_builder->AddGpuOperation(
      {indices_flat.id}, {out_flat.id},
      std::make_unique<ml_drift::GPUOperation>(std::move(gpu_op)), "one_hot");

  auto out_reshaped =
      ctx.gpu_model_builder->Reshape(out_flat, out.tensor_desc.GetBHWCShape());
  ctx.graph_tensor_to_handle[outputs[0]] = out_reshaped;

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<GatherOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto indices, GetTensorHandle(ctx, op.inputs[1]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const GatherOperation& data,
                              op.As<GatherOperation>());

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto mld_axis,
                              GetMlDriftAxis(input_info.shape, data.axis));

  if (data.batch_dims != 0) {
    return absl::UnimplementedError(
        "Batch dims != 0 is not supported for Gather in ML Drift.");
  }

  auto out = ctx.gpu_model_builder->Gather(input, indices, mld_axis);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<CumsumOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& axis_info,
                              graph::GetInfo(op.inputs[1]));
  ABSL_CHECK(axis_info.buffer != nullptr);
  LockedBufferSpan<const int32_t> axis_lock =
      axis_info.buffer->Lock().As<const int32_t>();
  const int axis = axis_lock.data()[0];
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto mld_axis,
                              GetMlDriftAxis(input_info.shape, axis));
  auto out = ctx.gpu_model_builder->Cumsum(input, mld_axis);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<DepthToSpaceOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const DepthToSpaceOperation& data,
                              op.As<DepthToSpaceOperation>());

  auto out = ctx.gpu_model_builder->DepthToSpace(input, data.block_size);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<ReverseOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& axes_info,
                              graph::GetInfo(op.inputs[1]));
  ABSL_CHECK(axes_info.buffer != nullptr)
      << "Reverse requires constant axes for ML Drift backend.";

  auto axes_data = axes_info.buffer->Lock().As<const int32_t>();
  std::set<ml_drift::Axis> mld_axes;
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));

  for (int i = 0; i < axes_data.size(); ++i) {
    int axis = axes_data.data()[i];
    if (axis < 0) {
      axis += input_info.shape.size();
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(auto mld_axis,
                                GetMlDriftAxis(input_info.shape, axis));
    mld_axes.insert(mld_axis);
  }

  ml_drift::ReverseAttributes attr;
  attr.axes = mld_axes;

  ml_drift::OperationDef op_def = {.src_tensors = {input.tensor_desc},
                                   .dst_tensors = {out.tensor_desc}};

  auto gpu_op = ml_drift::SelectReverse(attr, op_def);
  ctx.gpu_model_builder->AddGpuOperation({input.id}, {out.id},
                                         std::move(gpu_op), "reverse");

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<SumOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& axes_info,
                              graph::GetInfo(op.inputs[1]));
  ABSL_CHECK(axes_info.buffer != nullptr);
  auto axes_data = axes_info.buffer->Lock().As<const int32_t>();
  std::vector<int32_t> axes(axes_data.data(),
                            axes_data.data() + axes_data.size());

  std::set<ml_drift::Axis> mld_axes;
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  for (int axis : axes) {
    if (axis < 0) {
      axis += input_info.shape.size();
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(auto mld_axis,
                                GetMlDriftAxis(input_info.shape, axis));
    mld_axes.insert(mld_axis);
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const SumOperation& data, op.As<SumOperation>());

  auto out = ctx.gpu_model_builder->Reduce(input, ml_drift::Reduce::Type::kSum,
                                           mld_axes);
  if (!data.keep_dims) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& out_info,
                                graph::GetInfo(outputs[0]));
    LRT_TENSOR_ASSIGN_OR_RETURN(auto final_shape_bhwc,
                                ShapeToBHWC(out_info.shape));
    out = ctx.gpu_model_builder->Reshape(out, final_shape_bhwc);
  }
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<ReduceMaxOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const ReduceMaxOperation& data,
                              op.As<ReduceMaxOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& axes_info,
                              graph::GetInfo(op.inputs[1]));
  ABSL_CHECK(axes_info.buffer != nullptr);
  auto axes_data = axes_info.buffer->Lock().As<const int32_t>();
  std::vector<int32_t> axes(axes_data.data(),
                            axes_data.data() + axes_data.size());

  std::set<ml_drift::Axis> mld_axes;
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  for (int axis : axes) {
    if (axis < 0) {
      axis += input_info.shape.size();
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(auto mld_axis,
                                GetMlDriftAxis(input_info.shape, axis));
    mld_axes.insert(mld_axis);
  }

  auto out = ctx.gpu_model_builder->Reduce(
      input, ml_drift::Reduce::Type::kMaximum, mld_axes);
  if (!data.keep_dims) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& out_info,
                                graph::GetInfo(outputs[0]));
    LRT_TENSOR_ASSIGN_OR_RETURN(auto final_shape_bhwc,
                                ShapeToBHWC(out_info.shape));
    out = ctx.gpu_model_builder->Reshape(out, final_shape_bhwc);
  }
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<ArgMaxOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& axis_info,
                              graph::GetInfo(op.inputs[1]));
  if (axis_info.buffer == nullptr) {
    return absl::InvalidArgumentError("ArgMax axis must be a constant tensor.");
  }
  auto axis_data = axis_info.buffer->Lock().As<const int32_t>();
  int32_t axis = axis_data.data()[0];

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  if (axis < 0) {
    axis += input_info.shape.size();
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto mld_axis,
                              GetMlDriftAxis(input_info.shape, axis));

  auto out = ctx.gpu_model_builder->Reduce(
      input, ml_drift::Reduce::Type::kMaximumIndex, {mld_axis});

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& out_info, graph::GetInfo(outputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto final_shape_bhwc,
                              ShapeToBHWC(out_info.shape));
  if (out.tensor_desc.GetBHWCShape() != final_shape_bhwc) {
    out = ctx.gpu_model_builder->Reshape(out, final_shape_bhwc);
  }

  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<MeanOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(const MeanOperation& data,
                              op.As<MeanOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& axes_info,
                              graph::GetInfo(op.inputs[1]));
  ABSL_CHECK(axes_info.buffer != nullptr);
  auto axes_data = axes_info.buffer->Lock().As<const int32_t>();
  std::vector<int32_t> axes(axes_data.data(),
                            axes_data.data() + axes_data.size());

  std::set<ml_drift::Axis> mld_axes;
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  for (int axis : axes) {
    if (axis < 0) {
      axis += input_info.shape.size();
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(auto mld_axis,
                                GetMlDriftAxis(input_info.shape, axis));
    mld_axes.insert(mld_axis);
  }

  auto out = ctx.gpu_model_builder->Reduce(input, ml_drift::Reduce::Type::kMean,
                                           mld_axes);
  if (!data.keep_dims) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& out_info,
                                graph::GetInfo(outputs[0]));
    LRT_TENSOR_ASSIGN_OR_RETURN(auto final_shape_bhwc,
                                ShapeToBHWC(out_info.shape));
    out = ctx.gpu_model_builder->Reshape(out, final_shape_bhwc);
  }
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<SelectOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto condition,
                              GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto t, GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto e, GetTensorHandle(ctx, op.inputs[2]));
  auto out = ctx.gpu_model_builder->SelectV2(condition, t, e);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<SelectV2Operation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto condition,
                              GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto t, GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto e, GetTensorHandle(ctx, op.inputs[2]));
  auto out = ctx.gpu_model_builder->SelectV2(condition, t, e);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<SliceOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& begin_info,
                              graph::GetInfo(op.inputs[1]));
  ABSL_CHECK(begin_info.buffer != nullptr);
  auto begin_data = begin_info.buffer->Lock().As<const int32_t>();
  std::vector<int> begin(begin_data.data(),
                         begin_data.data() + begin_data.size());

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& size_info,
                              graph::GetInfo(op.inputs[2]));
  ABSL_CHECK(size_info.buffer != nullptr);
  auto size_data = size_info.buffer->Lock().As<const int32_t>();
  std::vector<int> size(size_data.data(), size_data.data() + size_data.size());

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  for (int i = 0; i < size.size(); ++i) {
    if (size[i] == -1) {
      size[i] = input_info.shape[i] - begin[i];
    }
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto start_bhwc, ShapeToBHWC(begin, 0));
  std::vector<int> end;
  end.reserve(begin.size());
  for (int i = 0; i < begin.size(); ++i) {
    end.push_back(begin[i] + size[i]);
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto end_bhwc, ShapeToBHWC(end, 1));

  ml_drift::SliceAttributes attr;
  attr.starts = start_bhwc;
  attr.ends = end_bhwc;
  attr.strides = ml_drift::BHWC(1, 1, 1, 1);

  auto out = ctx.gpu_model_builder->StridedSlice(input, attr);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<ConcatenationOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  std::vector<ml_drift::GpuModelBuilder::TensorHandle> input_handles;
  for (const auto& input : op.inputs) {
    LRT_TENSOR_ASSIGN_OR_RETURN(auto handle, GetTensorHandle(ctx, input));
    input_handles.push_back(handle);
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const ConcatenationOperation& data,
                              op.As<ConcatenationOperation>());
  const int axis = data.axis;
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_info,
                              graph::GetInfo(outputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto axis_info,
                              GetMlDriftAxis(output_info.shape, axis));
  auto out = ctx.gpu_model_builder->Concat(input_handles, axis_info);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<PackOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  std::vector<ml_drift::GpuModelBuilder::TensorHandle> reshaped_handles;
  LRT_TENSOR_ASSIGN_OR_RETURN(const PackOperation& data,
                              op.As<PackOperation>());
  for (const auto& input : op.inputs) {
    LRT_TENSOR_ASSIGN_OR_RETURN(auto handle, GetTensorHandle(ctx, input));
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& info, graph::GetInfo(input));
    std::vector<int> new_shape = info.shape;
    new_shape.insert(new_shape.begin() + data.axis, 1);
    LRT_TENSOR_ASSIGN_OR_RETURN(auto new_bhwc, ShapeToBHWC(new_shape));
    reshaped_handles.push_back(
        ctx.gpu_model_builder->Reshape(handle, new_bhwc));
  }

  const int axis = data.axis;
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_info,
                              graph::GetInfo(outputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto axis_info,
                              GetMlDriftAxis(output_info.shape, axis));
  auto out = ctx.gpu_model_builder->Concat(reshaped_handles, axis_info);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<UnpackOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const UnpackOperation& data,
                              op.As<UnpackOperation>());
  const int axis = data.axis;
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  const int size = input_info.shape[axis] / data.num;
  LRT_TENSOR_ASSIGN_OR_RETURN(auto axis_info,
                              GetMlDriftAxis(input_info.shape, axis));

  auto split_outputs = ctx.gpu_model_builder->Split(input, axis_info, size);

  for (int i = 0; i < split_outputs.size(); ++i) {
    ctx.graph_tensor_to_handle.insert({outputs[i], split_outputs[i]});
  }

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<SplitOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));

  LRT_TENSOR_ASSIGN_OR_RETURN(const SplitOperation& data,
                              op.As<SplitOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& axis_info,
                              graph::GetInfo(op.inputs[1]));
  ABSL_CHECK(axis_info.buffer != nullptr);
  LockedBufferSpan<const int32_t> axis_lock =
      axis_info.buffer->Lock().As<const int32_t>();
  const int axis_val = axis_lock.data()[0];

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_graph_info,
                              graph::GetInfo(op.inputs[0]));
  const int split_dim_size = input_graph_info.shape[axis_val];
  const int size = split_dim_size / data.num_splits;

  LRT_TENSOR_ASSIGN_OR_RETURN(auto mld_axis,
                              GetMlDriftAxis(input_graph_info.shape, axis_val));

  auto split_outputs = ctx.gpu_model_builder->Split(input, mld_axis, size);

  for (int i = 0; i < split_outputs.size(); ++i) {
    ctx.graph_tensor_to_handle.insert({outputs[i], split_outputs[i]});
  }

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<DynamicUpdateSliceOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto operand, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto update, GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto start_indices,
                              GetTensorHandle(ctx, op.inputs[2]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));
  auto gpu_info = ctx.gpu_model_builder->gpu_info();
  ml_drift::OperationDef op_def = {
      .src_tensors = {{operand.tensor_desc.GetDataType(),
                       operand.tensor_desc.GetStorageType(),
                       operand.tensor_desc.GetBHWDCShape().b == 1
                           ? ml_drift::Layout::kHWC
                           : ml_drift::Layout::kBHWC},
                      {update.tensor_desc.GetDataType(),
                       update.tensor_desc.GetStorageType(),
                       update.tensor_desc.GetBHWDCShape().b == 1
                           ? ml_drift::Layout::kHWC
                           : ml_drift::Layout::kBHWC},
                      {start_indices.tensor_desc.GetDataType(),
                       start_indices.tensor_desc.GetStorageType(),
                       start_indices.tensor_desc.GetBHWDCShape().b == 1
                           ? ml_drift::Layout::kHWC
                           : ml_drift::Layout::kBHWC}},
      .dst_tensors = {
          {out.tensor_desc.GetDataType(), out.tensor_desc.GetStorageType(),
           out.tensor_desc.GetBHWDCShape().b == 1 ? ml_drift::Layout::kHWC
                                                  : ml_drift::Layout::kBHWC}}};
  auto dynamic_update_slice =
      ml_drift::SelectDynamicUpdateSlice(op_def, gpu_info);
  ctx.gpu_model_builder->AddGpuOperation(
      {operand.id, update.id, start_indices.id}, {out.id},
      std::move(dynamic_update_slice), "dynamic_update_slice");

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<EmbeddingLookupOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  ml_drift::DataType float_type = ctx.default_float_type;
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  auto ids_or =
      GetTensorHandle(ctx, op.inputs[0], /*create_if_not_found=*/false);
  ml_drift::GpuModelBuilder::TensorHandle ids;
  int batch = 1;
  int seq_len = 1;
  if (!ids_or.ok()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& ids_info,
                                graph::GetInfo(op.inputs[0]));
    batch = ids_info.shape.size() > 1 ? ids_info.shape[0] : 1;
    seq_len = ids_info.shape.size() > 1 ? ids_info.shape[1] : ids_info.shape[0];
    // ml drift requires the context length on the third dimension.
    ml_drift::BHWC ids_bhwc(batch, 1, seq_len, 1);
    ml_drift::Layout ids_layout =
        batch == 1 ? ml_drift::Layout::kHWC : ml_drift::Layout::kBHWC;
    LRT_TENSOR_ASSIGN_OR_RETURN(auto ids_type,
                                GetMlDriftDataType(ids_info.type, float_type));
    ml_drift::TensorDescriptor ids_tensor_desc(
        ids_type, ctx.gpu_model_builder->default_storage(), ids_layout);
    ids_tensor_desc.SetBHWCShape(ids_bhwc);
    ids = ctx.gpu_model_builder->AddTensor(ids_tensor_desc);
    ctx.graph_tensor_to_handle.insert({op.inputs[0], ids});
  } else {
    ids = *ids_or;
    auto ids_shape = ids.tensor_desc.GetBHWCShape();
    batch = ids_shape.b;
    seq_len = ids_shape.w;
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto value,
      GetTensorHandle(ctx, op.inputs[1], /*create_if_not_found=*/false,
                      /*create_linear_tensor=*/true,
                      /*force_buffer_storage=*/true));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& value_info,
                              graph::GetInfo(op.inputs[1]));

  // Manually construct output shape: BHWC(batch, 1, seq_len, emb_dim)
  LRT_TENSOR_ASSIGN_OR_RETURN(ml_drift::OHWI weights_ohwi,
                              ShapeToOHWI(value_info.shape));
  ml_drift::BHWC new_shape(batch, 1, seq_len, weights_ohwi.i);
  auto out = ctx.gpu_model_builder->AddTensor(new_shape, float_type);

  bool is_quantized = IsQuantized(value_info.type);
  if (is_quantized) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        (auto [scale_handle, zero_point_handle, scale_zp_shape]),
        CreateScaleAndZeroPointToFCTensor(ctx, op.inputs[1], float_type));

    ml_drift::WeightsDescription weights_desc;
    if (value_info.type == Type::kI8) {
      weights_desc =
          ctx.gpu_model_builder->GetFullyConnectedInt8WeightsDesc(weights_ohwi);
    } else if (value_info.type == Type::kI4) {
      weights_desc =
          ctx.gpu_model_builder->GetFullyConnectedInt4WeightsDesc(weights_ohwi);
    } else if (value_info.type == Type::kI2) {
      weights_desc =
          ctx.gpu_model_builder->GetFullyConnectedInt2WeightsDesc(weights_ohwi);
    } else {
      return absl::UnimplementedError(
          absl::StrCat("Unsupported quantized type for EmbeddingLookup: ",
                       ToString(value_info.type)));
    }
    const ml_drift::GpuModelBuilder::Weights external_weights =
        ml_drift::CreateExternalWeights(
            value, weights_desc, weights_ohwi, scale_zp_shape, &scale_handle,
            zero_point_handle.has_value() ? &(*zero_point_handle) : nullptr);
    out = ctx.gpu_model_builder->EmbeddingLookup(
        ids, external_weights, float_type, ml_drift::Axis::kWidth);
    ctx.graph_tensor_to_handle.insert({outputs[0], out});
    return CheckGpuOpOk(ctx, op);
  }

  ml_drift::WeightsDescription weights_desc =
      ctx.gpu_model_builder->GetFullyConnectedWeightsDesc(float_type,
                                                          weights_ohwi);

  const ml_drift::TensorDescriptor* scale_desc = nullptr;
  const ml_drift::TensorDescriptor* zero_point_desc = nullptr;

  auto gpu_op = ml_drift::CreateEmbeddingLookupExternalWeights(
      ids.tensor_desc, out.tensor_desc, value.tensor_desc, weights_desc,
      weights_ohwi, scale_desc, zero_point_desc, ml_drift::Axis::kWidth);

  std::vector<ml_drift::ValueId> src_ids;
  src_ids.reserve(2);
  src_ids.push_back(ids.id);
  src_ids.push_back(value.id);
  gpu_op.read_size_ = ids.tensor_desc.GetMemorySizeInBytes();
  gpu_op.read_size_ += out.tensor_desc.GetMemorySizeInBytes() /
                       SizeInBitsOf(float_type) *
                       SizeInBitsOf(weights_desc.type);

  ctx.gpu_model_builder->AddGpuOperation(
      src_ids, {out.id},
      std::make_unique<ml_drift::GPUOperation>(std::move(gpu_op)),
      "embedding_lookup");

  ctx.graph_tensor_to_handle.insert({outputs[0], out});

  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<TileOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& multipler,
                              graph::GetInfo(op.inputs[1]));
  auto multiplier_data = multipler.buffer->Lock().As<const int32_t>();
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  const auto& input_shape = input_info.shape;
  bool needs_tiling = false;
  for (int i = 0; i < input_shape.size(); ++i) {
    if (multiplier_data.data()[i] > 1) {
      needs_tiling = true;
      break;
    }
  }
  if (!needs_tiling) {
    // no tiling needed, just return the input.
    auto out = input;
    ctx.graph_tensor_to_handle.insert({outputs[0], out});
    return CheckGpuOpOk(ctx, op);
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_info,
                              graph::GetInfo(outputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto final_shape_bhwc,
                              ShapeToBHWC(output_info.shape));
  auto out = ctx.gpu_model_builder->Tile(input, final_shape_bhwc);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

}  // namespace graph
}  // namespace litert::tensor
