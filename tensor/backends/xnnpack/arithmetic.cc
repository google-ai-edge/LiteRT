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

#include "tensor/backends/xnnpack/arithmetic.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "xnnpack.h"  // from @XNNPACK
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/arithmetic_graph.h"
#include "tensor/backends/common_nnpack/utils.h"
#include "tensor/backends/xnnpack/conversion.h"
#include "tensor/backends/xnnpack/utils.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/type_id.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::graph {

namespace {

struct BinaryIOIds {
  uint32_t lhs;
  uint32_t rhs;
  uint32_t output;
};

struct UnaryIOIds {
  uint32_t input;
  uint32_t output;
};

absl::StatusOr<uint32_t> DynamicallyQuantizeInput(
    XnnpackBuildContext& ctx, uint32_t input_id,
    const graph::TensorInformation& input_info) {
  if (auto it = ctx.qdint8_cache().find(input_id);
      it != ctx.qdint8_cache().end()) {
    return it->second;
  }
  uint32_t qd_id = XNN_INVALID_VALUE_ID;
  std::vector<size_t> dims(input_info.shape.begin(), input_info.shape.end());
  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_dynamically_quantized_tensor_value(
      ctx.subgraph(), xnn_datatype_qdint8, dims.size(),
      /*num_nonbatch_dims=*/1, dims.data(), XNN_INVALID_VALUE_ID, 0, &qd_id))
      << "Could not define dynamically quantized tensor.";
  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_unary(
      ctx.subgraph(), xnn_unary_convert, /*params=*/nullptr, input_id, qd_id,
      /*flags=*/0))
      << "Could not define convert node for dynamic quantization.";
  ctx.qdint8_cache()[input_id] = qd_id;
  return qd_id;
}

// Returns whether a batch matmul can be lowered to an XNNPACK fully connected
// operator.
bool CanLowerBatchMatMulToFullyConnected(const graph::TensorInformation& rhs,
                                         const BatchMatMulOperation& op_data) {
  if (rhs.shape.size() != 2 || op_data.adj_x || !op_data.adj_y ||
      rhs.quantization == nullptr || rhs.buffer == nullptr) {
    return false;
  }
  if (rhs.quantization->IsA(internal::TypeId::Get<BlockwiseQuantization>())) {
    return true;
  }
  auto pcq = rhs.quantization->As<const PerChannelAffineQuantization>();
  if (!pcq.ok() || pcq->quantized_dimension != 0) {
    return false;
  }
  // Int2 values are always channelwise quantized with their zero points;
  // unsigned 4-bit weights use zero_point == 8 (validated in conversion.cc).
  if (rhs.type == Type::kI2 || rhs.type == Type::kU4) {
    return true;
  }
  // Int8 values with a single scale are quantized per tensor.
  if (rhs.type == Type::kI8 && pcq->scales.size() == 1) {
    return false;
  }
  // Non-zero (integer or float) zero points dequantize the values to floats.
  return pcq->zero_points.IsSymmetric();
}

absl::StatusOr<BinaryIOIds> PrepareBinaryIO(const Operation& op,
                                            XnnpackBuildContext& ctx,
                                            absl::string_view op_name) {
  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects two inputs", op_name));
  }
  const graph::Tensor& lhs = op.inputs[0];
  const graph::Tensor& rhs = op.inputs[1];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t lhs_id, ctx.DefineValue(lhs));
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t rhs_id, ctx.DefineValue(rhs));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  return BinaryIOIds{lhs_id, rhs_id, output_id};
}

absl::StatusOr<xnn_binary_params> BuildBinaryParams(FusedActivation activation,
                                                    absl::string_view op_name) {
  auto bounds = GetActivationBounds(activation);
  xnn_binary_params params;
  params.output_min = bounds.min;
  params.output_max = bounds.max;
  return params;
}

absl::Status AddBinaryNode(xnn_binary_operator op_type, const BinaryIOIds& io,
                           const xnn_binary_params& params,
                           XnnpackBuildContext& ctx,
                           absl::string_view op_name) {
  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_binary(ctx.subgraph(), op_type, &params,
                                               io.lhs, io.rhs, io.output,
                                               /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::StatusOr<UnaryIOIds> PrepareUnaryIO(const Operation& op,
                                          XnnpackBuildContext& ctx,
                                          absl::string_view op_name) {
  if (op.inputs.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects one input", op_name));
  }
  const graph::Tensor& input = op.inputs[0];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  return UnaryIOIds{input_id, output_id};
}

absl::Status AddUnaryNode(xnn_unary_operator op_type, const UnaryIOIds& io,
                          XnnpackBuildContext& ctx, absl::string_view op_name,
                          const xnn_unary_params* params = nullptr) {
  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_unary(ctx.subgraph(), op_type, params,
                                              io.input, io.output,
                                              /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

}  // namespace

absl::Status OpMixin<AddOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();

  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareBinaryIO(op, ctx, op_name));
  LRT_TENSOR_ASSIGN_OR_RETURN(const AddOperation& op_data,
                              op.As<AddOperation>());
  FusedActivation activation = op_data.activation;
  LRT_TENSOR_ASSIGN_OR_RETURN(auto params,
                              BuildBinaryParams(activation, op_name));
  return AddBinaryNode(xnn_binary_add, io, params, ctx, op_name);
}

absl::Status OpMixin<MulOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareBinaryIO(op, ctx, op_name));
  LRT_TENSOR_ASSIGN_OR_RETURN(const MulOperation& op_data,
                              op.As<MulOperation>());
  FusedActivation activation = op_data.activation;
  LRT_TENSOR_ASSIGN_OR_RETURN(auto params,
                              BuildBinaryParams(activation, op_name));
  return AddBinaryNode(xnn_binary_multiply, io, params, ctx, op_name);
}

absl::Status OpMixin<SubOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareBinaryIO(op, ctx, op_name));
  LRT_TENSOR_ASSIGN_OR_RETURN(const SubOperation& op_data,
                              op.As<SubOperation>());
  FusedActivation activation = op_data.activation;
  LRT_TENSOR_ASSIGN_OR_RETURN(auto params,
                              BuildBinaryParams(activation, op_name));
  return AddBinaryNode(xnn_binary_subtract, io, params, ctx, op_name);
}

absl::Status OpMixin<DivOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareBinaryIO(op, ctx, op_name));
  LRT_TENSOR_ASSIGN_OR_RETURN(const DivOperation& op_data,
                              op.As<DivOperation>());
  FusedActivation activation = op_data.activation;
  LRT_TENSOR_ASSIGN_OR_RETURN(auto params,
                              BuildBinaryParams(activation, op_name));
  return AddBinaryNode(xnn_binary_divide, io, params, ctx, op_name);
}

absl::Status OpMixin<MaximumOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareBinaryIO(op, ctx, op_name));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto params,
                              BuildBinaryParams(kActNone, op_name));
  return AddBinaryNode(xnn_binary_maximum, io, params, ctx, op_name);
}

absl::Status OpMixin<MinimumOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareBinaryIO(op, ctx, op_name));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto params,
                              BuildBinaryParams(kActNone, op_name));
  return AddBinaryNode(xnn_binary_minimum, io, params, ctx, op_name);
}

absl::Status OpMixin<PowOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareBinaryIO(op, ctx, op_name));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto params,
                              BuildBinaryParams(kActNone, op_name));
  return AddBinaryNode(xnn_binary_pow, io, params, ctx, op_name);
}

absl::Status OpMixin<AbsOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_abs, io, ctx, op_name);
}

absl::Status OpMixin<ReluOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  xnn_unary_params params{};
  params.clamp.min = 0.0f;
  params.clamp.max = std::numeric_limits<float>::infinity();
  return AddUnaryNode(xnn_unary_clamp, io, ctx, op_name, &params);
}

absl::Status OpMixin<Relu6Operation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  xnn_unary_params params{};
  params.clamp.min = 0.0f;
  params.clamp.max = 6.0f;
  return AddUnaryNode(xnn_unary_clamp, io, ctx, op_name, &params);
}

absl::Status OpMixin<LeakyReluOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  LRT_TENSOR_ASSIGN_OR_RETURN(const LeakyReluOperation& data,
                              op.As<LeakyReluOperation>());
  xnn_unary_params params{};
  params.leaky_relu.negative_slope = data.alpha;
  return AddUnaryNode(xnn_unary_leaky_relu, io, ctx, op_name, &params);
}

absl::Status OpMixin<ClampOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  LRT_TENSOR_ASSIGN_OR_RETURN(const ClampOperation& data,
                              op.As<ClampOperation>());
  // A standalone `xnn_unary_clamp` is fused into the producer's output bounds
  // by XNNPACK's subgraph optimizer when the producer supports them.
  xnn_unary_params params{};
  params.clamp.min = data.min;
  params.clamp.max = data.max;
  return AddUnaryNode(xnn_unary_clamp, io, ctx, op_name, &params);
}

absl::Status OpMixin<EluOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  xnn_unary_params params{};
  params.elu.alpha = 1.0f;
  return AddUnaryNode(xnn_unary_elu, io, ctx, op_name, &params);
}

absl::Status OpMixin<HardSwishOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_hardswish, io, ctx, op_name);
}

absl::Status OpMixin<PReluOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareBinaryIO(op, ctx, op_name));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto params,
                              BuildBinaryParams(kActNone, op_name));
  return AddBinaryNode(xnn_binary_prelu, io, params, ctx, op_name);
}

absl::Status OpMixin<L2NormalizationOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  return absl::UnimplementedError(
      "L2Normalization is not supported in XNNPACK.");
}

absl::Status OpMixin<SquareOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_square, io, ctx, op_name);
}

absl::Status OpMixin<RsqrtOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_reciprocal_square_root, io, ctx, op_name);
}

absl::Status OpMixin<SqrtOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_square_root, io, ctx, op_name);
}

absl::Status OpMixin<ExpOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_exp, io, ctx, op_name);
}

absl::Status OpMixin<LogOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_log, io, ctx, op_name);
}

absl::Status OpMixin<CeilOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_ceiling, io, ctx, op_name);
}

absl::Status OpMixin<FloorOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_floor, io, ctx, op_name);
}

absl::Status OpMixin<SignOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_sign, io, ctx, op_name);
}

absl::Status OpMixin<RoundOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_bankers_rounding, io, ctx, op_name);
}

absl::Status OpMixin<NegOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_negate, io, ctx, op_name);
}

absl::Status OpMixin<TanhOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_tanh, io, ctx, op_name);
}

absl::Status OpMixin<LogisticOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_sigmoid, io, ctx, op_name);
}

absl::Status OpMixin<CosOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_cosine, io, ctx, op_name);
}

absl::Status OpMixin<CastOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_convert, io, ctx, op_name);
}

absl::Status OpMixin<DequantizeOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_convert, io, ctx, op_name);
}

absl::Status OpMixin<SinOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  return AddUnaryNode(xnn_unary_sine, io, ctx, op_name);
}

absl::Status OpMixin<GeluOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  LRT_TENSOR_ASSIGN_OR_RETURN(const GeluOperation& op_data,
                              op.As<GeluOperation>());
  bool approximate = op_data.approximate;
  const xnn_unary_operator op_type =
      approximate ? xnn_unary_approxgelu : xnn_unary_gelu;
  return AddUnaryNode(op_type, io, ctx, op_name);
}

absl::Status OpMixin<SoftmaxOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(const SoftmaxOperation& op_data,
                              op.As<SoftmaxOperation>());
  float beta_value = op_data.beta;
  if (beta_value != 1.0f) {
    return absl::UnimplementedError(absl::StrFormat(
        "%s: XNNPACK softmax only supports beta == 1", op_name));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  LRT_TENSOR_RETURN_IF_ERROR(
      xnn_define_softmax(ctx.subgraph(), io.input, io.output, /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<AveragePool2DOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "AveragePool2D";
  LRT_TENSOR_ASSIGN_OR_RETURN(const AveragePool2DOperation& op_data,
                              op.As<AveragePool2DOperation>());
  if (op.inputs.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 1 input", op_name));
  }
  const graph::Tensor& input = op.inputs[0];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info, graph::GetInfo(input));

  if (input_info.shape.size() < 3) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: input tensor must be at least rank 3. Got rank %d",
                        op_name, input_info.shape.size()));
  }
  const int input_h = input_info.shape[1];
  const int input_w = input_info.shape[2];
  const int filter_h = op_data.filter_height;
  const int filter_w = op_data.filter_width;
  const int stride_h = op_data.stride_h;
  const int stride_w = op_data.stride_w;

  LRT_TENSOR_ASSIGN_OR_RETURN(
      const auto pad,
      ComputePadding(op_data.padding, input_h, input_w, filter_h, filter_w,
                     stride_h, stride_w, /*dilation_h=*/1, /*dilation_w=*/1));

  FusedActivation activation = op_data.activation;
  auto bounds = GetActivationBounds(activation);

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_average_pooling_2d(
      ctx.subgraph(), pad.top, pad.right, pad.bottom, pad.left, filter_h,
      filter_w, stride_h, stride_w, bounds.min, bounds.max, input_id, output_id,
      /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<MaxPool2DOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "MaxPool2D";
  LRT_TENSOR_ASSIGN_OR_RETURN(const MaxPool2DOperation& op_data,
                              op.As<MaxPool2DOperation>());
  if (op.inputs.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 1 input", op_name));
  }
  const graph::Tensor& input = op.inputs[0];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info, graph::GetInfo(input));

  if (input_info.shape.size() < 3) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: input tensor must be at least rank 3. Got rank %d",
                        op_name, input_info.shape.size()));
  }
  const int input_h = input_info.shape[1];
  const int input_w = input_info.shape[2];
  const int filter_h = op_data.filter_height;
  const int filter_w = op_data.filter_width;
  const int stride_h = op_data.stride_h;
  const int stride_w = op_data.stride_w;

  LRT_TENSOR_ASSIGN_OR_RETURN(
      const auto pad,
      ComputePadding(op_data.padding, input_h, input_w, filter_h, filter_w,
                     stride_h, stride_w, /*dilation_h=*/1, /*dilation_w=*/1));

  FusedActivation activation = op_data.activation;
  auto bounds = GetActivationBounds(activation);

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_max_pooling_2d(
      ctx.subgraph(), pad.top, pad.right, pad.bottom, pad.left, filter_h,
      filter_w, stride_h, stride_w, /*dilation_height=*/1, /*dilation_width=*/1,
      bounds.min, bounds.max, input_id, output_id, /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<Conv2DOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "Conv2D";
  LRT_TENSOR_ASSIGN_OR_RETURN(const Conv2DOperation& op_data,
                              op.As<Conv2DOperation>());
  if (op.inputs.size() < 2 || op.inputs.size() > 3) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s expects 2 or 3 op.inputs (input, filter[, bias])", op_name));
  }
  const graph::Tensor& input = op.inputs[0];
  const graph::Tensor& filter = op.inputs[1];
  const graph::Tensor* bias = op.inputs.size() == 3 ? &op.inputs[2] : nullptr;

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info, graph::GetInfo(input));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& filter_info, graph::GetInfo(filter));
  // XNNPACK only packs the filter and bias, and stops reading their host data,
  // when both are static.
  const bool weights_and_bias_static =
      ctx.IsStaticConstant(filter) &&
      (bias == nullptr || ctx.IsStaticConstant(*bias));

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t filter_id,
                              weights_and_bias_static
                                  ? ctx.DefinePackedWeightValue(filter)
                                  : ctx.DefineValue(filter));
  ctx.MarkFcWeightUsageAmbiguous(filter);
  uint32_t bias_id = XNN_INVALID_VALUE_ID;
  if (bias != nullptr) {
    LRT_TENSOR_ASSIGN_OR_RETURN(bias_id,
                                weights_and_bias_static
                                    ? ctx.DefinePackedWeightValue(*bias)
                                    : ctx.DefineValue(*bias));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  if (input_info.shape.size() != 4 || filter_info.shape.size() != 4) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s: input and filter tensors must be rank 4. Got input rank %d, "
        "filter rank %d",
        op_name, input_info.shape.size(), filter_info.shape.size()));
  }
  // The 0th dimension is always the batch dimension in the tensor API (BHWC).
  const int input_h = input_info.shape[1];
  const int input_w = input_info.shape[2];
  const int filter_h = filter_info.shape[1];
  const int filter_w = filter_info.shape[2];
  const int stride_h = op_data.stride_h;
  const int stride_w = op_data.stride_w;
  const int dilation_h = op_data.dilation_h_factor;
  const int dilation_w = op_data.dilation_w_factor;

  LRT_TENSOR_ASSIGN_OR_RETURN(
      const auto pad,
      ComputePadding(op_data.padding, input_h, input_w, filter_h, filter_w,
                     stride_h, stride_w, dilation_h, dilation_w));

  const size_t group_input_channels = filter_info.shape[3];
  const size_t group_output_channels = filter_info.shape[0];

  FusedActivation activation = op_data.activation;
  auto bounds = GetActivationBounds(activation);

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_convolution_2d(
      ctx.subgraph(), pad.top, pad.right, pad.bottom, pad.left, filter_h,
      filter_w, stride_h, stride_w, dilation_h, dilation_w,
      /*groups=*/1, group_input_channels, group_output_channels, bounds.min,
      bounds.max, input_id, filter_id, bias_id, output_id, /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<DepthwiseConv2DOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "DepthwiseConv2D";
  LRT_TENSOR_ASSIGN_OR_RETURN(const DepthwiseConv2DOperation& op_data,
                              op.As<DepthwiseConv2DOperation>());
  if (op.inputs.size() < 2 || op.inputs.size() > 3) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s expects 2 or 3 op.inputs (input, filter[, bias])", op_name));
  }
  const graph::Tensor& input = op.inputs[0];
  const graph::Tensor& filter = op.inputs[1];
  const graph::Tensor* bias = op.inputs.size() == 3 ? &op.inputs[2] : nullptr;

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info, graph::GetInfo(input));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& filter_info, graph::GetInfo(filter));
  // XNNPACK only packs the filter and bias, and stops reading their host data,
  // when both are static.
  const bool weights_and_bias_static =
      ctx.IsStaticConstant(filter) &&
      (bias == nullptr || ctx.IsStaticConstant(*bias));

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t filter_id,
                              weights_and_bias_static
                                  ? ctx.DefinePackedWeightValue(filter)
                                  : ctx.DefineValue(filter));
  ctx.MarkFcWeightUsageAmbiguous(filter);
  uint32_t bias_id = XNN_INVALID_VALUE_ID;
  if (bias != nullptr) {
    LRT_TENSOR_ASSIGN_OR_RETURN(bias_id,
                                weights_and_bias_static
                                    ? ctx.DefinePackedWeightValue(*bias)
                                    : ctx.DefineValue(*bias));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  if (input_info.shape.size() != 4 || filter_info.shape.size() != 4) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s: input and filter tensors must be rank 4. Got input rank %d, "
        "filter rank %d",
        op_name, input_info.shape.size(), filter_info.shape.size()));
  }
  const int input_h = input_info.shape[1];
  const int input_w = input_info.shape[2];
  const int filter_h = filter_info.shape[1];
  const int filter_w = filter_info.shape[2];
  const int stride_h = op_data.stride_h;
  const int stride_w = op_data.stride_w;
  const int dilation_h = op_data.dilation_h_factor;
  const int dilation_w = op_data.dilation_w_factor;

  LRT_TENSOR_ASSIGN_OR_RETURN(
      const auto pad,
      ComputePadding(op_data.padding, input_h, input_w, filter_h, filter_w,
                     stride_h, stride_w, dilation_h, dilation_w));

  const size_t input_channels = input_info.shape[3];
  const int depth_multiplier = op_data.depth_multiplier;

  if (filter_info.shape[3] != input_channels * depth_multiplier) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s filter channels (%d) != input_channels (%d) * "
        "depth_multiplier (%d)",
        op_name, filter_info.shape[3], input_channels, depth_multiplier));
  }

  auto bounds = GetActivationBounds(op_data.activation);

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_depthwise_convolution_2d(
      ctx.subgraph(), pad.top, pad.right, pad.bottom, pad.left, filter_h,
      filter_w, stride_h, stride_w, dilation_h, dilation_w, depth_multiplier,
      input_channels, bounds.min, bounds.max, input_id, filter_id, bias_id,
      output_id, /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<FullyConnectedOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(const FullyConnectedOperation& op_data,
                              op.As<FullyConnectedOperation>());
  if (op.inputs.size() < 2 || op.inputs.size() > 3) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s expects 2 or 3 op.inputs (input, weights[, bias])", op_name));
  }
  const graph::Tensor& input = op.inputs[0];
  const graph::Tensor& weights = op.inputs[1];
  const graph::Tensor* bias = op.inputs.size() == 3 ? &op.inputs[2] : nullptr;

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));
  uint32_t fc_input_id = input_id;

  auto weights_info = graph::GetInfo(weights);
  auto input_info = graph::GetInfo(input);
  bool weights_are_quantized = false;
  if (weights_info.ok() && weights_info->quantization &&
      (weights_info->type == Type::kI8 || weights_info->type == Type::kI4 ||
       weights_info->type == Type::kU4 || weights_info->type == Type::kI2)) {
    if (auto pcq =
            weights_info->quantization->As<PerChannelAffineQuantization>();
        pcq.ok()) {
      weights_are_quantized = weights_info->type == Type::kI2 ||
                              weights_info->type == Type::kU4 ||
                              pcq->zero_points.IsSymmetric();
    } else {
      weights_are_quantized = true;
    }
  }

  // XNNPACK's fully connected operator only takes channelwise quantized weights
  // with a float input, so per-tensor quantized int8 weights are defined as
  // channelwise quantized weights with the same scale for each channel. Int4
  // and int2 values are always defined as channelwise quantized values.
  bool per_tensor_weights = false;
  if (weights_info.ok() && weights_info->quantization &&
      weights_info->type == Type::kI8 && input_info.ok() &&
      input_info->quantization == nullptr) {
    auto pcq = weights_info->quantization->As<PerChannelAffineQuantization>();
    // Non-integer float zero points are dequantized when the weights are
    // defined.
    per_tensor_weights = pcq.ok() && pcq->scales.size() == 1 &&
                         pcq->zero_points.size() <= 1 &&
                         pcq->zero_points.Scalar<int32_t>().ok();
  }

  if (weights_are_quantized && input_info.ok() &&
      input_info->type == Type::kFP32) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        fc_input_id, DynamicallyQuantizeInput(ctx, input_id, *input_info));
  }

  const bool weights_static = ctx.IsStaticConstant(weights);
  const bool bias_static = bias == nullptr || ctx.IsStaticConstant(*bias);
  // XNNPACK only packs the weights and bias, and stops reading their host
  // data, when both are static.
  const bool weights_and_bias_static = weights_static && bias_static;

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& output_info,
                              graph::GetInfo(output));

  bool has_dynamic_bias = false;
  uint32_t bias_id = XNN_INVALID_VALUE_ID;
  if (bias != nullptr) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        std::shared_ptr<graph::Operation> bias_producer,
        graph::GetProducer(*bias));
    LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& bias_info,
                                graph::GetInfo(*bias));
    has_dynamic_bias =
        (bias_producer != nullptr || bias_info.buffer == nullptr);
    LRT_TENSOR_ASSIGN_OR_RETURN(bias_id,
                                weights_and_bias_static
                                    ? ctx.DefinePackedWeightValue(*bias)
                                    : ctx.DefineValue(*bias));
  }

  uint32_t weights_id = XNN_INVALID_VALUE_ID;
  if (per_tensor_weights) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        weights_id,
        ctx.DefinePerTensorQuantizedWeightsAsChannelwise(
            weights, weights_and_bias_static
                         ? XnnpackBuildContext::WeightRetention::kPackedOnly
                         : XnnpackBuildContext::WeightRetention::kRuntimeRead));
  } else if (has_dynamic_bias) {
    // XNNPACK's dynamic-bias FC path bypasses `weights_cache->look_up`, so
    // weights must always be materialized rather than defined as a sentinel.
    LRT_TENSOR_ASSIGN_OR_RETURN(weights_id, ctx.DefineValue(weights));
    ctx.MarkFcWeightUsageAmbiguous(weights);
  } else {
    XnnFcWeightContext fc_ctx;
    fc_ctx.bias = bias;
    fc_ctx.input_type = input_info.ok() ? input_info->type : Type::kUnknown;
    fc_ctx.output_type = output_info.type;
    fc_ctx.input_is_quantized =
        input_info.ok() && input_info->quantization != nullptr;
    fc_ctx.output_is_quantized = output_info.quantization != nullptr;
    fc_ctx.activation = op_data.activation;
    fc_ctx.asymmetric_quantize_inputs = op_data.asymmetric_quantize_inputs;
    fc_ctx.weights_format = op_data.weights_format;
    LRT_TENSOR_ASSIGN_OR_RETURN(
        weights_id, ctx.DefineFullyConnectedWeights(weights, fc_ctx));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));
  FusedActivation activation = op_data.activation;
  auto bounds = GetActivationBounds(activation);

  LRT_TENSOR_RETURN_IF_ERROR(
      xnn_define_fully_connected(ctx.subgraph(), bounds.min, bounds.max,
                                 fc_input_id, weights_id, bias_id, output_id,
                                 /*flags=*/0))
      << "xnn_define_fully_connected failed";
  return absl::OkStatus();
}

absl::Status OpMixin<BatchMatMulOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "BatchMatMul";
  LRT_TENSOR_ASSIGN_OR_RETURN(const BatchMatMulOperation& op_data,
                              op.As<BatchMatMulOperation>());

  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 2 inputs", op_name));
  }
  // `xnn_define_batch_matrix_multiply` ignores `XNN_FLAG_TRANSPOSE_A`.
  if (op_data.adj_x) {
    return absl::UnimplementedError(
        absl::StrFormat("%s with adj_x is not supported", op_name));
  }

  const graph::Tensor& input1 = op.inputs[0];
  const graph::Tensor& input2 = op.inputs[1];

  // XNNPACK's batch matmul only takes per-channel int8 quantized right-hand
  // sides, but its fully connected operator also takes int4 and blockwise ones.
  // If input2 is 2D, and adj_y is true (which means shape is [OC, IC]), we can
  // lower this to FullyConnected in XNNPACK.
  LRT_TENSOR_ASSIGN_OR_RETURN(auto info1, graph::GetInfo(input1));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto info2, graph::GetInfo(input2));
  const bool lower_to_fully_connected =
      CanLowerBatchMatMulToFullyConnected(info2, op_data) &&
      ctx.IsStaticConstant(input2);
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input1_id, ctx.DefineValue(input1));
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input2_id,
                              lower_to_fully_connected
                                  ? ctx.DefinePackedWeightValue(input2)
                                  : ctx.DefineValue(input2));
  // Both lowered `FullyConnected` and native `BatchMatMul` can insert static
  // `input2` into XNNPACK's `weights_cache` (with `bias = nullptr`), so mark
  // `input2` ambiguous to avoid falsely promoting an FC entry sharing `input2`.
  ctx.MarkFcWeightUsageAmbiguous(input2);

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  if (lower_to_fully_connected) {
    uint32_t fc_input1_id = input1_id;
    if (info1.type == Type::kFP32) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          fc_input1_id, DynamicallyQuantizeInput(ctx, input1_id, info1));
    }
    const float output_min = -std::numeric_limits<float>::infinity();
    const float output_max = std::numeric_limits<float>::infinity();
    LRT_TENSOR_RETURN_IF_ERROR(xnn_define_fully_connected(
        ctx.subgraph(), output_min, output_max, fc_input1_id, input2_id,
        /*bias_id=*/XNN_INVALID_VALUE_ID, output_id, /*flags=*/0))
        << "xnn_define_fully_connected failed (lowered from BatchMatMul)";
    return absl::OkStatus();
  }

  uint32_t flags = 0;
  if (op_data.adj_y) {
    flags |= XNN_FLAG_TRANSPOSE_B;
  }

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_batch_matrix_multiply(
      ctx.subgraph(), input1_id, input2_id, output_id, flags))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<TransposeOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "Transpose";

  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 2 inputs (input, perm)", op_name));
  }

  const graph::Tensor& input = op.inputs[0];
  const graph::Tensor& perm_tensor = op.inputs[1];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));
  if (auto input_info = graph::GetInfo(input);
      input_info.ok() && input_info->buffer != nullptr &&
      input_info->shape.size() == 2) {
    // XNNPACK's `optimize_common_subgraphs_gemm_rhs_transpose` can fold
    // `Transpose(w, [1, 0]) -> FC/BMM` to read `w` directly with a flipped
    // `cache_seed`.
    ctx.MarkFcWeightUsageAmbiguous(input);
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  // Get permutation from const tensor
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& perm_info,
                              graph::GetInfo(perm_tensor));
  if (perm_info.type != Type::kI32) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: permutation must be int32. Got type id %d.",
                        op_name, static_cast<int>(perm_info.type)));
  }
  if (perm_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: permutation must be a constant tensor", op_name));
  }
  auto locked = perm_info.buffer->Lock();
  const int32_t* perm_data = reinterpret_cast<const int32_t*>(locked.data());
  if (locked.size() % sizeof(int32_t) != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s: permutation buffer size (%d) is not a multiple of int32 size",
        op_name, locked.size()));
  }
  size_t num_dims = locked.size() / sizeof(int32_t);

  std::vector<size_t> perm(num_dims);
  std::copy(perm_data, perm_data + num_dims, perm.begin());

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_static_transpose(
      ctx.subgraph(), num_dims, perm.data(), input_id, output_id, /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<MeanOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "Mean";
  LRT_TENSOR_ASSIGN_OR_RETURN(const MeanOperation& op_data,
                              op.As<MeanOperation>());

  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 2 inputs (input, axes)", op_name));
  }

  const graph::Tensor& input = op.inputs[0];
  const graph::Tensor& axes_tensor = op.inputs[1];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  // Get reduction axes from const tensor
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& axes_info,
                              graph::GetInfo(axes_tensor));
  if (axes_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: axes must be a constant tensor", op_name));
  }
  LockedBufferSpan<const int32_t> axes_data =
      axes_info.buffer->Lock().As<const int32_t>();
  if (axes_info.shape.empty()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: axes tensor must not be a 0D scalar", op_name));
  }
  const size_t num_axes = axes_info.shape[0];
  const std::vector<int64_t> axes(axes_data.begin(), axes_data.end());
  // Set XNN_FLAG_KEEP_DIMS if keep_dims is true
  const uint32_t flags = op_data.keep_dims ? XNN_FLAG_KEEP_DIMS : 0;

  LRT_TENSOR_RETURN_IF_ERROR(
      xnn_define_static_reduce_v2(ctx.subgraph(), xnn_reduce_mean, num_axes,
                                  axes.data(), input_id, output_id, flags))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<SliceOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "Slice";

  if (op.inputs.size() != 3) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s expects 3 op.inputs (input, begin, size)", op_name));
  }

  const graph::Tensor& input = op.inputs[0];
  const graph::Tensor& begin_tensor = op.inputs[1];
  const graph::Tensor& size_tensor = op.inputs[2];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  // Get begin offsets from const tensor
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& begin_info,
                              graph::GetInfo(begin_tensor));
  if (begin_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: begin must be a constant tensor", op_name));
  }
  auto begin_locked = begin_info.buffer->Lock();
  const int32_t* begin_data =
      reinterpret_cast<const int32_t*>(begin_locked.data());
  if (begin_info.shape.empty() || begin_info.shape[0] <= 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s: begin tensor must be a 1D tensor with a positive dimension; "
        "got shape[0] = %d",
        op_name, begin_info.shape.empty() ? 0 : begin_info.shape[0]));
  }
  size_t num_dims = begin_info.shape[0];
  if (num_dims > XNN_MAX_TENSOR_DIMS) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s: %d slice dimensions exceed the XNNPACK limit of %d", op_name,
        num_dims, XNN_MAX_TENSOR_DIMS));
  }

  // Get sizes from const tensor
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& size_info,
                              graph::GetInfo(size_tensor));
  if (size_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: size must be a constant tensor", op_name));
  }
  auto size_locked = size_info.buffer->Lock();
  const int32_t* size_data =
      reinterpret_cast<const int32_t*>(size_locked.data());
  if (begin_info.type != Type::kI32 || size_info.type != Type::kI32 ||
      size_info.shape != begin_info.shape ||
      begin_locked.size() < num_dims * sizeof(int32_t) ||
      size_locked.size() < num_dims * sizeof(int32_t)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s: begin and size must be int32 1D constants with %d elements",
        op_name, num_dims));
  }

  // `xnn_define_static_slice_v3` treats `ends[i] <= 0` as relative to the end
  // of the dimension, so non-negative `begin + size` must stay positive.
  std::vector<int64_t> begins(num_dims);
  std::vector<int64_t> ends(num_dims);
  for (size_t i = 0; i < num_dims; ++i) {
    begins[i] = static_cast<int64_t>(begin_data[i]);
    const int64_t size = static_cast<int64_t>(size_data[i]);
    if (size == -1) {
      ends[i] = 0;
    } else if (size < -1) {
      ends[i] = size + 1;
    } else if (begins[i] < 0 && size > -begins[i]) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s: slice [%d, %d + %d) in dimension %d runs past the end", op_name,
          begins[i], begins[i], size, i));
    } else if (size == 0 && begins[i] == 0) {
      // Empty slice at offset 0: `[0, 0)` would mean the whole dimension, so
      // use the equivalent empty interval `[1, 1)` (clamped to the dimension).
      begins[i] = 1;
      ends[i] = 1;
    } else {
      ends[i] = begins[i] + size;
    }
  }

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_static_slice_v3(
      ctx.subgraph(), num_dims, begins.data(), ends.data(),
      /*strides=*/nullptr, input_id, output_id, /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<ConcatenationOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "Concatenation";
  LRT_TENSOR_ASSIGN_OR_RETURN(const ConcatenationOperation& op_data,
                              op.As<ConcatenationOperation>());

  if (op.inputs.empty()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects at least 1 input", op_name));
  }

  std::vector<uint32_t> input_ids;
  input_ids.reserve(op.inputs.size());
  for (const auto& input : op.inputs) {
    LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));
    input_ids.push_back(input_id);
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  LRT_TENSOR_RETURN_IF_ERROR(
      xnn_define_concatenate(ctx.subgraph(), op_data.axis, input_ids.size(),
                             input_ids.data(), output_id, /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<SqueezeOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "Squeeze";

  if (op.inputs.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 1 input", op_name));
  }

  const graph::Tensor& input = op.inputs[0];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_info, graph::GetInfo(output));

  std::vector<size_t> new_shape;
  new_shape.reserve(output_info.shape.size());
  for (int dim : output_info.shape) {
    new_shape.push_back(static_cast<size_t>(dim));
  }

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_static_reshape(
      ctx.subgraph(), new_shape.size(), new_shape.data(), input_id, output_id,
      /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<ExpandDimsOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "ExpandDims";

  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 2 inputs", op_name));
  }

  const graph::Tensor& input = op.inputs[0];
  const graph::Tensor& axis_tensor = op.inputs[1];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& axis_info,
                              graph::GetInfo(axis_tensor));
  if (axis_info.type != Type::kI32) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: axis must be int32. Got type id %d.", op_name,
                        static_cast<int>(axis_info.type)));
  }
  if (axis_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: axis must be a constant tensor", op_name));
  }
  auto locked_axis = axis_info.buffer->Lock().As<const int32_t>();
  if (locked_axis.size() == 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: axis tensor must not be empty", op_name));
  }
  int real_axis = locked_axis.data()[0];

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info, graph::GetInfo(input));
  std::vector<size_t> new_shape;
  new_shape.reserve(input_info.shape.size() + 1);
  for (int dim : input_info.shape) {
    new_shape.push_back(static_cast<size_t>(dim));
  }

  if (real_axis < 0) {
    real_axis += input_info.shape.size() + 1;
  }
  if (real_axis < 0 || real_axis > static_cast<int>(input_info.shape.size())) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s: axis %d is out of range for input of rank %d", op_name,
        locked_axis.data()[0], static_cast<int>(input_info.shape.size())));
  }
  new_shape.insert(new_shape.begin() + real_axis, 1);

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_static_reshape(
      ctx.subgraph(), new_shape.size(), new_shape.data(), input_id, output_id,
      /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<ReshapeOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "Reshape";
  LRT_TENSOR_ASSIGN_OR_RETURN(const ReshapeOperation& op_data,
                              op.As<ReshapeOperation>());

  if (op.inputs.size() != 1 && op.inputs.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 1 or 2 inputs", op_name));
  }

  const graph::Tensor& input = op.inputs[0];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  std::vector<size_t> new_shape;
  new_shape.reserve(op_data.new_shape.size());
  for (int dim : op_data.new_shape) {
    new_shape.push_back(static_cast<size_t>(dim));
  }
  if (op_data.inferred_axis >= 0) {
    if (static_cast<size_t>(op_data.inferred_axis) >= new_shape.size()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s: inferred axis %d is out of range for a shape of rank %zu",
          op_name, op_data.inferred_axis, new_shape.size()));
    }
    // XNNPACK recomputes the dimensions that are set to 0 from the number of
    // elements the input holds when the runtime is reshaped.
    new_shape[op_data.inferred_axis] = 0;
  }

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_static_reshape(
      ctx.subgraph(), new_shape.size(), new_shape.data(), input_id, output_id,
      /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<TileOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "Tile";

  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 2 inputs (input, multiples)", op_name));
  }

  const graph::Tensor& input = op.inputs[0];
  const graph::Tensor& multiples_tensor = op.inputs[1];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  // Get multiples from const tensor
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& multiples_info,
                              graph::GetInfo(multiples_tensor));
  if (multiples_info.type != Type::kI32) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: multiples must be int32. Got type id %d.", op_name,
                        static_cast<int>(multiples_info.type)));
  }
  if (multiples_info.shape.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: multiples must be a 1D tensor, but has rank %d",
                        op_name, multiples_info.shape.size()));
  }
  if (multiples_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: multiples must be a constant tensor", op_name));
  }
  auto locked = multiples_info.buffer->Lock();
  const int32_t* multiples_data =
      reinterpret_cast<const int32_t*>(locked.data());
  if (locked.size() % sizeof(int32_t) != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s: multiples buffer size (%d) is not a multiple of int32 size",
        op_name, locked.size()));
  }
  size_t num_dims = locked.size() / sizeof(int32_t);

  // Get input shape and compute output shape
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info, graph::GetInfo(input));
  if (input_info.shape.size() != num_dims) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: input rank (%d) != multiples size (%d)", op_name,
                        input_info.shape.size(), num_dims));
  }

  std::vector<size_t> new_shape(num_dims);
  for (size_t i = 0; i < num_dims; ++i) {
    int mult = multiples_data[i];
    int dim = input_info.shape[i];
    if (mult > 1 && dim != 1) {
      return absl::UnimplementedError(absl::StrFormat(
          "%s: XNNPACK broadcast can only tile dimensions of size 1. "
          "Dimension %d has size %d but multiples[%d]=%d",
          op_name, i, dim, i, mult));
    }
    new_shape[i] = static_cast<size_t>(dim * mult);
  }

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_static_broadcast(
      ctx.subgraph(), num_dims, new_shape.data(), input_id, output_id,
      /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<ResizeBilinearOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "ResizeBilinear";
  LRT_TENSOR_ASSIGN_OR_RETURN(const ResizeBilinearOperation& op_data,
                              op.As<ResizeBilinearOperation>());
  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 2 inputs (input, size)", op_name));
  }

  const graph::Tensor& input = op.inputs[0];
  const graph::Tensor& size_tensor = op.inputs[1];

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& size_info,
                              graph::GetInfo(size_tensor));
  if (size_info.type != Type::kI32) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: size must be int32. Got type id %d.", op_name,
                        static_cast<int>(size_info.type)));
  }
  if (size_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: size must be a constant tensor", op_name));
  }
  auto size_data = size_info.buffer->Lock().As<const int32_t>();
  if (size_data.size() < 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: size must have at least 2 elements", op_name));
  }
  const int new_height = size_data.data()[0];
  const int new_width = size_data.data()[1];
  if (new_height <= 0 || new_width <= 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: size must be positive. Got %d x %d", op_name,
                        new_height, new_width));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info, graph::GetInfo(input));
  if (input_info.shape.size() != 4) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: input must be 4D (BHWC). Got rank %d", op_name,
                        input_info.shape.size()));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_info, graph::GetInfo(output));
  if (output_info.shape.size() != 4 || output_info.shape[1] != new_height ||
      output_info.shape[2] != new_width) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: output shape does not match size (%d x %d)",
                        op_name, new_height, new_width));
  }

  if (op_data.align_corners && op_data.half_pixel_centers) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: align_corners and half_pixel_centers are mutually "
                        "exclusive",
                        op_name));
  }
  uint32_t flags = 0;
  if (op_data.align_corners) {
    flags |= XNN_FLAG_ALIGN_CORNERS;
  } else if (!op_data.half_pixel_centers) {
    flags |= XNN_FLAG_TENSORFLOW_LEGACY_MODE;
  }

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_static_resize_bilinear_2d(
      ctx.subgraph(), static_cast<size_t>(new_height),
      static_cast<size_t>(new_width), input_id, output_id, flags))
      << op_name;
  return absl::OkStatus();
}

absl::Status
OpMixin<ResizeNearestNeighborOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "ResizeNearestNeighbor";
  LRT_TENSOR_ASSIGN_OR_RETURN(const ResizeNearestNeighborOperation& op_data,
                              op.As<ResizeNearestNeighborOperation>());
  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 2 inputs (input, size)", op_name));
  }

  if (op_data.align_corners || op_data.half_pixel_centers) {
    return absl::UnimplementedError(
        absl::StrFormat("%s: XNNPACK only supports align_corners=false and "
                        "half_pixel_centers=false",
                        op_name));
  }

  const graph::Tensor& input = op.inputs[0];
  const graph::Tensor& size_tensor = op.inputs[1];

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& size_info,
                              graph::GetInfo(size_tensor));
  if (size_info.type != Type::kI32) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: size must be int32. Got type id %d.", op_name,
                        static_cast<int>(size_info.type)));
  }
  if (size_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: size must be a constant tensor", op_name));
  }
  auto size_data = size_info.buffer->Lock().As<const int32_t>();
  if (size_data.size() < 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: size must have at least 2 elements", op_name));
  }
  const int new_height = size_data.data()[0];
  const int new_width = size_data.data()[1];
  if (new_height <= 0 || new_width <= 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: size must be positive. Got %d x %d", op_name,
                        new_height, new_width));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info, graph::GetInfo(input));
  if (input_info.shape.size() != 4) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: input must be 4D (BHWC). Got rank %d", op_name,
                        input_info.shape.size()));
  }
  const int batch = input_info.shape[0];
  const int input_h = input_info.shape[1];
  const int input_w = input_info.shape[2];
  const int channels = input_info.shape[3];

  if (input_h == 0 || input_w == 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s: input spatial dimensions must be non-zero. Got %dx%d", op_name,
        input_h, input_w));
  }
  if (new_height % input_h != 0 || new_width % input_w != 0) {
    return absl::UnimplementedError(absl::StrFormat(
        "%s: only integer scaling supported. Input %dx%d, output %dx%d",
        op_name, input_h, input_w, new_height, new_width));
  }
  const int scale_h = new_height / input_h;
  const int scale_w = new_width / input_w;
  if (scale_h <= 0 || scale_w <= 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s: invalid scale %d x %d", op_name, scale_h, scale_w));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_info, graph::GetInfo(output));
  if (output_info.shape.size() != 4 || output_info.shape[1] != new_height ||
      output_info.shape[2] != new_width) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: output shape does not match size (%d x %d)",
                        op_name, new_height, new_width));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  const std::array<size_t, 6> reshape_dims = {
      static_cast<size_t>(batch), static_cast<size_t>(input_h),
      static_cast<size_t>(1),     static_cast<size_t>(input_w),
      static_cast<size_t>(1),     static_cast<size_t>(channels)};
  const std::array<size_t, 6> broadcast_dims = {
      static_cast<size_t>(batch),   static_cast<size_t>(input_h),
      static_cast<size_t>(scale_h), static_cast<size_t>(input_w),
      static_cast<size_t>(scale_w), static_cast<size_t>(channels)};

  uint32_t reshape_id = XNN_INVALID_VALUE_ID;
  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_tensor_value(
      ctx.subgraph(), xnn_datatype_fp32, reshape_dims.size(),
      reshape_dims.data(), /*data=*/nullptr, XNN_INVALID_VALUE_ID,
      /*flags=*/0, &reshape_id))
      << op_name;

  uint32_t broadcast_id = XNN_INVALID_VALUE_ID;
  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_tensor_value(
      ctx.subgraph(), xnn_datatype_fp32, broadcast_dims.size(),
      broadcast_dims.data(), /*data=*/nullptr, XNN_INVALID_VALUE_ID,
      /*flags=*/0, &broadcast_id))
      << op_name;

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_static_reshape(
      ctx.subgraph(), reshape_dims.size(), reshape_dims.data(), input_id,
      reshape_id, /*flags=*/0))
      << op_name;

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_static_broadcast(
      ctx.subgraph(), broadcast_dims.size(), broadcast_dims.data(), reshape_id,
      broadcast_id, /*flags=*/0))
      << op_name;

  const std::array<size_t, 4> output_dims = {
      static_cast<size_t>(batch), static_cast<size_t>(new_height),
      static_cast<size_t>(new_width), static_cast<size_t>(channels)};
  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_static_reshape(
      ctx.subgraph(), output_dims.size(), output_dims.data(), broadcast_id,
      output_id, /*flags=*/0))
      << op_name;

  return absl::OkStatus();
}

absl::Status OpMixin<GatherOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  return absl::UnimplementedError("Gather is not supported in XNNPACK.");
}

absl::Status OpMixin<SpaceToDepthOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "SpaceToDepth";

  if (op.inputs.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 1 input", op_name));
  }

  const graph::Tensor& input = op.inputs[0];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  LRT_TENSOR_ASSIGN_OR_RETURN(const SpaceToDepthOperation& data,
                              op.As<SpaceToDepthOperation>());

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_space_to_depth_2d(
      ctx.subgraph(), data.block_size, input_id, output_id,
      /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<DepthToSpaceOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "DepthToSpace";

  if (op.inputs.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 1 input", op_name));
  }

  const graph::Tensor& input = op.inputs[0];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  LRT_TENSOR_ASSIGN_OR_RETURN(const DepthToSpaceOperation& data,
                              op.As<DepthToSpaceOperation>());

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_depth_to_space_2d(
      ctx.subgraph(), data.block_size, input_id, output_id,
      /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<TransposeConvOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "TransposeConv";
  LRT_TENSOR_ASSIGN_OR_RETURN(const TransposeConvOperation& op_data,
                              op.As<TransposeConvOperation>());
  if (op.inputs.size() != 3) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s expects 3 op.inputs (output_shape, filter, input)", op_name));
  }

  const graph::Tensor& output_shape = op.inputs[0];
  const graph::Tensor& filter = op.inputs[1];
  const graph::Tensor& input = op.inputs[2];

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info, graph::GetInfo(input));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& filter_info, graph::GetInfo(filter));
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t filter_id,
                              ctx.IsStaticConstant(filter)
                                  ? ctx.DefinePackedWeightValue(filter)
                                  : ctx.DefineValue(filter));
  ctx.MarkFcWeightUsageAmbiguous(filter);

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_info, graph::GetInfo(output));

  if (input_info.shape.size() != 4 || filter_info.shape.size() != 4 ||
      output_info.shape.size() != 4) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s expects 4D tensors for input, filter, and output", op_name));
  }

  const int input_h = input_info.shape[1];
  const int input_w = input_info.shape[2];
  const int filter_h = filter_info.shape[1];
  const int filter_w = filter_info.shape[2];
  const int output_h = output_info.shape[1];
  const int output_w = output_info.shape[2];
  const int stride_h = op_data.stride_h;
  const int stride_w = op_data.stride_w;

  const size_t group_input_channels = filter_info.shape[3];
  const size_t group_output_channels = filter_info.shape[0];
  if (input_info.shape[3] != static_cast<int>(group_input_channels)) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s input channels (%d) != filter input channels (%d)",
                        op_name, input_info.shape[3], group_input_channels));
  }
  if (output_info.shape[3] != static_cast<int>(group_output_channels)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s output channels (%d) != filter output channels (%d)", op_name,
        output_info.shape[3], group_output_channels));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_shape_info,
                              graph::GetInfo(output_shape));
  if (output_shape_info.buffer == nullptr ||
      output_shape_info.type != Type::kI32) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s: output_shape must be a constant int32 tensor", op_name));
  }
  auto output_shape_data = output_shape_info.buffer->Lock().As<const int32_t>();
  if (output_shape_data.size() >= 4) {
    if (output_shape_data.data()[1] != output_h ||
        output_shape_data.data()[2] != output_w ||
        output_shape_data.data()[3] != output_info.shape[3]) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s: output_shape does not match output tensor shape", op_name));
    }
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(
      const auto& padding,
      ComputeTransposeConvPadding(op_data.padding, input_h, input_w, filter_h,
                                  filter_w, stride_h, stride_w, output_h,
                                  output_w));

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_deconvolution_2d(
      ctx.subgraph(), padding.top, padding.right, padding.bottom, padding.left,
      padding.adj_h, padding.adj_w, filter_h, filter_w, stride_h, stride_w,
      /*dilation_height=*/1, /*dilation_width=*/1, /*groups=*/1,
      group_input_channels, group_output_channels,
      /*output_min=*/-std::numeric_limits<float>::infinity(),
      /*output_max=*/std::numeric_limits<float>::infinity(), input_id,
      filter_id, XNN_INVALID_VALUE_ID, output_id,
      /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<TransposeConv2DOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "TransposeConv2D";
  LRT_TENSOR_ASSIGN_OR_RETURN(const TransposeConv2DOperation& op_data,
                              op.As<TransposeConv2DOperation>());
  if (op.inputs.size() < 3) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s expects 3 op.inputs, got %d", op_name, op.inputs.size()));
  }

  const graph::Tensor& filter = op.inputs[1];
  const graph::Tensor& input = op.inputs[2];
  const graph::Tensor* bias = op.inputs.size() > 3 ? &op.inputs[3] : nullptr;

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info, graph::GetInfo(input));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& filter_info, graph::GetInfo(filter));

  if (!ctx.IsStaticConstant(filter)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s requires constant weights in XNNPACK backend.", op_name));
  }
  if (bias != nullptr && !ctx.IsStaticConstant(*bias)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s requires constant bias in XNNPACK backend.", op_name));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& output_info, graph::GetInfo(output));

  if (input_info.shape.size() != 4 || filter_info.shape.size() != 4 ||
      output_info.shape.size() != 4) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s: input, filter, and output tensors must be rank 4. Got input "
        "rank %d, filter rank %d, output rank %d",
        op_name, input_info.shape.size(), filter_info.shape.size(),
        output_info.shape.size()));
  }
  const size_t output_channels = filter_info.shape[0];
  const size_t input_channels = filter_info.shape[3];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t filter_id,
                              ctx.DefinePackedWeightValue(filter));
  ctx.MarkFcWeightUsageAmbiguous(filter);
  uint32_t bias_id = XNN_INVALID_VALUE_ID;

  LRT_TENSOR_ASSIGN_OR_RETURN(
      const auto& padding,
      ComputeTransposeConvPadding(
          op_data.padding, input_info.shape[1], input_info.shape[2],
          filter_info.shape[1], filter_info.shape[2], op_data.stride_h,
          op_data.stride_w, output_info.shape[1], output_info.shape[2]));

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_deconvolution_2d(
      ctx.subgraph(), padding.top, padding.right, padding.bottom, padding.left,
      padding.adj_h, padding.adj_w, filter_info.shape[1], filter_info.shape[2],
      op_data.stride_h, op_data.stride_w, /*dilation_height=*/1,
      /*dilation_width=*/1, /*groups=*/1, input_channels, output_channels,
      /*output_min=*/-std::numeric_limits<float>::infinity(),
      /*output_max=*/std::numeric_limits<float>::infinity(), input_id,
      filter_id, bias_id, output_id, /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<SplitOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "Split";

  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 2 inputs", op_name));
  }

  const graph::Tensor& input = op.inputs[0];
  const graph::Tensor& axis_tensor = op.inputs[1];

  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(input));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const SplitOperation& data,
                              op.As<SplitOperation>());
  if (outputs.size() != data.num_splits) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects %d outputs, but got %d", op_name,
                        data.num_splits, outputs.size()));
  }

  std::vector<uint32_t> output_ids(outputs.size());
  for (int i = 0; i < outputs.size(); ++i) {
    LRT_TENSOR_ASSIGN_OR_RETURN(output_ids[i], ctx.DefineValue(outputs[i]));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& axis_info,
                              graph::GetInfo(axis_tensor));
  if (axis_info.type != Type::kI32) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: axis must be int32. Got type id %d.", op_name,
                        static_cast<int>(axis_info.type)));
  }
  if (axis_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: axis must be a constant tensor", op_name));
  }
  auto locked_axis = axis_info.buffer->Lock().As<const int32_t>();
  if (locked_axis.size() == 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: axis tensor buffer must not be empty", op_name));
  }
  int real_axis = locked_axis.data()[0];

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info, graph::GetInfo(input));
  if (real_axis < 0) {
    real_axis += input_info.shape.size();
  }

  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_even_split(
      ctx.subgraph(), real_axis, input_id, outputs.size(), output_ids.data(),
      /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<RopeOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  constexpr absl::string_view op_name = "Rope";

  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s expects 2 inputs", op_name));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t input_id, ctx.DefineValue(op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t weights_id,
                              ctx.DefineValue(op.inputs[1]));

  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.empty()) {
    return absl::NotFoundError(absl::StrFormat("%s missing outputs", op_name));
  }
  const graph::Tensor& output = outputs.front();
  LRT_TENSOR_ASSIGN_OR_RETURN(uint32_t output_id, ctx.DefineValue(output));

  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& weights_info,
                              graph::GetInfo(op.inputs[1]));
  if (weights_info.shape.empty()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s: weights tensor must not be a 0D scalar", op_name));
  }
  size_t max_tokens = weights_info.shape[0];
  LRT_TENSOR_RETURN_IF_ERROR(xnn_define_rope(ctx.subgraph(), max_tokens,
                                             input_id, weights_id, output_id,
                                             /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}

absl::Status OpMixin<IdentityOperation, XnnpackMixinTag>::ToXnnpack(
    const graph::Operation& op, XnnpackBuildContext& ctx) const {
  const absl::string_view op_name = op.GetName();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto io, PrepareUnaryIO(op, ctx, op_name));
  LRT_TENSOR_RETURN_IF_ERROR(
      xnn_define_copy(ctx.subgraph(), io.input, io.output, /*flags=*/0))
      << op_name;
  return absl::OkStatus();
}
}  // namespace litert::tensor::graph
