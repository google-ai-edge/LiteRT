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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_DECOMPOSITION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_DECOMPOSITION_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_tfl_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/vendors/nvidia/compiler/decomposition_source.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_op.h"

// The decomposition of an odml.rotated_linear composite: the subgraph of
// builtin ops that computes the composite on the CPU. The plugin lowers a
// composite from its operands and attributes, and one thing they do not say:
// an INT2 weight is centered (it stands for (q + 0.5) * scale) only through
// three ops at the end of the decomposition, which add
// 0.5 * scale * sum(x_rot) to the product with the codes, while the weight
// tensor declares zero points of 0. So the plugin reads the decomposition
// when it decides whether to take the composite, and takes the composite
// only if the decomposition is one of the forms below, each of which the
// lowering computes. Any other decomposition declines the composite; LiteRT
// then inlines it, and its ops are taken one by one.
//
// The forms, from the decomposition's inputs (the composite's operands, in
// their order) to its one output, with S the rows of x, I its last
// dimension, d and m the sizes of the rotation factors:
//
//   rotation, none:
//     x
//   rotation, rot_d:
//     RESHAPE [.., d], FULLY_CONNECTED(rot_d), RESHAPE (the shape of x)
//   rotation, rot_d and rot_m:
//     RESHAPE [.., d], FULLY_CONNECTED(rot_d), RESHAPE [.., m, d],
//     TRANSPOSE (the last two dimensions), RESHAPE [.., m],
//     FULLY_CONNECTED(rot_m), RESHAPE [.., d, m], TRANSPOSE (the last two
//     dimensions), RESHAPE (the shape of x)
//   act_quant static_int8:
//     QUANTIZE (INT8, the scale in_scale, zero point 0), DEQUANTIZE
//   the product:
//     FULLY_CONNECTED(weight[, bias]) with keep_num_dims
//   an INT2 weight (act_quant dynamic_int8, no bias, no out_scale):
//     ADD(product, MUL(SUM(the product's input, the last axis, keep_dims),
//     C)), C a FLOAT32 constant of 0.5 * scale per row of the weight
//   out_scale:
//     QUANTIZE (INT8, the scale out_scale, zero point 0), DEQUANTIZE
//
// A FULLY_CONNECTED reads its factor, an operand of the composite, in one of
// two ways. With act_quant dynamic_int8, a quantized factor directly (with
// asymmetric_quantize_inputs either true for asymmetric dynamic INT8 or false
// for symmetric dynamic INT8, both hybrid products in TFLite). With the other
// values of act_quant, a quantized factor through a DEQUANTIZE: a float
// product. A float factor directly, with either.
//
// Every model with the composite that the plugin was written against has
// act_quant dynamic_int8 without bias and out_scale; the forms of the other
// attributes are those of the composite's specification.

namespace litert::nvidia {

// What a decomposition says beyond the composite's operands and attributes.
struct RotatedLinearDecomposition {
  // The decomposition ends with the term of a centered INT2 weight.
  bool centered_tail = false;
};

namespace rotated_linear_internal {

inline constexpr char kDecompositionForm[] = "decomposition_form";
inline constexpr char kDecompositionTail[] = "decomposition_tail";
inline constexpr char kDecompositionUnavailable[] = "decomposition_unavailable";

// The op that computes `tensor`, if it is one of code `code`.
inline std::optional<litert::compiler::Op> Producer(
    const litert::compiler::Tensor& tensor, LiteRtOpCode code) {
  if (tensor.Get() == nullptr || tensor.HasWeights()) {
    return std::nullopt;
  }
  auto op = tensor.GetDefiningOp();
  if (!op || op->Code() != code) {
    return std::nullopt;
  }
  return *op;
}

// The dimensions of `tensor`, empty if it has no static ranked type.
inline std::vector<int32_t> StaticDims(const litert::compiler::Tensor& tensor) {
  const auto type = tensor.RankedTensorType();
  if (!type) {
    return {};
  }
  const auto dims = type->Layout().Dimensions();
  std::vector<int32_t> result(dims.begin(), dims.end());
  for (const int32_t dim : result) {
    if (dim <= 0) {
      return {};
    }
  }
  return result;
}

// Whether `dims` ends with the dimensions `a` and then `b`.
inline bool EndsWith(const std::vector<int32_t>& dims, int32_t a, int32_t b) {
  return dims.size() >= 2 && dims[dims.size() - 2] == a && dims.back() == b;
}

inline bool EndsWith(const std::vector<int32_t>& dims, int32_t a) {
  return !dims.empty() && dims.back() == a;
}

// The values of a constant INT32 tensor.
inline std::optional<std::vector<int32_t>> Int32Constant(
    const litert::compiler::Tensor& tensor) {
  if (tensor.Get() == nullptr || !tensor.IsConstant() ||
      tensor.ElementType() != litert::ElementType::Int32) {
    return std::nullopt;
  }
  const auto bytes = tensor.Weights().Bytes();
  if (bytes.size() % sizeof(int32_t) != 0) {
    return std::nullopt;
  }
  std::vector<int32_t> values(bytes.size() / sizeof(int32_t));
  if (!values.empty()) {
    std::memcpy(values.data(), bytes.data(), bytes.size());
  }
  return values;
}

// Whether a fused activation option reads NONE.
template <typename Getter>
bool NoFusedActivation(const litert::compiler::Op& op, Getter getter) {
  uint32_t activation = litert::kActivationFunctionTypeNone;
  return getter != nullptr &&
         getter(op.Get(), &activation) == kLiteRtStatusOk &&
         activation == litert::kActivationFunctionTypeNone;
}

// Whether `op` is RESHAPE of `*value` (by a constant shape, if it has a shape
// operand), and then `*value` is its input.
inline bool StepBackOverReshape(litert::compiler::Tensor* value, size_t* ops) {
  const auto reshape = Producer(*value, kLiteRtOpCodeTflReshape);
  if (!reshape) {
    return false;
  }
  const auto inputs = reshape->Inputs();
  if (inputs.empty() || inputs.size() > 2 ||
      (inputs.size() == 2 && !inputs[1].IsConstant())) {
    return false;
  }
  *value = inputs[0];
  ++*ops;
  return true;
}

// Whether `*value` is a TRANSPOSE that swaps the last two dimensions of its
// input and keeps the others, and then `*value` is that input.
inline bool StepBackOverSwap(litert::compiler::Tensor* value, size_t* ops) {
  const auto transpose = Producer(*value, kLiteRtOpCodeTflTranspose);
  if (!transpose || transpose->Inputs().size() != 2) {
    return false;
  }
  const auto perm = Int32Constant(transpose->Inputs()[1]);
  const std::vector<int32_t> dims = StaticDims(transpose->Inputs()[0]);
  const size_t rank = dims.size();
  if (!perm || rank < 2 || perm->size() != rank) {
    return false;
  }
  for (size_t i = 0; i < rank; ++i) {
    const size_t from =
        i + 2 == rank ? rank - 1 : (i + 1 == rank ? rank - 2 : i);
    if ((*perm)[i] != static_cast<int32_t>(from)) {
      return false;
    }
  }
  *value = transpose->Inputs()[0];
  ++*ops;
  return true;
}

// Whether `*value` is QUANTIZE to symmetric INT8 of the scale `scale` and
// then DEQUANTIZE, and then `*value` is the input of the QUANTIZE.
inline bool StepBackOverInt8RoundTrip(litert::compiler::Tensor* value,
                                      float scale, size_t* ops) {
  const auto dequantize = Producer(*value, kLiteRtOpCodeTflDequantize);
  if (!dequantize || dequantize->Inputs().size() != 1) {
    return false;
  }
  const litert::compiler::Tensor codes = dequantize->Inputs()[0];
  const auto quantize = Producer(codes, kLiteRtOpCodeTflQuantize);
  if (!quantize || quantize->Inputs().size() != 1 ||
      codes.ElementType() != litert::ElementType::Int8 ||
      codes.QTypeId() != kLiteRtQuantizationPerTensor) {
    return false;
  }
  const auto q = codes.PerTensorQuantization();
  if (q.scale != scale || q.zero_point != 0) {
    return false;
  }
  *value = quantize->Inputs()[0];
  *ops += 2;
  return true;
}

// Whether the FULLY_CONNECTED `fc` has `num_inputs` inputs, no fused
// activation, the default weights format and, unless its input is a matrix,
// keep_num_dims.
inline bool IsPlainProduct(const litert::compiler::Op& fc, size_t num_inputs) {
  const LiteRtCompilerContext* ctx = fc.ctx();
  const auto inputs = fc.Inputs();
  if (inputs.size() != num_inputs || fc.Outputs().size() != 1 ||
      !NoFusedActivation(fc,
                         ctx->get_fully_connected_fused_activation_option)) {
    return false;
  }
  uint32_t format = litert::kFullyConnectedOptionsWeightsFormatDefault;
  if (ctx->get_fully_connected_weights_format_option == nullptr ||
      ctx->get_fully_connected_weights_format_option(fc.Get(), &format) !=
          kLiteRtStatusOk ||
      format != litert::kFullyConnectedOptionsWeightsFormatDefault) {
    return false;
  }
  if (StaticDims(inputs[0]).size() == 2) {
    return true;
  }
  bool keep_num_dims = false;
  return ctx->get_fully_connected_keep_num_dims_option != nullptr &&
         ctx->get_fully_connected_keep_num_dims_option(
             fc.Get(), &keep_num_dims) == kLiteRtStatusOk &&
         keep_num_dims;
}

// Whether the FULLY_CONNECTED `fc` reads the decomposition's input `operand`
// as its factor in the way the composite's activation quantization has it
// (see the top of this file). Counts the DEQUANTIZE, if there is one.
inline bool ProductReadsOperand(const litert::compiler::Op& fc,
                                const litert::compiler::Tensor& operand,
                                bool dynamic_int8, size_t* ops) {
  const litert::compiler::Tensor factor = fc.Inputs()[1];
  const bool quantized = !IsFloatType(operand.ElementType());
  if (factor.Get() == operand.Get()) {
    if (!quantized) {
      return true;
    }
    // A direct quantized factor on a float-input FULLY_CONNECTED is TFLite's
    // hybrid dynamic-INT8 product (asymmetric when asymmetric_quantize_inputs
    // is true, symmetric when false).
    return dynamic_int8;
  }
  const auto dequantize = Producer(factor, kLiteRtOpCodeTflDequantize);
  if (!dequantize || !quantized || dynamic_int8 ||
      dequantize->Inputs().size() != 1 ||
      dequantize->Inputs()[0].Get() != operand.Get()) {
    return false;
  }
  ++*ops;
  return true;
}

// Whether `*value` is the FULLY_CONNECTED with the rotation factor `operand`
// [size, size] over an input whose last dimension is `size`, and then
// `*value` is that input.
inline bool StepBackOverRotation(litert::compiler::Tensor* value,
                                 const litert::compiler::Tensor& operand,
                                 int32_t size, bool dynamic_int8, size_t* ops) {
  const auto fc = Producer(*value, kLiteRtOpCodeTflFullyConnected);
  if (!fc || !IsPlainProduct(*fc, 2) ||
      !ProductReadsOperand(*fc, operand, dynamic_int8, ops) ||
      !EndsWith(StaticDims(*value), size) ||
      !EndsWith(StaticDims(fc->Inputs()[0]), size)) {
    return false;
  }
  *value = fc->Inputs()[0];
  ++*ops;
  return true;
}

// Whether `constant` holds, for the INT2 `weight` of `rows` rows, 0.5 times
// the scale of each row, as FLOAT32 values along a last dimension of `rows`.
inline bool IsHalfScales(const litert::compiler::Tensor& constant,
                         const litert::compiler::Tensor& weight, int32_t rows) {
  if (constant.Get() == nullptr || !constant.IsConstant() ||
      constant.ElementType() != litert::ElementType::Float32 ||
      constant.QTypeId() != kLiteRtQuantizationNone) {
    return false;
  }
  const std::vector<int32_t> dims = StaticDims(constant);
  if (!EndsWith(dims, rows)) {
    return false;
  }
  for (size_t i = 0; i + 1 < dims.size(); ++i) {
    if (dims[i] != 1) {
      return false;
    }
  }
  const auto bytes = constant.Weights().Bytes();
  if (bytes.size() != static_cast<size_t>(rows) * sizeof(float)) {
    return false;
  }
  const bool per_tensor = weight.QTypeId() == kLiteRtQuantizationPerTensor;
  if (!per_tensor && weight.QTypeId() != kLiteRtQuantizationPerChannel) {
    return false;
  }
  for (int32_t row = 0; row < rows; ++row) {
    float value = 0.0f;
    std::memcpy(&value, bytes.data() + row * sizeof(float), sizeof(float));
    const float scale = per_tensor
                            ? weight.PerTensorQuantization().scale
                            : weight.PerChannelQuantization().scales[row];
    // Half a scale is exact in float, so the term is the weight's or it is
    // not.
    if (value != 0.5f * scale) {
      return false;
    }
  }
  return true;
}

}  // namespace rotated_linear_internal

// Checks that `body`, the decomposition of the odml.rotated_linear composite
// `composite` that ParseRotatedLinear read as `op`, is one of the forms at
// the top of this file. Returns null and fills `*out`, or a stable token
// that says why the plugin declines the composite: "decomposition_tail" when
// the end of the body is not what the weight's type requires (the term of a
// centered weight for INT2, and only for INT2), "decomposition_form" for
// every other difference.
inline const char* MatchRotatedLinearDecomposition(
    const litert::compiler::Subgraph& body, const RotatedLinearOp& op,
    const litert::compiler::Op& composite, RotatedLinearDecomposition* out) {
  namespace detail = rotated_linear_internal;
  using litert::compiler::Tensor;
  *out = RotatedLinearDecomposition();
  const LiteRtCompilerContext* ctx = composite.ctx();
  const auto operands = body.Inputs();
  const auto results = body.Outputs();
  const auto composite_inputs = composite.Inputs();
  const auto composite_outputs = composite.Outputs();
  if (operands.size() != composite_inputs.size() || results.size() != 1 ||
      composite_outputs.size() != 1 || operands.size() < 2) {
    return detail::kDecompositionForm;
  }
  // The operands the body sees are the composite's: its factors enter the
  // body as inputs, with the types and records of the composite's.
  const std::vector<int32_t> x_dims = detail::StaticDims(composite_inputs[0]);
  const std::vector<int32_t> y_dims = detail::StaticDims(composite_outputs[0]);
  if (x_dims.empty() || detail::StaticDims(operands[0]) != x_dims ||
      detail::StaticDims(results[0]) != y_dims) {
    return detail::kDecompositionForm;
  }
  const bool dynamic_int8 = op.act_quant == RotatedLinearActQuant::kDynamicInt8;
  // The ops matched so far: the body has these and no other, so that no op
  // reads a value of the chain but the next one of the chain.
  size_t ops = 0;
  // The value whose computation is matched next, from the result back.
  Tensor value = results[0];

  if (op.out_scale > 0.0f &&
      !detail::StepBackOverInt8RoundTrip(&value, op.out_scale, &ops)) {
    return detail::kDecompositionForm;
  }

  // The term of a centered weight: required when an INT2 weight declares zero
  // points of 0, and forbidden otherwise (including when the weight's own
  // blockwise record already declares zero_point = -0.5).
  const bool expect_tail = op.CenteredWeight() && !op.weight_centered_record;
  std::optional<Tensor> summed;
  if (const auto add = detail::Producer(value, kLiteRtOpCodeTflAdd);
      add.has_value()) {
    if (!expect_tail || !dynamic_int8 || op.bias_input >= 0 ||
        op.out_scale > 0.0f || add->Inputs().size() != 2 ||
        !detail::NoFusedActivation(*add,
                                   ctx->get_add_fused_activation_option)) {
      return detail::kDecompositionTail;
    }
    bool matched = false;
    for (int i = 0; i < 2 && !matched; ++i) {
      const Tensor product = add->Inputs()[i];
      const auto mul =
          detail::Producer(add->Inputs()[1 - i], kLiteRtOpCodeTflMul);
      if (!detail::Producer(product, kLiteRtOpCodeTflFullyConnected) || !mul ||
          mul->Inputs().size() != 2 ||
          !detail::NoFusedActivation(*mul,
                                     ctx->get_mul_fused_activation_option)) {
        continue;
      }
      for (int j = 0; j < 2 && !matched; ++j) {
        const auto sum =
            detail::Producer(mul->Inputs()[j], kLiteRtOpCodeTflSum);
        if (!sum || sum->Inputs().size() != 2 ||
            !detail::IsHalfScales(mul->Inputs()[1 - j], composite_inputs[1],
                                  op.out_features)) {
          continue;
        }
        const auto axes = detail::Int32Constant(sum->Inputs()[1]);
        const int32_t last = static_cast<int32_t>(x_dims.size()) - 1;
        bool keep_dims = false;
        if (!axes || axes->size() != 1 ||
            ((*axes)[0] != last && (*axes)[0] != -1) ||
            ctx->get_sum_keep_dims_option == nullptr ||
            ctx->get_sum_keep_dims_option(sum->Get(), &keep_dims) !=
                kLiteRtStatusOk ||
            !keep_dims) {
          continue;
        }
        summed = sum->Inputs()[0];
        value = product;
        ops += 3;
        matched = true;
      }
    }
    if (!matched) {
      return detail::kDecompositionTail;
    }
    out->centered_tail = true;
  } else if (expect_tail) {
    return detail::kDecompositionTail;
  }

  // The product with the weight.
  const auto product = detail::Producer(value, kLiteRtOpCodeTflFullyConnected);
  if (!product ||
      !detail::IsPlainProduct(*product, op.bias_input >= 0 ? 3 : 2) ||
      !detail::ProductReadsOperand(*product, operands[1], dynamic_int8, &ops) ||
      (op.bias_input >= 0 &&
       product->Inputs()[2].Get() != operands[op.bias_input].Get()) ||
      detail::StaticDims(value) != y_dims) {
    return detail::kDecompositionForm;
  }
  ++ops;
  value = product->Inputs()[0];
  // The term sums the very value the product reads.
  if (summed.has_value() && summed->Get() != value.Get()) {
    return detail::kDecompositionTail;
  }
  if (detail::StaticDims(value) != x_dims) {
    return detail::kDecompositionForm;
  }

  if (op.act_quant == RotatedLinearActQuant::kStaticInt8 &&
      !detail::StepBackOverInt8RoundTrip(&value, op.in_scale, &ops)) {
    return detail::kDecompositionForm;
  }

  // The rotation, from its last op back to x. Both the flattened rank-2 form
  // (RESHAPE around each rotation FC) and the rank-4 form (keep_num_dims
  // rotation FCs directly on [.., m, d] / [.., d, m] without intermediate
  // RESHAPEs) are accepted.
  if (op.rot_d_input >= 0) {
    const int32_t d = op.rot_d;
    const int32_t m = op.rot_m;
    if (detail::StaticDims(value) != x_dims ||
        !detail::StepBackOverReshape(&value, &ops)) {
      return detail::kDecompositionForm;
    }
    if (op.rot_m_input >= 0) {
      if (!detail::EndsWith(detail::StaticDims(value), m, d) ||
          !detail::StepBackOverSwap(&value, &ops) ||
          !detail::EndsWith(detail::StaticDims(value), d, m)) {
        return detail::kDecompositionForm;
      }
      const bool flat_m = detail::StepBackOverReshape(&value, &ops);
      if (!detail::StepBackOverRotation(&value, operands[op.rot_m_input], m,
                                        dynamic_int8, &ops)) {
        return detail::kDecompositionForm;
      }
      if (flat_m && !detail::StepBackOverReshape(&value, &ops)) {
        return detail::kDecompositionForm;
      }
      if (!detail::EndsWith(detail::StaticDims(value), d, m) ||
          !detail::StepBackOverSwap(&value, &ops) ||
          !detail::EndsWith(detail::StaticDims(value), m, d)) {
        return detail::kDecompositionForm;
      }
      detail::StepBackOverReshape(&value, &ops);
    }
    if (!detail::StepBackOverRotation(&value, operands[op.rot_d_input], d,
                                      dynamic_int8, &ops) ||
        !detail::StepBackOverReshape(&value, &ops)) {
      return detail::kDecompositionForm;
    }
  }
  if (value.Get() != operands[0].Get() || body.Ops().size() != ops) {
    return detail::kDecompositionForm;
  }
  return nullptr;
}

// Why the plugin declines the composite `composite`, which ParseRotatedLinear
// read as `op`, for its decomposition, or null if it does not. The
// decomposition is that of the partition call in progress
// (decomposition_source.h). Where there is none to read, a composite with an
// INT2 weight is declined ("decomposition_unavailable"), since nothing says
// whether its weight is centered, and every other one is taken as its
// operands and attributes describe it.
inline const char* RotatedLinearDecompositionReason(
    const litert::compiler::Op& composite, const RotatedLinearOp& op) {
  const auto body = CompositeDecomposition(composite);
  if (!body.has_value()) {
    return (op.CenteredWeight() && !op.weight_centered_record)
               ? rotated_linear_internal::kDecompositionUnavailable
               : nullptr;
  }
  RotatedLinearDecomposition decomposition;
  return MatchRotatedLinearDecomposition(*body, op, composite, &decomposition);
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_DECOMPOSITION_H_
