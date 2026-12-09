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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_OP_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_OP_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/compiler/cc/litert_op_options.h"

namespace litert::nvidia {

// The odml.rotated_linear composite: a linear layer y = x_rot W^T + b whose
// input may first be rotated by a Kronecker product of two small orthogonal
// matrices and quantized (act_quant), and whose weight may be quantized. This
// header holds what the plugin decides about such an op without TensorRT, so
// that it has tests that run without a GPU.
inline constexpr char kRotatedLinearCompositeName[] = "odml.rotated_linear";

// How a composite with act_quant "dynamic_int8" quantizes its activations
// (LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_DYNAMIC_INT8).
enum class RotatedLinearDynamicInt8 {
  // "spec" (the default): the rotation in float, then each row of the
  // rotated input quantized to asymmetric INT8 before the product with the
  // weight, as the composite's definition says.
  kSpec,
  // "reference": as kSpec, and also the rows that enter each rotation
  // product, as the three hybrid FULLY_CONNECTED ops of the composite's
  // decomposition compute on the CPU.
  kReference,
  // "float" or "0": no activation quantization, a numerical deviation from
  // the composite's definition.
  kFloat,
};

// The value of LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_DYNAMIC_INT8: "spec" or
// "1", "reference", "float" or "0". Null and empty are the default, and so
// is any other value, which sets `*unknown` (if given).
inline RotatedLinearDynamicInt8 ParseRotatedLinearDynamicInt8(
    const char* value, bool* unknown = nullptr) {
  if (unknown != nullptr) {
    *unknown = false;
  }
  if (value == nullptr || value[0] == '\0' || std::strcmp(value, "spec") == 0 ||
      std::strcmp(value, "1") == 0) {
    return RotatedLinearDynamicInt8::kSpec;
  }
  if (std::strcmp(value, "reference") == 0) {
    return RotatedLinearDynamicInt8::kReference;
  }
  if (std::strcmp(value, "float") == 0 || std::strcmp(value, "0") == 0) {
    return RotatedLinearDynamicInt8::kFloat;
  }
  if (unknown != nullptr) {
    *unknown = true;
  }
  return RotatedLinearDynamicInt8::kSpec;
}

inline const char* RotatedLinearDynamicInt8Name(RotatedLinearDynamicInt8 form) {
  switch (form) {
    case RotatedLinearDynamicInt8::kSpec:
      return "spec";
    case RotatedLinearDynamicInt8::kReference:
      return "reference";
    case RotatedLinearDynamicInt8::kFloat:
      return "float";
  }
  return "spec";
}

struct RotatedLinearSwitches {
  // LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR, on unless "0": off, the plugin
  // declines the composite, LiteRT inlines its decomposition, and the ops of
  // the decomposition are taken as any other op of the graph.
  bool enabled = true;
  RotatedLinearDynamicInt8 dynamic_int8 = RotatedLinearDynamicInt8::kSpec;
  // The environment gave a value for the form that is none of the known
  // ones (the default form applies); the builder warns about it once.
  bool dynamic_int8_unknown = false;
};

// The switches as the environment sets them, read once per process.
inline const RotatedLinearSwitches& RotatedLinearEnvSwitches() {
  static const RotatedLinearSwitches switches = [] {
    RotatedLinearSwitches result;
    const char* enabled = std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR");
    result.enabled = enabled == nullptr || std::strcmp(enabled, "0") != 0;
    result.dynamic_int8 = ParseRotatedLinearDynamicInt8(
        std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_DYNAMIC_INT8"),
        &result.dynamic_int8_unknown);
    return result;
  }();
  return switches;
}

// The activation quantization of a composite (its act_quant attribute).
enum class RotatedLinearActQuant {
  // "none": float activations.
  kNone,
  // "dynamic_int8": each row of the rotated input quantized to asymmetric
  // INT8 over its own range.
  kDynamicInt8,
  // "static_int8": the rotated input quantized to symmetric INT8 with the
  // scale in_scale.
  kStaticInt8,
};

// How a weight or a rotation factor of a composite is quantized.
enum class RotatedLinearQuantization {
  // FLOAT32 or FLOAT16 values.
  kFloat,
  // Integer codes with one scale (and one zero point) per row.
  kPerRow,
  // Integer codes with one scale (and one zero point) for the tensor.
  kPerTensor,
  // INT4 codes with one scale per row and block of 32 columns.
  kBlocksOf32,
};

// An odml.rotated_linear composite that the plugin can lower: operands
// (x, weight[, bias][, rot_d][, rot_m]) -> y, the optional ones at the
// operand indices its attributes name.
struct RotatedLinearOp {
  RotatedLinearActQuant act_quant = RotatedLinearActQuant::kNone;
  // The scale of static_int8, 0 for the other forms.
  float in_scale = 0.0f;
  // The scale of the symmetric INT8 quantization of the result, 0 without.
  float out_scale = 0.0f;
  // The operand indices of the optional operands, -1 without.
  int bias_input = -1;
  int rot_d_input = -1;
  int rot_m_input = -1;
  // The weight is [out_features, in_features].
  int32_t in_features = 0;
  int32_t out_features = 0;
  // The rotation reads x as [.., rot_m, rot_d] with rot_m * rot_d ==
  // in_features: rot_d [rot_d, rot_d] multiplies along the last dimension
  // and rot_m [rot_m, rot_m], if the composite has one, along the one before
  // it. Both are 0 without a rotation.
  int32_t rot_d = 0;
  int32_t rot_m = 0;
  // The rows of x: the product of its dimensions but the last.
  int64_t rows = 0;
  // The bits of a weight code: 2, 4 or 8, or 0 for a float weight.
  int weight_bits = 0;
  RotatedLinearQuantization weight_quantization =
      RotatedLinearQuantization::kFloat;

  // An INT2 weight stands for (q + 0.5) * scale: its codes are centered.
  // Either the weight tensor declares zero_point = -0.5 directly in a per-row
  // BlockwiseQuantization record (`weight_centered_record == true`), or it
  // declares zero_points = 0 and the composite's decomposition adds
  // 0.5 * scale * sum(x_rot) to the product (verified by
  // rotated_linear_decomposition.h). Every INT2 weight the plugin lowers is
  // centered.
  bool weight_centered_record = false;
  bool CenteredWeight() const { return weight_bits == 2; }
};

namespace rotated_linear_internal {

inline bool IsFloatType(litert::ElementType type) {
  return type == litert::ElementType::Float32 ||
         type == litert::ElementType::Float16;
}

inline bool IsPositiveFinite(float value) {
  return std::isfinite(value) && value > 0.0f;
}

// The bytes of `count` densely packed values of `type`, 0 for a type that
// neither a weight nor a rotation factor has.
inline uint64_t PackedBytes(litert::ElementType type, uint64_t count) {
  switch (type) {
    case litert::ElementType::Float32:
      return count * 4;
    case litert::ElementType::Float16:
      return count * 2;
    case litert::ElementType::Int8:
      return count;
    case litert::ElementType::Int4:
      return (count * 4 + 7) / 8;
    case litert::ElementType::Int2:
      return (count * 2 + 7) / 8;
    default:
      return 0;
  }
}

// The positive dimensions of a constant of rank 2, false for anything else.
inline bool ConstantMatrixDims(const litert::compiler::Tensor& tensor,
                               int32_t* rows, int32_t* columns) {
  if (!tensor.IsConstant()) {
    return false;
  }
  const auto type = tensor.RankedTensorType();
  if (!type || type->Layout().Rank() != 2) {
    return false;
  }
  const auto dims = type->Layout().Dimensions();
  if (dims[0] <= 0 || dims[1] <= 0) {
    return false;
  }
  *rows = dims[0];
  *columns = dims[1];
  return true;
}

// Whether the record of the integer codes `tensor` [rows, columns] is an
// affine one per row (quantized dimension 0) or per tensor with positive
// finite scales, and which. `*zero` is whether every zero point is 0.
inline bool AffineRecord(const litert::compiler::Tensor& tensor, int32_t rows,
                         RotatedLinearQuantization* quantization,
                         bool* positive_scales, bool* zero) {
  *positive_scales = true;
  *zero = true;
  if (tensor.QTypeId() == kLiteRtQuantizationPerTensor) {
    const auto q = tensor.PerTensorQuantization();
    *quantization = RotatedLinearQuantization::kPerTensor;
    *positive_scales = IsPositiveFinite(q.scale);
    *zero = q.zero_point == 0;
    return true;
  }
  if (tensor.QTypeId() != kLiteRtQuantizationPerChannel) {
    return false;
  }
  const auto q = tensor.PerChannelQuantization();
  if (q.quantized_dimension != 0 ||
      q.num_channels != static_cast<uint64_t>(rows) || q.scales == nullptr ||
      q.zero_points == nullptr) {
    return false;
  }
  *quantization = RotatedLinearQuantization::kPerRow;
  for (int32_t row = 0; row < rows; ++row) {
    *positive_scales = *positive_scales && IsPositiveFinite(q.scales[row]);
    *zero = *zero && q.zero_points[row] == 0;
  }
  return true;
}

// The value of the FLOAT16 bits `half`.
inline float HalfBitsToFloat(uint16_t half) {
  const int exponent = (half >> 10) & 0x1f;
  const int mantissa = half & 0x3ff;
  const float sign = (half & 0x8000) != 0 ? -1.0f : 1.0f;
  if (exponent == 0) {
    return sign * std::ldexp(static_cast<float>(mantissa), -24);
  }
  if (exponent == 31) {
    return mantissa == 0 ? sign * std::numeric_limits<float>::infinity()
                         : std::numeric_limits<float>::quiet_NaN();
  }
  return sign * std::ldexp(1.0f + static_cast<float>(mantissa) / 1024.0f,
                           exponent - 15);
}

// The `count` float values in `bytes`, FLOAT32 or FLOAT16.
inline void ReadFloats(const uint8_t* bytes, litert::ElementType type,
                       size_t count, float* values) {
  if (type == litert::ElementType::Float32) {
    std::memcpy(values, bytes, count * sizeof(float));
    return;
  }
  for (size_t i = 0; i < count; ++i) {
    uint16_t half = 0;
    std::memcpy(&half, bytes + i * sizeof(half), sizeof(half));
    values[i] = HalfBitsToFloat(half);
  }
}

// Whether the record of the INT4 codes `tensor` [rows, columns] is a
// blockwise one without zero points whose scales, FLOAT16 or FLOAT32
// constants, are one per row and block of 32 columns: the form the
// builder's weight-only products read. A record that leaves the block size
// 0 says the same with scales of the shape [rows, columns / 32].
inline bool BlocksOf32Record(const litert::compiler::Tensor& tensor,
                             int32_t rows, int32_t columns) {
  if (tensor.QTypeId() != kLiteRtQuantizationBlockWise || columns % 32 != 0) {
    return false;
  }
  const auto q = tensor.BlockWiseQuantization();
  if ((q.block_size != 32 && q.block_size != 0) || q.scales == nullptr ||
      q.zero_points != nullptr) {
    return false;
  }
  const litert::compiler::Tensor scales(tensor.Context(), q.scales);
  if (!scales.HasWeights() || !IsFloatType(scales.ElementType())) {
    return false;
  }
  const auto type = scales.RankedTensorType();
  if (!type) {
    return false;
  }
  const auto dims = type->Layout().Dimensions();
  if (q.block_size == 0 &&
      (dims.size() != 2 || dims[0] != rows || dims[1] != columns / 32)) {
    return false;
  }
  uint64_t count = 1;
  for (const auto dim : dims) {
    if (dim <= 0) {
      return false;
    }
    count *= static_cast<uint64_t>(dim);
  }
  return count == static_cast<uint64_t>(rows) * (columns / 32) &&
         scales.Weights().Bytes().size() ==
             PackedBytes(scales.ElementType(), count);
}

// Whether the record of the INT2 codes `tensor` [rows, columns] is a per-row
// centered blockwise record (BlockwiseQuantizationV2 with block_shape [1, I]):
// block_size 0 or `columns`, FLOAT32/FLOAT16 scales of shape [rows, 1] (or
// [rows] when block_size == columns), and a FLOAT32/FLOAT16 zero-point tensor
// of shape [], [1], [1, 1], [rows], or [rows, 1]. Sets `*positive_scales` to
// whether every scale is positive and finite, and `*centered_zero_point` to
// whether every zero point is -0.5.
inline bool CenteredInt2BlockwiseRecord(const litert::compiler::Tensor& tensor,
                                        int32_t rows, int32_t columns,
                                        bool* positive_scales,
                                        bool* centered_zero_point) {
  *positive_scales = true;
  *centered_zero_point = true;
  if (tensor.QTypeId() != kLiteRtQuantizationBlockWise) {
    return false;
  }
  const auto q = tensor.BlockWiseQuantization();
  if ((q.block_size != 0 && q.block_size != columns) || q.scales == nullptr ||
      q.zero_points == nullptr) {
    return false;
  }
  const litert::compiler::Tensor scales(tensor.Context(), q.scales);
  if (!scales.HasWeights() || !IsFloatType(scales.ElementType())) {
    return false;
  }
  const auto scales_type = scales.RankedTensorType();
  if (!scales_type) {
    return false;
  }
  const auto sdims = scales_type->Layout().Dimensions();
  const bool valid_scale_shape =
      (sdims.size() == 2 && sdims[0] == rows && sdims[1] == 1) ||
      (q.block_size == columns && sdims.size() == 1 && sdims[0] == rows);
  if (!valid_scale_shape ||
      scales.Weights().Bytes().size() !=
          PackedBytes(scales.ElementType(), static_cast<uint64_t>(rows))) {
    return false;
  }

  const litert::compiler::Tensor zp(tensor.Context(), q.zero_points);
  if (!zp.HasWeights() || !IsFloatType(zp.ElementType())) {
    return false;
  }
  const auto zp_type = zp.RankedTensorType();
  if (!zp_type) {
    return false;
  }
  const auto zdims = zp_type->Layout().Dimensions();
  size_t zp_count = 0;
  if (zdims.empty() || (zdims.size() == 1 && zdims[0] == 1) ||
      (zdims.size() == 2 && zdims[0] == 1 && zdims[1] == 1)) {
    zp_count = 1;
  } else if ((zdims.size() == 1 && zdims[0] == rows) ||
             (zdims.size() == 2 && zdims[0] == rows && zdims[1] == 1)) {
    zp_count = static_cast<size_t>(rows);
  } else {
    return false;
  }
  if (zp.Weights().Bytes().size() !=
      PackedBytes(zp.ElementType(), static_cast<uint64_t>(zp_count))) {
    return false;
  }

  std::vector<float> scale_values(static_cast<size_t>(rows));
  ReadFloats(scales.Weights().Bytes().data(), scales.ElementType(),
             scale_values.size(), scale_values.data());
  for (const float v : scale_values) {
    *positive_scales = *positive_scales && IsPositiveFinite(v);
  }
  std::vector<float> zp_values(zp_count);
  ReadFloats(zp.Weights().Bytes().data(), zp.ElementType(), zp_values.size(),
             zp_values.data());
  for (const float v : zp_values) {
    *centered_zero_point = *centered_zero_point && (v == -0.5f);
  }
  return true;
}

// A rotation factor: a square constant of FLOAT32 or FLOAT16 values without
// a quantization record, or of INT8 or INT4 codes with an affine record per
// row or per tensor (any zero points: the factor is dequantized on the
// host). Null and `*size` if `tensor` is one, else which of the two tokens
// says why not.
inline const char* RotationReason(const litert::compiler::Tensor& tensor,
                                  const char* tensor_token,
                                  const char* dims_token, int32_t* size) {
  int32_t rows = 0;
  int32_t columns = 0;
  if (!ConstantMatrixDims(tensor, &rows, &columns)) {
    return tensor_token;
  }
  const litert::ElementType type = tensor.ElementType();
  if (IsFloatType(type)) {
    if (tensor.QTypeId() != kLiteRtQuantizationNone) {
      return tensor_token;
    }
  } else if (type == litert::ElementType::Int8 ||
             type == litert::ElementType::Int4) {
    RotatedLinearQuantization quantization = RotatedLinearQuantization::kFloat;
    bool positive_scales = false;
    bool zero = false;
    if (!AffineRecord(tensor, rows, &quantization, &positive_scales, &zero) ||
        !positive_scales) {
      return tensor_token;
    }
  } else {
    return tensor_token;
  }
  if (tensor.Weights().Bytes().size() !=
      PackedBytes(type, static_cast<uint64_t>(rows) * columns)) {
    return tensor_token;
  }
  if (rows != columns) {
    return dims_token;
  }
  *size = rows;
  return nullptr;
}

// The optional operand index attribute `key` of `attributes`: -1 if absent,
// else its value in [2, num_inputs). Null, or the token that says what is
// wrong with it.
inline const char* OperandIndex(const flexbuffers::Map& attributes,
                                const char* key, size_t num_inputs,
                                int* index) {
  *index = -1;
  const flexbuffers::Reference value = attributes[key];
  if (value.IsNull()) {
    return nullptr;
  }
  if (!value.IsInt() && !value.IsUInt()) {
    return "index_type";
  }
  const int64_t position = value.AsInt64();
  if (position < 2 || position >= static_cast<int64_t>(num_inputs)) {
    return "index_range";
  }
  *index = static_cast<int>(position);
  return nullptr;
}

// The optional scale attribute `key`: 0 if absent, else its value, which is
// a positive finite number.
inline bool ScaleAttribute(const flexbuffers::Map& attributes, const char* key,
                           float* scale) {
  *scale = 0.0f;
  const flexbuffers::Reference value = attributes[key];
  if (value.IsNull()) {
    return true;
  }
  if (!value.IsNumeric()) {
    return false;
  }
  const double number = value.AsDouble();
  if (!std::isfinite(number) || !(number > 0.0) ||
      !IsPositiveFinite(static_cast<float>(number))) {
    return false;
  }
  *scale = static_cast<float>(number);
  return true;
}

}  // namespace rotated_linear_internal

// Reads the odml.rotated_linear composite `op`. Returns null and fills
// `*parsed` if the plugin can lower it, else a stable token that says why
// not (the compile log counts the composites it declines by that token) and
// leaves `*parsed` unspecified. A float weight of more than
// `max_float_weight_bytes` is declined, as the builder declines a
// FULLY_CONNECTED with one.
//
// The plugin lowers a composite from its operands and attributes alone, so
// it takes only what those say all about: an attribute it does not know, or
// an operand no index attribute names, declines the composite, and LiteRT
// then inlines its decomposition.
inline const char* ParseRotatedLinear(
    const litert::compiler::Op& op, const RotatedLinearSwitches& switches,
    RotatedLinearOp* parsed,
    uint64_t max_float_weight_bytes = std::numeric_limits<uint64_t>::max()) {
  namespace detail = rotated_linear_internal;
  using litert::ElementType;
  *parsed = RotatedLinearOp();
  if (!switches.enabled) {
    return "switch_off";
  }
  const auto inputs = op.Inputs();
  const auto outputs = op.Outputs();
  if (inputs.size() < 2) {
    return "input_count";
  }
  if (outputs.size() != 1) {
    return "output_count";
  }

  // The attributes.
  litert::compiler::CompositeOptions options;
  if (options.InitFromOp(op.ctx(), op.Get()) != kLiteRtStatusOk) {
    return "attrs_malformed";
  }
  if (!options.attributes_map.has_value()) {
    return "attrs_missing";
  }
  const flexbuffers::Map& attributes = *options.attributes_map;
  const auto keys = attributes.Keys();
  for (size_t i = 0; i < keys.size(); ++i) {
    const char* key = keys[i].AsKey();
    bool known = false;
    for (const char* name : {"act_quant", "in_scale", "out_scale", "bias_idx",
                             "rot_d_idx", "rot_m_idx"}) {
      known = known || std::strcmp(key, name) == 0;
    }
    if (!known) {
      return "attr_unknown_key";
    }
  }
  const flexbuffers::Reference act_quant = attributes["act_quant"];
  if (act_quant.IsNull()) {
    return "act_quant_missing";
  }
  if (!act_quant.IsString()) {
    return "act_quant_unknown";
  }
  const char* act_quant_name = act_quant.AsString().c_str();
  if (std::strcmp(act_quant_name, "none") == 0) {
    parsed->act_quant = RotatedLinearActQuant::kNone;
  } else if (std::strcmp(act_quant_name, "dynamic_int8") == 0) {
    parsed->act_quant = RotatedLinearActQuant::kDynamicInt8;
  } else if (std::strcmp(act_quant_name, "static_int8") == 0) {
    parsed->act_quant = RotatedLinearActQuant::kStaticInt8;
  } else {
    return "act_quant_unknown";
  }
  // A scale is checked wherever it is given, and used by static_int8 only.
  float in_scale = 0.0f;
  if (!detail::ScaleAttribute(attributes, "in_scale", &in_scale)) {
    return "in_scale_invalid";
  }
  if (parsed->act_quant == RotatedLinearActQuant::kStaticInt8) {
    if (in_scale == 0.0f) {
      return "in_scale_missing";
    }
    parsed->in_scale = in_scale;
  }
  if (!detail::ScaleAttribute(attributes, "out_scale", &parsed->out_scale)) {
    return "out_scale_invalid";
  }

  // The optional operands: each index attribute names one, no two the same,
  // and every operand past the weight is named.
  int* const indexes[] = {&parsed->bias_input, &parsed->rot_d_input,
                          &parsed->rot_m_input};
  const char* const index_keys[] = {"bias_idx", "rot_d_idx", "rot_m_idx"};
  size_t named = 0;
  for (int i = 0; i < 3; ++i) {
    if (const char* reason = detail::OperandIndex(attributes, index_keys[i],
                                                  inputs.size(), indexes[i]);
        reason != nullptr) {
      return reason;
    }
    if (*indexes[i] < 0) {
      continue;
    }
    ++named;
    for (int j = 0; j < i; ++j) {
      if (*indexes[j] == *indexes[i]) {
        return "index_duplicate";
      }
    }
  }
  if (parsed->rot_m_input >= 0 && parsed->rot_d_input < 0) {
    return "rot_m_without_rot_d";
  }
  if (inputs.size() != 2 + named) {
    return "input_count";
  }

  // x [.., in_features]: a float value of the graph of rank 2 to 4.
  const auto& x = inputs[0];
  if (x.HasWeights()) {
    return "x_constant";
  }
  const auto x_type = x.RankedTensorType();
  if (!x_type || x_type->Layout().Rank() < 2 || x_type->Layout().Rank() > 4) {
    return "x_rank";
  }
  if (!detail::IsFloatType(x_type->ElementType()) ||
      x.QTypeId() != kLiteRtQuantizationNone) {
    return "x_dtype";
  }
  const auto x_dims = x_type->Layout().Dimensions();
  const size_t rank = x_dims.size();
  parsed->rows = 1;
  for (size_t i = 0; i < rank; ++i) {
    if (x_dims[i] <= 0) {
      return "x_dynamic_shape";
    }
    if (i + 1 < rank) {
      if (static_cast<int64_t>(x_dims[i]) >
          std::numeric_limits<int32_t>::max() / parsed->rows) {
        return "x_rows_overflow";
      }
      parsed->rows *= x_dims[i];
    }
  }

  // The weight [out_features, in_features].
  const auto& weight = inputs[1];
  if (!weight.IsConstant()) {
    return "weight_not_constant";
  }
  if (!detail::ConstantMatrixDims(weight, &parsed->out_features,
                                  &parsed->in_features)) {
    return "weight_rank";
  }
  if (parsed->in_features != x_dims[rank - 1]) {
    return "in_features_mismatch";
  }
  const ElementType weight_type = weight.ElementType();
  const uint64_t weight_count =
      static_cast<uint64_t>(parsed->out_features) * parsed->in_features;
  const uint64_t weight_bytes = detail::PackedBytes(weight_type, weight_count);
  if (weight_bytes == 0) {
    return "weight_dtype";
  }
  if (weight.Weights().Bytes().size() != weight_bytes) {
    return "weight_bytes";
  }
  if (detail::IsFloatType(weight_type)) {
    if (weight.QTypeId() != kLiteRtQuantizationNone) {
      return "weight_quantization";
    }
    if (weight_bytes > max_float_weight_bytes) {
      return "weight_float_too_large";
    }
    parsed->weight_bits = 0;
    parsed->weight_quantization = RotatedLinearQuantization::kFloat;
  } else {
    parsed->weight_bits = weight_type == ElementType::Int8
                              ? 8
                              : (weight_type == ElementType::Int4 ? 4 : 2);
    bool positive_scales = false;
    bool zero = false;
    if (detail::AffineRecord(weight, parsed->out_features,
                             &parsed->weight_quantization, &positive_scales,
                             &zero)) {
      if (!positive_scales) {
        return "weight_scale";
      }
      // The products read the codes as q * scale.
      if (!zero) {
        return "weight_zero_point";
      }
    } else if (weight_type == ElementType::Int4 &&
               detail::BlocksOf32Record(weight, parsed->out_features,
                                        parsed->in_features)) {
      parsed->weight_quantization = RotatedLinearQuantization::kBlocksOf32;
    } else if (weight_type == ElementType::Int2 &&
               detail::CenteredInt2BlockwiseRecord(weight, parsed->out_features,
                                                   parsed->in_features,
                                                   &positive_scales, &zero)) {
      if (!positive_scales) {
        return "weight_scale";
      }
      if (!zero) {
        return "weight_zero_point";
      }
      parsed->weight_quantization = RotatedLinearQuantization::kPerRow;
      parsed->weight_centered_record = true;
    } else {
      return "weight_quantization";
    }
  }

  // y [.., out_features], of the type of x.
  const auto& y = outputs[0];
  const auto y_type = y.RankedTensorType();
  if (!y_type || y_type->ElementType() != x_type->ElementType() ||
      y.QTypeId() != kLiteRtQuantizationNone) {
    return "output_dtype";
  }
  const auto y_dims = y_type->Layout().Dimensions();
  if (y_dims.size() != rank || y_dims[rank - 1] != parsed->out_features) {
    return "output_shape";
  }
  for (size_t i = 0; i + 1 < rank; ++i) {
    if (y_dims[i] != x_dims[i]) {
      return "output_shape";
    }
  }

  // The bias [out_features].
  if (parsed->bias_input >= 0) {
    const auto& bias = inputs[parsed->bias_input];
    const auto bias_type = bias.RankedTensorType();
    if (!bias.IsConstant() || !bias_type || bias_type->Layout().Rank() != 1 ||
        bias_type->Layout().Dimensions()[0] != parsed->out_features ||
        !detail::IsFloatType(bias_type->ElementType()) ||
        bias.QTypeId() != kLiteRtQuantizationNone ||
        bias.Weights().Bytes().size() !=
            detail::PackedBytes(bias_type->ElementType(),
                                static_cast<uint64_t>(parsed->out_features))) {
      return "bias_tensor";
    }
  }

  // The rotation factors [rot_d, rot_d] and [rot_m, rot_m].
  if (parsed->rot_d_input >= 0) {
    if (const char* reason =
            detail::RotationReason(inputs[parsed->rot_d_input], "rot_d_tensor",
                                   "rot_d_dims", &parsed->rot_d);
        reason != nullptr) {
      return reason;
    }
    if (parsed->in_features % parsed->rot_d != 0) {
      return "rot_d_dims";
    }
    parsed->rot_m = parsed->in_features / parsed->rot_d;
  }
  if (parsed->rot_m_input >= 0) {
    int32_t size = 0;
    if (const char* reason = detail::RotationReason(
            inputs[parsed->rot_m_input], "rot_m_tensor", "rot_m_dims", &size);
        reason != nullptr) {
      return reason;
    }
    if (size != parsed->rot_m) {
      return "rot_m_dims";
    }
  }
  return nullptr;
}

namespace rotated_linear_internal {

// The code `index` of `bits` bits (8, 4 or 2) in densely packed `bytes`:
// two's complement, the first code in the low bits of the first byte.
inline int PackedCode(const uint8_t* bytes, size_t index, int bits) {
  const int per_byte = 8 / bits;
  const int raw = (bytes[index / per_byte] >> ((index % per_byte) * bits)) &
                  ((1 << bits) - 1);
  const int sign = 1 << (bits - 1);
  return (raw ^ sign) - sign;
}

}  // namespace rotated_linear_internal

// The values of a constant operand [rows, columns] that ParseRotatedLinear
// took, dequantized on the host: a rotation factor, a bias (one row), or a
// weight, each (code - zero_point) * scale with the scale and zero point of
// its row, of the tensor, or of its row and block of 32 columns. A centered
// weight gives its symmetric part, code * scale. False if the tensor is not
// such an operand.
inline bool RotatedLinearConstantValues(const litert::compiler::Tensor& tensor,
                                        int32_t rows, int32_t columns,
                                        std::vector<float>* values) {
  namespace detail = rotated_linear_internal;
  using litert::ElementType;
  const size_t count = static_cast<size_t>(rows) * columns;
  const ElementType type = tensor.ElementType();
  const auto bytes = tensor.Weights().Bytes();
  if (rows <= 0 || columns <= 0 ||
      bytes.size() != detail::PackedBytes(type, count) || bytes.empty()) {
    return false;
  }
  values->resize(count);
  if (detail::IsFloatType(type)) {
    detail::ReadFloats(bytes.data(), type, count, values->data());
    return true;
  }
  const int bits =
      type == ElementType::Int8 ? 8 : (type == ElementType::Int4 ? 4 : 2);
  if (tensor.QTypeId() == kLiteRtQuantizationBlockWise) {
    if (detail::BlocksOf32Record(tensor, rows, columns)) {
      const litert::compiler::Tensor scales(
          tensor.Context(), tensor.BlockWiseQuantization().scales);
      const int32_t blocks = columns / 32;
      std::vector<float> block_scales(static_cast<size_t>(rows) * blocks);
      detail::ReadFloats(scales.Weights().Bytes().data(), scales.ElementType(),
                         block_scales.size(), block_scales.data());
      for (size_t i = 0; i < count; ++i) {
        (*values)[i] =
            static_cast<float>(detail::PackedCode(bytes.data(), i, bits)) *
            block_scales[(i / columns) * blocks + (i % columns) / 32];
      }
      return true;
    }
    bool positive_scales = false;
    bool centered_zp = false;
    if (type == ElementType::Int2 &&
        detail::CenteredInt2BlockwiseRecord(tensor, rows, columns,
                                            &positive_scales, &centered_zp) &&
        positive_scales && centered_zp) {
      const litert::compiler::Tensor scales(
          tensor.Context(), tensor.BlockWiseQuantization().scales);
      std::vector<float> row_scales(static_cast<size_t>(rows));
      detail::ReadFloats(scales.Weights().Bytes().data(), scales.ElementType(),
                         row_scales.size(), row_scales.data());
      for (size_t i = 0; i < count; ++i) {
        (*values)[i] =
            static_cast<float>(detail::PackedCode(bytes.data(), i, bits)) *
            row_scales[i / columns];
      }
      return true;
    }
    return false;
  }
  RotatedLinearQuantization quantization = RotatedLinearQuantization::kFloat;
  bool positive_scales = false;
  bool zero = false;
  if (!detail::AffineRecord(tensor, rows, &quantization, &positive_scales,
                            &zero)) {
    return false;
  }
  const bool per_tensor = quantization == RotatedLinearQuantization::kPerTensor;
  for (int32_t row = 0; row < rows; ++row) {
    const float scale = per_tensor
                            ? tensor.PerTensorQuantization().scale
                            : tensor.PerChannelQuantization().scales[row];
    const int64_t zero_point =
        per_tensor ? tensor.PerTensorQuantization().zero_point
                   : tensor.PerChannelQuantization().zero_points[row];
    for (int32_t column = 0; column < columns; ++column) {
      const size_t i = static_cast<size_t>(row) * columns + column;
      (*values)[i] =
          static_cast<float>(detail::PackedCode(bytes.data(), i, bits) -
                             zero_point) *
          scale;
    }
  }
  return true;
}

// The scale of each row of a weight with a record per row, per tensor, or a
// per-row centered INT2 blockwise record. False for another weight.
inline bool RotatedLinearRowScales(const litert::compiler::Tensor& weight,
                                   int32_t rows, std::vector<float>* scales) {
  if (weight.QTypeId() == kLiteRtQuantizationPerTensor) {
    scales->assign(rows, weight.PerTensorQuantization().scale);
    return true;
  }
  if (weight.QTypeId() == kLiteRtQuantizationBlockWise) {
    const auto q = weight.BlockWiseQuantization();
    if (q.scales == nullptr || q.zero_points == nullptr) {
      return false;
    }
    const litert::compiler::Tensor scale_tensor(weight.Context(), q.scales);
    const auto scale_type = scale_tensor.RankedTensorType();
    if (!scale_tensor.HasWeights() || !scale_type ||
        !rotated_linear_internal::IsFloatType(scale_tensor.ElementType())) {
      return false;
    }
    const auto sdims = scale_type->Layout().Dimensions();
    const bool per_row_shape =
        (sdims.size() == 2 && sdims[0] == rows && sdims[1] == 1) ||
        (sdims.size() == 1 && sdims[0] == rows);
    if (!per_row_shape ||
        scale_tensor.Weights().Bytes().size() !=
            rotated_linear_internal::PackedBytes(scale_tensor.ElementType(),
                                                 static_cast<uint64_t>(rows))) {
      return false;
    }
    scales->resize(static_cast<size_t>(rows));
    rotated_linear_internal::ReadFloats(
        scale_tensor.Weights().Bytes().data(), scale_tensor.ElementType(),
        static_cast<size_t>(rows), scales->data());
    return true;
  }
  if (weight.QTypeId() != kLiteRtQuantizationPerChannel) {
    return false;
  }
  const auto q = weight.PerChannelQuantization();
  if (q.scales == nullptr || q.num_channels != static_cast<uint64_t>(rows)) {
    return false;
  }
  scales->assign(q.scales, q.scales + rows);
  return true;
}

// What the composites that a partition lowered are, for one line of the
// compile log.
struct RotatedLinearCounts {
  int ops = 0;
  // By rotation: none, rot_d alone, rot_d and rot_m.
  int rot_none = 0;
  int rot_d = 0;
  int rot_dm = 0;
  int act_none = 0;
  int act_dynamic_int8 = 0;
  int act_static_int8 = 0;
  int out_scale = 0;
  int bias = 0;
  // By the weight's type; centered weights are also in w_int2.
  int w_int2 = 0;
  int w_int4 = 0;
  int w_int8 = 0;
  int w_float = 0;
  int w_centered = 0;
  // By the product: the CUDA GEMV over a few rows, the CUDA GEMM over many,
  // TensorRT's layers.
  int product_gemv = 0;
  int product_gemm = 0;
  int product_tensorrt = 0;
  // The composites that read the rotated and quantized activations another
  // one had computed.
  int memo_hits = 0;
  // The prologue plugin launches emitted for rotated or dynamic-INT8 inputs.
  int prologue = 0;
  // The rotated-linear group plugins emitted and the composites lowered inside
  // them.
  int groups = 0;
  int group_members = 0;
};

// Counts `op` in every field of `counts` but the products and the memo hits.
inline void CountRotatedLinear(const RotatedLinearOp& op,
                               RotatedLinearCounts* counts) {
  ++counts->ops;
  ++(op.rot_d_input < 0
         ? counts->rot_none
         : (op.rot_m_input < 0 ? counts->rot_d : counts->rot_dm));
  ++(op.act_quant == RotatedLinearActQuant::kNone
         ? counts->act_none
         : (op.act_quant == RotatedLinearActQuant::kDynamicInt8
                ? counts->act_dynamic_int8
                : counts->act_static_int8));
  counts->out_scale += op.out_scale > 0.0f ? 1 : 0;
  counts->bias += op.bias_input >= 0 ? 1 : 0;
  ++(op.weight_bits == 2
         ? counts->w_int2
         : (op.weight_bits == 4
                ? counts->w_int4
                : (op.weight_bits == 8 ? counts->w_int8 : counts->w_float)));
  counts->w_centered += op.CenteredWeight() ? 1 : 0;
}

// The line of the compile log for the composites of a partition, lowered in
// the form `form` of dynamic_int8.
inline std::string RotatedLinearSummaryLine(const RotatedLinearCounts& counts,
                                            RotatedLinearDynamicInt8 form) {
  const auto field = [](const char* name, int value) {
    return std::string(" ") + name + "=" + std::to_string(value);
  };
  std::string line =
      "NVIDIA TensorRT-RTX odml.rotated_linear summary:" +
      field("ops", counts.ops) + field("rot_none", counts.rot_none) +
      field("rot_d", counts.rot_d) + field("rot_dm", counts.rot_dm) +
      field("act_none", counts.act_none) +
      field("act_dynamic_int8", counts.act_dynamic_int8) +
      field("act_static_int8", counts.act_static_int8) +
      " form=" + RotatedLinearDynamicInt8Name(form) +
      field("out_scale", counts.out_scale) + field("bias", counts.bias) +
      field("w_int2", counts.w_int2) + field("w_int4", counts.w_int4) +
      field("w_int8", counts.w_int8) + field("w_float", counts.w_float) +
      field("w_centered", counts.w_centered) +
      field("product_gemv", counts.product_gemv) +
      field("product_gemm", counts.product_gemm) +
      field("product_tensorrt", counts.product_tensorrt) +
      field("memo_hits", counts.memo_hits) + field("prologue", counts.prologue);
  if (counts.groups > 0) {
    line += field("groups", counts.groups) +
            field("group_members", counts.group_members);
  }
  return line;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_OP_H_
