/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

#include "litert_compiler/quantization/common/quantization_lib/quantization_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "litert_compiler/quantization/ir/QuantizeUtils.h"

namespace mlir {

// This includes the interface class definition. It couldn't be in a namespace
// because the table gen doesn't emit the namespace when it is used.
#include "litert_compiler/quantization/common/quantization_lib/quantization_interface.cc.inc"

namespace litert_compiler::tfl {

std::optional<SmallVector<float>> GetF32Values(const Attribute attr) {
  if (const auto dense = dyn_cast_or_null<DenseFPElementsAttr>(attr)) {
    if (!dense.getElementType().isF32()) return std::nullopt;
    return llvm::to_vector(dense.getValues<float>());
  }
  const auto resource = dyn_cast_or_null<DenseResourceElementsAttr>(attr);
  if (!resource || !resource.getElementType().isF32()) return std::nullopt;
  const AsmResourceBlob* blob = resource.getRawHandle().getBlob();
  if (!blob) return std::nullopt;
  const ArrayRef<char> data = blob->getData();
  const int64_t num_elements = resource.getNumElements();
  if (data.size() != static_cast<size_t>(num_elements) * sizeof(float)) {
    return std::nullopt;
  }
  SmallVector<float> values(num_elements);
  std::memcpy(values.data(), data.data(), data.size());
  return values;
}

namespace {

// Returns the values of a dense floating-point constant of any width, or of a
// resource-backed f32 constant.
std::optional<SmallVector<double>> GetFloatValues(const Attribute attr) {
  if (const auto dense = dyn_cast_or_null<DenseFPElementsAttr>(attr)) {
    SmallVector<double> values;
    values.reserve(dense.getNumElements());
    for (const APFloat& value : dense.getValues<APFloat>()) {
      values.push_back(FloatAttr::getValueAsDouble(value));
    }
    return values;
  }
  const std::optional<SmallVector<float>> f32_values = GetF32Values(attr);
  if (!f32_values) return std::nullopt;
  return SmallVector<double>(f32_values->begin(), f32_values->end());
}

}  // namespace

// TODO(fengliuai): promote this utility method to mlir QuantOps.
TypeAttr RescaleQuantizedType(const Type input, const Attribute factor) {
  const std::optional<SmallVector<double>> factor_values =
      GetFloatValues(factor);
  if (!factor_values) return {};
  const auto element_type =
      quant::QuantizedType::getQuantizedElementType(input);
  if (!element_type) return {};
  if (const auto qtype =
          dyn_cast<quant::UniformQuantizedPerAxisType>(element_type)) {
    const ArrayRef<double> scales = qtype.getScales();
    const int64_t num_factors = factor_values->size();
    if (static_cast<int64_t>(scales.size()) != num_factors && num_factors != 1)
      return {};
    SmallVector<double, 4> new_scales;
    new_scales.reserve(scales.size());
    if (num_factors == 1) {
      const double factor_val = std::fabs((*factor_values)[0]);
      for (const double scale : scales) {
        new_scales.push_back(scale * factor_val);
      }
    } else {
      auto scales_iter = scales.begin();
      for (const double f : *factor_values) {
        new_scales.push_back(*scales_iter * std::fabs(f));
        ++scales_iter;
      }
    }
    // We are assuming symmetric quantization.
    auto new_ele_type = quant::UniformQuantizedPerAxisType::get(
        qtype.getFlags(), qtype.getStorageType(), qtype.getExpressedType(),
        new_scales, qtype.getZeroPoints(), qtype.getQuantizedDimension(),
        qtype.getStorageTypeMin(), qtype.getStorageTypeMax());
    if (const auto new_type = new_ele_type.castFromExpressedType(
            quant::QuantizedType::castToExpressedType(input))) {
      return TypeAttr::get(new_type);
    }
  } else if (const auto qtype =
                 dyn_cast<quant::UniformQuantizedType>(element_type)) {
    if (factor_values->size() != 1) return {};
    const double factor_val = std::fabs((*factor_values)[0]);
    const double new_scale = qtype.getScale() * factor_val;
    auto new_ele_type = quant::UniformQuantizedType::get(
        qtype.getFlags(), qtype.getStorageType(), qtype.getExpressedType(),
        new_scale, qtype.getZeroPoint(), qtype.getStorageTypeMin(),
        qtype.getStorageTypeMax());
    if (const auto new_type = new_ele_type.castFromExpressedType(
            quant::QuantizedType::castToExpressedType(input))) {
      return TypeAttr::get(new_type);
    }
  }
  return {};
}

quant::QuantizedType GetUniformQuantizedTypeForBias(
    const std::vector<quant::QuantizedType>& op_types,
    const int adjusted_quant_dim, const bool legacy_float_scale) {
  if (op_types.empty()) return {};

  size_t axis_size = 1;
  int32_t quant_dim = -1;
  Type expressed_type;
  // Requires all the op types are valid UniformQuantizedTypes or
  // UniformQuantizedPerAxisTypes and also have same expressed type. For all
  // the UniformQuantizedPerAxisTypes, the quantization dimension index and
  // dimension sizes are same.
  for (const auto op_type : op_types) {
    if (!op_type) return {};
    if (expressed_type && expressed_type != op_type.getExpressedType()) {
      return {};
    }
    expressed_type = op_type.getExpressedType();

    if (const auto type =
            dyn_cast<quant::UniformQuantizedPerAxisType>(op_type)) {
      if (axis_size != 1 && axis_size != type.getScales().size()) return {};
      if (quant_dim != -1 && quant_dim != type.getQuantizedDimension())
        return {};
      axis_size = type.getScales().size();
      quant_dim = type.getQuantizedDimension();
    } else if (!isa<quant::UniformQuantizedType>(op_type)) {
      return {};
    }
  }

  // The scale from the UniformQuantizedTypes is broadcasted if there are
  // UniformQuantizedPerAxisTypes.
  SmallVector<double, 4> scales(axis_size, 1.0);
  for (const auto op_type : op_types) {
    if (const auto type =
            dyn_cast<quant::UniformQuantizedPerAxisType>(op_type)) {
      for (const auto& index_scale : llvm::enumerate(type.getScales())) {
        scales[index_scale.index()] *= index_scale.value();
      }
    } else if (const auto type =
                   dyn_cast<quant::UniformQuantizedType>(op_type)) {
      for (int index = 0; index < axis_size; ++index) {
        scales[index] *= type.getScale();
      }
    }
  }
  if (legacy_float_scale) {
    for (int i = 0; i < scales.size(); ++i) {
      scales[i] = static_cast<float>(scales[i]);
    }
  }

  // Builds the result quantized type, which has signed 32 bits storage type.
  Builder builder(expressed_type.getContext());
  const IntegerType storage_type = builder.getIntegerType(32);
  const int64_t storage_type_min =
      quant::QuantizedType::getDefaultMinimumForInteger(/*isSigned=*/true, 32);
  const int64_t storage_type_max =
      quant::QuantizedType::getDefaultMaximumForInteger(/*isSigned=*/true, 32);
  if (axis_size == 1) {
    return quant::UniformQuantizedType::getChecked(
        builder.getUnknownLoc(),
        /*flags=*/true, storage_type, expressed_type, scales[0],
        /*zeroPoint=*/0, storage_type_min, storage_type_max);
  } else {
    SmallVector<int64_t, 4> zero_points(axis_size, 0);
    // If the bias is a 1-D tensor, set the `quantizedDimension` to 0.
    // If the bias rank is larger than 1 because it was already broadcasted
    // to match the output shape, use the last index.
    return quant::UniformQuantizedPerAxisType::getChecked(
        builder.getUnknownLoc(),
        /*flags=*/true, storage_type, expressed_type, scales, zero_points,
        /*quantizedDimension=*/std::max(adjusted_quant_dim, 0),
        storage_type_min, storage_type_max);
  }
}

ElementsAttr Quantize(const Attribute real_value, const Type tensor_type) {
  if (const auto q_type =
          quant::QuantizedType::getQuantizedElementType(tensor_type)) {
    Type converted_type;
    return dyn_cast_or_null<ElementsAttr>(
        litert_compiler::quantfork::quantizeAttr(real_value, q_type,
                                                 converted_type));
  }
  return {};
}

quant::UniformQuantizedType GetFixedOutputRange(
    const bool is_signed, const int bit_width, const Type tensor_type,
    const double scale, int64_t zero_point, int64_t storage_min,
    int64_t storage_max) {
  const auto result_type = cast<ShapedType>(tensor_type);
  if (!isa<FloatType>(result_type.getElementType())) return {};
  Builder builder(result_type.getContext());

  // Only support 8-bits and 16-bits
  if (bit_width != 8 && bit_width != 16) return {};
  const IntegerType storage_type = builder.getIntegerType(bit_width);
  if (!is_signed && bit_width == 8) {
    zero_point += 128;
    storage_min += 128;
    storage_max += 128;
  }
  return quant::UniformQuantizedType::getChecked(
      builder.getUnknownLoc(), is_signed, storage_type,
      result_type.getElementType(), scale, zero_point, storage_min,
      storage_max);
}

quant::UniformQuantizedType GetFixedOutputRange(const bool is_signed,
                                                const int bit_width,
                                                const Type tensor_type,
                                                const double scale,
                                                const int64_t zero_point) {
  return GetFixedOutputRange(is_signed, bit_width, tensor_type, scale,
                             zero_point,
                             /*storage_min=*/-(1 << (bit_width - 1)),
                             /*storage_max=*/(1 << (bit_width - 1)) - 1);
}

LogicalResult VerifySameScales(Operation* op) {
  auto same_scale_op = cast<SameScalesOpInterface>(op);

  SmallVector<QuantizedType, 4> collected_quant_params;
  for (Value input : op->getOperands()) {
    QuantizedType quant_params =
        QuantizedType::getQuantizedElementType(input.getType());
    // Skip non-quantizable operands.
    if (quant_params) {
      collected_quant_params.push_back(quant_params);
    }
  }

  for (Value output : op->getResults()) {
    const QuantizedType quant_params =
        QuantizedType::getQuantizedElementType(output.getType());
    // Skip non-quantizable results.
    if (quant_params) {
      collected_quant_params.push_back(quant_params);
    }
  }

  if (collected_quant_params.size() <= 1) return success();
  const auto& expected_params = collected_quant_params[0];
  for (int i = 1; i < collected_quant_params.size(); ++i) {
    const auto& compared_params = collected_quant_params[i];
    // For some ops (such as Transpose or Squeeze), the quantized axis might not
    // be the same, this function only verifies the scale and zero point in
    // that case. The quantized axis should be verified in their own verifier
    // method.
    if (!same_scale_op.RequiredSameQuantizedAxes()) {
      const auto expected_per_axis_qtype =
          dyn_cast<quant::UniformQuantizedPerAxisType>(expected_params);
      const auto compared_per_axis_qtype =
          dyn_cast<quant::UniformQuantizedPerAxisType>(compared_params);
      if (expected_per_axis_qtype && compared_per_axis_qtype &&
          llvm::equal(expected_per_axis_qtype.getScales(),
                      compared_per_axis_qtype.getScales()) &&
          llvm::equal(expected_per_axis_qtype.getZeroPoints(),
                      compared_per_axis_qtype.getZeroPoints()) &&
          expected_params.getStorageType() ==
              compared_params.getStorageType() &&
          expected_params.getExpressedType() ==
              compared_params.getExpressedType()) {
        continue;
      }
      const auto expected_sub_channel_qtype =
          dyn_cast<quant::UniformQuantizedSubChannelType>(expected_params);
      const auto compared_sub_channel_qtype =
          dyn_cast<quant::UniformQuantizedSubChannelType>(compared_params);
      if (expected_sub_channel_qtype && compared_sub_channel_qtype &&
          expected_sub_channel_qtype.getScales() ==
              compared_sub_channel_qtype.getScales() &&
          expected_sub_channel_qtype.getZeroPoints() ==
              compared_sub_channel_qtype.getZeroPoints() &&
          expected_sub_channel_qtype.getBlockSizes() ==
              compared_sub_channel_qtype.getBlockSizes() &&
          expected_params.getStorageType() ==
              compared_params.getStorageType() &&
          expected_params.getExpressedType() ==
              compared_params.getExpressedType()) {
        continue;
      }
    }
    // Same quantization parameters are always ok.
    if (expected_params == compared_params) continue;
    // If the quantization parameters are not the same, as long as it has the
    // same storage type and the op interface doesn't require same scale
    // constraint for this storage type, it is still ok.
    if (expected_params.isSigned() == compared_params.isSigned() &&
        expected_params.getStorageTypeIntegralWidth() ==
            compared_params.getStorageTypeIntegralWidth() &&
        !same_scale_op.RequiredSameOperandsAndResultsScale(
            expected_params.isSigned(),
            expected_params.getStorageTypeIntegralWidth()))
      continue;

    std::string err_msg =
        "quantization parameters violate the same scale constraint: ";
    llvm::raw_string_ostream os(err_msg);
    expected_params.print(os);
    os << " vs. ";
    compared_params.print(os);
    os.flush();
    return op->emitOpError(err_msg);
  }
  return success();
}

}  // namespace litert_compiler::tfl
}  // namespace mlir
