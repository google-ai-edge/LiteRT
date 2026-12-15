/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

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

#include "litert_compiler/transforms/quantization/quant_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <tuple>
#include <vector>

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "litert_compiler/ir/tfl_ops.h"
#include "litert_compiler/quantization/common/quantization_lib/quantization_interface.h.inc"
#include "litert_compiler/quantization/common/quantization_lib/quantization_traits.h"
#include "litert_compiler/transforms/tfl_passes.h"  // IWYU pragma: keep

namespace mlir::litert_compiler::tfl {

namespace {

struct PropagatedQuantType {
  quant::QuantizedType qtype;
  bool is_from_result;
  bool is_propagated;

  // For sorting. Higher priority comes first.
  // Priority 1: non-propagated > propagated
  // Priority 2: result > operand
  bool operator<(const PropagatedQuantType& other) const {
    return std::make_tuple(!is_propagated, is_from_result) >
           std::make_tuple(!other.is_propagated, other.is_from_result);
  }
};

// A struct to hold the quantization information for a value.
struct QuantInfo {
  quant::QuantizedType qtype;
  // Whether the quantize op has the "propagated" attribute.
  bool is_propagated;
};

// Returns the quantized type from a `tfl.quantize` op if it is the only user
// of `value`.
//
//   value -> tfl.quantize
//
std::optional<QuantInfo> GetDefiningQuantInfo(mlir::Value value) {
  // If `value` has multiple uses, the `tfl.quantize` op cannot be fused with
  // `value`'s defining op. In this case, quantization parameter propagation is
  // not beneficial, so this function returns `std::nullopt`.
  if (!value.hasOneUse()) {
    return std::nullopt;
  }
  auto q_op = dyn_cast_or_null<litert_compiler::tfl::QuantizeOp>(value.use_begin().getUser());
  if (!q_op) {
    return std::nullopt;
  }
  auto qtype = cast<quant::QuantizedType>(q_op.getQtype().getElementType());
  bool is_propagated = q_op->hasAttr(kPropagatedQuantizeOpAttr);
  return {{qtype, is_propagated}};
}

// Returns the quantized type and whether it is propagated if the value is
// an output of a Dequantize op.
//
//  QuantizeOp -> DequantizeOp -> value
//
// This function returns the quantized type of the QuantizeOp and whether it is
// propagated.
std::optional<QuantInfo> GetProducingQuantInfo(mlir::Value value) {
  auto dq_op = dyn_cast_or_null<litert_compiler::tfl::DequantizeOp>(value.getDefiningOp());
  if (!dq_op) {
    return std::nullopt;
  }
  auto q_op =
      dyn_cast_or_null<litert_compiler::tfl::QuantizeOp>(dq_op.getInput().getDefiningOp());
  if (!q_op) {
    // It can be a constant with quantized type. This is not a propagated Q.
    if (auto qtype = dyn_cast<quant::QuantizedType>(
            getElementTypeOrSelf(dq_op.getInput().getType()))) {
      return {{qtype, /*is_propagated=*/false}};
    }
    return std::nullopt;
  }

  auto qtype = cast<quant::QuantizedType>(q_op.getQtype().getElementType());
  bool is_propagated = q_op->hasAttr(kPropagatedQuantizeOpAttr);
  return {{qtype, is_propagated}};
}

std::vector<PropagatedQuantType> GetPropagatedQuantTypes(
    SameScalesOpInterface same_scales_op) {
  std::vector<PropagatedQuantType> propagated_types;
  mlir::Operation* op = same_scales_op.getOperation();

  for (mlir::Value result : op->getResults()) {
    if (auto res = GetDefiningQuantInfo(result)) {
      propagated_types.push_back(
          {res->qtype, /*is_from_result=*/true, res->is_propagated});
    }
  }

  for (mlir::Value operand : op->getOperands()) {
    if (auto res = GetProducingQuantInfo(operand)) {
      propagated_types.push_back(
          {res->qtype, /*is_from_result=*/false, res->is_propagated});
    }
  }
  return propagated_types;
}

}  // namespace

std::optional<quant::QuantizedType> GetQTypeFromDefiningDequantize(
    mlir::Value value) {
  mlir::Operation* op = value.getDefiningOp();
  litert_compiler::tfl::DequantizeOp dq_op = dyn_cast_or_null<litert_compiler::tfl::DequantizeOp>(op);
  if (!dq_op) {
    return std::nullopt;
  }
  if (auto qtype = dyn_cast<quant::QuantizedType>(
          getElementTypeOrSelf(dq_op.getInput().getType()))) {
    return qtype;
  }
  return std::nullopt;
}

std::optional<quant::QuantizedType> GetQTypeFromConsumingQuantize(
    mlir::Value value) {
  if (!value.hasOneUse()) {
    return std::nullopt;
  }
  mlir::Operation* op = value.use_begin().getUser();
  litert_compiler::tfl::QuantizeOp q_op = dyn_cast_or_null<litert_compiler::tfl::QuantizeOp>(op);
  if (!q_op) {
    return std::nullopt;
  }
  // The element type of the result of the quantize op is the quantized type.
  return cast<quant::QuantizedType>(getElementTypeOrSelf(q_op.getType()));
}

std::optional<quant::QuantizedType> GetPropagatedType(
    SameScalesOpInterface same_scales_op) {
  auto propagated_types = GetPropagatedQuantTypes(same_scales_op);
  if (propagated_types.empty()) return std::nullopt;
  std::sort(propagated_types.begin(), propagated_types.end());
  return propagated_types.front().qtype;
}

// Sets the insertion point for the rewriter safely. If the value is an op
// result, it sets the insertion point after the defining op. If the value is a
// block argument, it sets the insertion point to the start of the block.
static LogicalResult SetInsertionPointAfterDefiningOp(
    mlir::Value value, PatternRewriter& rewriter) {
  mlir::Operation* defining_op = value.getDefiningOp();
  if (defining_op) {
    // It's an operation result, insert after the defining op.
    rewriter.setInsertionPointAfter(defining_op);
  } else if (auto block_arg = dyn_cast<BlockArgument>(value)) {
    // It's a block argument, insert at the start of its owner block.
    rewriter.setInsertionPointToStart(block_arg.getOwner());
  } else {
    // Handle other unexpected cases, maybe emit an error or return.
    emitError(value.getLoc(),
              "Value is neither an op result nor a block argument.");
    return failure();
  }
  return success();
}

LogicalResult InsertQDQ(mlir::Value value, quant::QuantizedType qtype,
                        PatternRewriter& rewriter, mlir::Operation* target_op) {
  if (failed(SetInsertionPointAfterDefiningOp(value, rewriter))) {
    return failure();
  }

  // The new RankedTensorType with the element type being the quantized type.
  auto shaped_type = dyn_cast<mlir::ShapedType>(value.getType());
  if (!shaped_type) {
    return failure();
  }
  RankedTensorType result_type =
      RankedTensorType::get(shaped_type.getShape(), qtype);

  // Reuse a quantize op of `value` to the same type, so that `value` is not
  // quantized twice. It only depends on `value`, so it can move up to the
  // insertion point to dominate the uses.
  litert_compiler::tfl::QuantizeOp quantize = nullptr;
  for (mlir::Operation* user : value.getUsers()) {
    auto q_op = dyn_cast<litert_compiler::tfl::QuantizeOp>(user);
    if (q_op && q_op.getType() == result_type &&
        q_op->getBlock() == rewriter.getInsertionBlock()) {
      quantize = q_op;
      break;
    }
  }
  if (quantize) {
    if (rewriter.getInsertionPoint() != Block::iterator(quantize)) {
      rewriter.moveOpBefore(quantize, rewriter.getInsertionBlock(),
                            rewriter.getInsertionPoint());
    }
    rewriter.setInsertionPointAfter(quantize);
  } else {
    quantize = litert_compiler::tfl::QuantizeOp::create(
        rewriter, value.getLoc(), result_type, value,
        TypeAttr::get(result_type));
    // mark this quantize as a propagated Quantize.
    quantize->setAttr(kPropagatedQuantizeOpAttr, rewriter.getUnitAttr());
  }

  auto dequantize = litert_compiler::tfl::DequantizeOp::create(rewriter, value.getLoc(),
                                              value.getType(), quantize);

  rewriter.replaceUsesWithIf(value, dequantize, [&](OpOperand& use) {
    // we have value -> Q -> dequantize so Q is already a "use" which we
    // need to keep.
    if (use.getOwner() == quantize) {
      return false;
    }
    // If a target_op is set, only replace the uses on that target.
    // This is helpful in the following case:
    // const -> [value] -> [use1] -> op1
    //                  \
    //                   \- [use2] -> op2
    //
    // In this case, we need to to be able to insert a QDQ only on once of the
    // uses and not necessarily all.
    if (target_op && use.getOwner() != target_op) {
      return false;
    }
    return true;
  });
  return success();
}

namespace {

bool IsSignedInt8UniformQuantized(mlir::Type type) {
  auto qtype =
      mlir::dyn_cast<quant::UniformQuantizedType>(getElementTypeOrSelf(type));
  return qtype && qtype.isSigned() && qtype.getStorageTypeIntegralWidth() == 8;
}

bool IsFloat32OrFloat16(mlir::Type type) {
  mlir::Type ele_type = getElementTypeOrSelf(type);
  return ele_type.isF32() || ele_type.isF16();
}

bool IsConstantQuantizedValue(mlir::Value value) {
  if (value.getDefiningOp<QConstOp>()) {
    return true;
  }
  if (auto q_op = value.getDefiningOp<QuantizeOp>()) {
    return GetConstantElements(q_op.getInput()) != nullptr;
  }
  return false;
}

bool IsSupportedSrqFloatOutAffineWeight(mlir::Operation* op,
                                        mlir::Value weight_input) {
  mlir::Type w_ele_type = getElementTypeOrSelf(weight_input.getType());
  if (llvm::isa<litert_compiler::tfl::BatchMatMulOp>(op)) {
    return IsConstantQuantizedValue(weight_input) &&
           IsSignedInt8UniformQuantized(w_ele_type);
  }
  if (auto uq = mlir::dyn_cast<quant::UniformQuantizedType>(w_ele_type)) {
    if (!uq.isSigned()) return false;
    unsigned width = uq.getStorageTypeIntegralWidth();
    if (width == 8) return true;
    return (width == 4 || width == 2) && uq.getZeroPoint() == 0;
  }
  if (auto uq_pa =
          mlir::dyn_cast<quant::UniformQuantizedPerAxisType>(w_ele_type)) {
    if (!uq_pa.isSigned()) return false;
    if (uq_pa.getQuantizedDimension() != 0) return false;
    unsigned width = uq_pa.getStorageTypeIntegralWidth();
    if (width != 8 && width != 4 && width != 2) return false;
    return llvm::all_of(uq_pa.getZeroPoints(),
                        [](int64_t zp) { return zp == 0; });
  }
  return false;
}

}  // namespace

bool IsInt8SrqBlockwiseWeightConsumer(mlir::Operation* op,
                                      bool allow_float_output) {
  if (auto fc = llvm::dyn_cast<litert_compiler::tfl::FullyConnectedOp>(op)) {
    if (!IsFullyConnectedBlockwiseFilterSupported(fc)) return false;
  } else if (!llvm::isa<litert_compiler::tfl::BatchMatMulOp>(op)) {
    return false;
  }
  auto lhs_dq = op->getOperand(0).getDefiningOp<DequantizeOp>();
  if (!lhs_dq || !IsSignedInt8UniformQuantized(lhs_dq.getInput().getType())) {
    return false;
  }
  // Only the first result is the matmul output (FULLY_CONNECTED may have an
  // unused shuffled-input workspace result for other weight formats).
  mlir::Value result = op->getResult(0);
  if (result.use_empty()) return false;
  if (llvm::all_of(result.getUsers(), [&](mlir::Operation* user) {
        auto q = llvm::dyn_cast<QuantizeOp>(user);
        return q && IsSignedInt8UniformQuantized(q.getType());
      })) {
    return true;
  }
  if (!allow_float_output || !IsFloat32OrFloat16(result.getType())) {
    return false;
  }
  if (auto fc = llvm::dyn_cast<litert_compiler::tfl::FullyConnectedOp>(op)) {
    mlir::Type bias_type = fc.getBias().getType();
    if (!mlir::isa<NoneType>(bias_type) &&
        getElementTypeOrSelf(bias_type) !=
            getElementTypeOrSelf(result.getType())) {
      return false;
    }
  }
  return llvm::none_of(result.getUsers(), [](mlir::Operation* user) {
    return llvm::isa<QuantizeOp>(user);
  });
}

bool IsInt8SrqFloatOutOp(mlir::Operation* op) {
  if (op->getNumResults() != 1) return false;
  mlir::Value result = op->getResult(0);
  if (result.use_empty() || !IsFloat32OrFloat16(result.getType())) return false;
  if (llvm::any_of(result.getUsers(), [](mlir::Operation* user) {
        return llvm::isa<QuantizeOp>(user);
      })) {
    return false;
  }

  auto fc = llvm::dyn_cast<litert_compiler::tfl::FullyConnectedOp>(op);
  auto bmm = llvm::dyn_cast<litert_compiler::tfl::BatchMatMulOp>(op);
  if (!fc && !bmm) return false;
  if (fc) {
    if (!IsFullyConnectedBlockwiseFilterSupported(fc)) return false;
    if (fc.getQuantSpec()) return false;
    mlir::Type bias_type = fc.getBias().getType();
    if (!mlir::isa<NoneType>(bias_type) &&
        getElementTypeOrSelf(bias_type) !=
            getElementTypeOrSelf(result.getType())) {
      return false;
    }
  }

  auto lhs_dq = op->getOperand(0).getDefiningOp<DequantizeOp>();
  if (!lhs_dq || !IsSignedInt8UniformQuantized(lhs_dq.getInput().getType())) {
    return false;
  }

  mlir::Value rhs = op->getOperand(1);
  if (CanFoldBlockwiseWeightOperand(op, /*operand_index=*/1, rhs,
                                    /*allow_float_output=*/true)) {
    return true;
  }
  auto rhs_dq = rhs.getDefiningOp<DequantizeOp>();
  if (!rhs_dq) return false;
  mlir::Value rhs_input = rhs_dq.getInput();
  if (rhs_input.getDefiningOp<SparseQConstOp>()) return false;
  if (mlir::isa<BlockwiseQuantType>(
          getElementTypeOrSelf(rhs_input.getType()))) {
    if (bmm && !IsConstantQuantizedValue(rhs_input)) return false;
    return true;
  }
  return IsSupportedSrqFloatOutAffineWeight(op, rhs_input);
}

ElementsAttr GetConstantElements(mlir::Value value) {
  ElementsAttr attr;
  if (matchPattern(value, m_Constant(&attr))) return attr;
  if (auto const_op = value.getDefiningOp<litert_compiler::tfl::ConstOp>()) {
    return const_op.getValue();
  }
  return nullptr;
}

bool IsFullyConnectedBlockwiseFilterSupported(litert_compiler::tfl::FullyConnectedOp fc) {
  if (fc.getWeightsFormat() != "DEFAULT") return false;
  // The fused activations the FULLY_CONNECTED kernel supports with a
  // blockwise quantized filter.
  static constexpr llvm::StringLiteral kSupportedActivations[] = {
      "NONE", "RELU", "RELU_N1_TO_1", "RELU6"};
  return llvm::is_contained(kSupportedActivations,
                            fc.getFusedActivationFunction());
}

bool IsDrqBlockwiseFilterConsumer(litert_compiler::tfl::FullyConnectedOp fc) {
  if (!IsFullyConnectedBlockwiseFilterSupported(fc)) return false;
  auto is_f32 = [](mlir::Value value) {
    return getElementTypeOrSelf(value.getType()).isF32();
  };
  if (!is_f32(fc.getInput()) || !is_f32(fc.getResult(0))) return false;
  mlir::Value bias = fc.getBias();
  return mlir::isa<NoneType>(bias.getType()) || is_f32(bias);
}

bool IsFoldableBlockwiseDequantize(litert_compiler::tfl::BlockwiseDequantizeOp bw_deq,
                                   bool allow_16_bit_float) {
  auto output_type = mlir::dyn_cast<RankedTensorType>(bw_deq.getType());
  if (!output_type) return false;
  Type expressed_type = output_type.getElementType();
  if (!expressed_type.isF32() &&
      !(allow_16_bit_float &&
        (expressed_type.isF16() || expressed_type.isBF16()))) {
    return false;
  }
  ElementsAttr values = GetConstantElements(bw_deq.getInput());
  if (!values || !mlir::isa<IntegerType>(values.getElementType())) return false;
  if (!GetConstantElements(bw_deq.getScales())) return false;
  if (!mlir::isa<NoneType>(bw_deq.getZeroPoints().getType()) &&
      !GetConstantElements(bw_deq.getZeroPoints())) {
    return false;
  }
  return true;
}

bool IsConstantBlockwiseDequantizedFilter(mlir::Operation* op,
                                          mlir::Value operand,
                                          bool allow_16_bit_float) {
  auto bw_deq = operand.getDefiningOp<litert_compiler::tfl::BlockwiseDequantizeOp>();
  if (!bw_deq || !IsFoldableBlockwiseDequantize(bw_deq, allow_16_bit_float)) {
    return false;
  }
  // The FULLY_CONNECTED kernel only takes rank 2 filters.
  if (llvm::isa<litert_compiler::tfl::FullyConnectedOp>(op) &&
      mlir::cast<RankedTensorType>(bw_deq.getType()).getRank() != 2) {
    return false;
  }
  return true;
}

bool CanFoldBlockwiseWeightOperand(mlir::Operation* op, unsigned operand_index,
                                   mlir::Value operand,
                                   bool allow_float_output) {
  // The int8 SRQ kernels don't read the expressed type, so float16 and
  // bfloat16 graphs (e.g. float16 activations) fold like float32 ones.
  return operand_index == 1 &&
         IsInt8SrqBlockwiseWeightConsumer(op, allow_float_output) &&
         IsConstantBlockwiseDequantizedFilter(op, operand,
                                              /*allow_16_bit_float=*/true);
}

std::optional<SmallVector<double>> ReadFloatElementsAsDoubles(
    ElementsAttr attr) {
  auto float_type = mlir::dyn_cast<FloatType>(attr.getElementType());
  if (!float_type) return std::nullopt;
  SmallVector<double> values;
  values.reserve(attr.getNumElements());
  auto append = [&](llvm::APFloat value) {
    bool loses_info;
    value.convert(llvm::APFloat::IEEEdouble(),
                  llvm::APFloat::rmNearestTiesToEven, &loses_info);
    values.push_back(value.convertToDouble());
  };
  if (auto dense = mlir::dyn_cast<DenseFPElementsAttr>(attr)) {
    for (llvm::APFloat value : dense.getValues<llvm::APFloat>()) append(value);
    return values;
  }
  auto resource = mlir::dyn_cast<DenseResourceElementsAttr>(attr);
  if (!resource) return std::nullopt;
  AsmResourceBlob* blob = resource.getRawHandle().getBlob();
  if (blob == nullptr && resource.getRawHandle().getResource() != nullptr) {
    blob = resource.getRawHandle().getResource()->getBlob();
  }
  if (blob == nullptr) return std::nullopt;
  ArrayRef<char> data = blob->getData();
  const unsigned bit_width = float_type.getWidth();
  if (bit_width != 16 && bit_width != 32 && bit_width != 64) {
    return std::nullopt;
  }
  const size_t bytes_per_element = bit_width / 8;
  if (data.size() != attr.getNumElements() * bytes_per_element) {
    return std::nullopt;
  }
  for (size_t offset = 0; offset < data.size(); offset += bytes_per_element) {
    // Read with the element's own width so the value lands in the low bits on
    // hosts of either byte order.
    uint64_t bits = 0;
    if (bit_width == 16) {
      uint16_t value;
      std::memcpy(&value, data.data() + offset, sizeof(value));
      bits = value;
    } else if (bit_width == 32) {
      uint32_t value;
      std::memcpy(&value, data.data() + offset, sizeof(value));
      bits = value;
    } else {
      std::memcpy(&bits, data.data() + offset, sizeof(bits));
    }
    append(llvm::APFloat(float_type.getFloatSemantics(),
                         llvm::APInt(bit_width, bits)));
  }
  return values;
}

}  // namespace mlir::litert_compiler::tfl
