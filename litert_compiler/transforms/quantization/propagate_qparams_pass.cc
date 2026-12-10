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

// This transformation pass propagates quantization parameters through the
// model.

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <utility>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "litert_compiler/ir/tfl_ops.h"
#include "litert_compiler/quantization/common/quantization_lib/quantization_interface.h.inc"
#include "litert_compiler/quantization/common/quantization_lib/quantization_traits.h"
#include "litert_compiler/transforms/quantization/quant_utils.h"
#include "litert_compiler/transforms/tfl_passes.h"  // IWYU pragma: keep
#include "litert_compiler/utils/shape_and_size_utils.h"

namespace mlir {
namespace litert_compiler::tfl {
namespace {

#define GEN_PASS_DEF_PROPAGATEQPARAMSPASS
#include "litert_compiler/transforms/passes.h.inc"

//-------------------------------------------------------------------------===//
// Helper Functions
//===----------------------------------------------------------------------===//

// Returns true if any of the op's operands or results are per-axis quantized.
bool HasPerAxisQuantizedValue(mlir::Operation* op) {
  for (const auto& operand : op->getOperands()) {
    auto qtype = GetQTypeFromDefiningDequantize(operand);
    if (qtype.has_value() &&
        dyn_cast<quant::UniformQuantizedPerAxisType>(*qtype)) {
      return true;
    }
  }
  for (const auto& result : op->getResults()) {
    auto qtype = GetQTypeFromConsumingQuantize(result);
    if (qtype.has_value() &&
        dyn_cast<quant::UniformQuantizedPerAxisType>(*qtype)) {
      return true;
    }
  }
  return false;
}

// Propagates the quantized type `qtype` to all float operands and results of
// `same_scales_op` by inserting QDQ pairs. This is only used for ops that have
// the SameScalesOpInterface.
LogicalResult PropagateQParamsAcrossOperandsAndResults(
    SameScalesOpInterface same_scales_op, quant::QuantizedType qtype,
    PatternRewriter& rewriter) {
  mlir::Operation* op = same_scales_op.getOperation();
  bool changed = false;

  auto propagate_across = [&](auto&& values, auto get_qtype_fn,
                              mlir::Operation* target_op) -> LogicalResult {
    for (mlir::Value value : values) {
      if (!isa<FloatType>(getElementTypeOrSelf(value))) continue;
      std::optional<quant::QuantizedType> current_qtype = get_qtype_fn(value);
      if (!current_qtype || *current_qtype != qtype) {
        if (failed(InsertQDQ(value, qtype, rewriter, target_op))) {
          return failure();
        }
        changed = true;
      }
    }
    return success();
  };

  if (failed(propagate_across(op->getOperands(),
                              &GetQTypeFromDefiningDequantize, op))) {
    return failure();
  }

  // ops like `tfl.split` can have multiple results, and we should propagate
  // qsv to all of them. If ops are found for which some known result indices
  // only need propagation, we could add an method to the SameScalesOpInterface
  // to provide that information.
  // A result that is already quantized to `qtype` by one of its users keeps
  // its other users in float, as in the legacy converter.
  auto get_result_qtype =
      [&](mlir::Value result) -> std::optional<quant::QuantizedType> {
    for (mlir::Operation* user : result.getUsers()) {
      auto q_op = dyn_cast<litert_compiler::tfl::QuantizeOp>(user);
      if (q_op && getElementTypeOrSelf(q_op.getType()) == qtype) return qtype;
    }
    return GetQTypeFromConsumingQuantize(result);
  };
  if (failed(propagate_across(op->getResults(), get_result_qtype, nullptr))) {
    return failure();
  }

  return changed ? success()
                 : rewriter.notifyMatchFailure(same_scales_op, "No change.");
}

// Calculates the new quantization dimension for a per-axis quantized tensor
// that has been transposed. `transpose_op` is the op to inspect, `quant_dim`
// is the original quantization dimension. The new dimension is returned via
// `new_quant_dim`. Returns a `LogicalResult` to indicate success or failure of
// parsing the transpose op.
LogicalResult GetQuantDimensionAfterTranspose(litert_compiler::tfl::TransposeOp transpose_op,
                                              const int32_t quant_dim,
                                              PatternRewriter& rewriter,
                                              int32_t& new_quant_dim) {
  auto input_type =
      mlir::cast<mlir::ShapedType>(transpose_op.getInput().getType());
  auto perm_type =
      mlir::cast<mlir::ShapedType>(transpose_op.getPerm().getType());
  if (input_type.hasStaticShape() && perm_type.hasStaticShape()) {
    if (perm_type.getNumElements() != input_type.getRank()) {
      return transpose_op.emitOpError(
          "perm tensor elements size is not equal to input tensor rank");
    }
  }

  // Get permutation axes of the TransposeOp
  DenseIntElementsAttr perm;
  if (!matchPattern(transpose_op.getPerm(), m_Constant(&perm))) {
    return rewriter.notifyMatchFailure(transpose_op, "perm is not a constant");
  }

  SmallVector<int64_t, 4> axes;
  axes.reserve(perm.getNumElements());
  absl::flat_hash_set<int64_t> seen_axes;
  for (const auto& axis_int : perm.getValues<APInt>()) {
    int64_t axis = axis_int.getSExtValue();
    if (axis < 0) {
      axis += input_type.getRank();
    }
    if (axis < 0 || (input_type.hasRank() && axis >= input_type.getRank())) {
      return transpose_op.emitOpError("perm must be in [-rank, rank)");
    }
    if (!seen_axes.insert(axis).second) {
      return transpose_op.emitOpError("perm cannot have duplicated axis");
    }
    axes.push_back(axis);
  }

  // Find what the quantized dimension has been transposed to
  const auto it = std::find(axes.begin(), axes.end(), quant_dim);
  if (it == axes.end()) {
    return rewriter.notifyMatchFailure(transpose_op,
                                       "quantized dimension not found in perm");
  }
  new_quant_dim = std::distance(axes.begin(), it);
  return success();
}

//===----------------------------------------------------------------------===//
// Rewrite Patterns
//===----------------------------------------------------------------------===//

class PropagateReshapedPerAxisQuantDim
    : public OpRewritePattern<litert_compiler::tfl::ReshapeOp> {
 public:
  explicit PropagateReshapedPerAxisQuantDim(MLIRContext* context)
      : OpRewritePattern<litert_compiler::tfl::ReshapeOp>(context) {}
  LogicalResult matchAndRewrite(litert_compiler::tfl::ReshapeOp reshape_op,
                                PatternRewriter& rewriter) const override {
    std::optional<quant::QuantizedType> qtype =
        GetQTypeFromDefiningDequantize(reshape_op.getOperand(0));
    if (!qtype.has_value()) {
      // Backward propagation: if result is quantized and input is not
      std::optional<quant::QuantizedType> out_qtype =
          GetQTypeFromConsumingQuantize(reshape_op.getResult());
      if (out_qtype.has_value()) {
        if (auto per_axis_quant =
                dyn_cast<quant::UniformQuantizedPerAxisType>(*out_qtype)) {
          absl::StatusOr<int32_t> in_quant_dim = GetQuantDimensionAfterReshape(
              reshape_op.getType().getShape(),
              reshape_op.getInput().getType().getShape(),
              per_axis_quant.getQuantizedDimension());
          if (in_quant_dim.ok()) {
            auto new_element_type =
                mlir::quant::UniformQuantizedPerAxisType::getChecked(
                    reshape_op.getLoc(), per_axis_quant.getFlags(),
                    per_axis_quant.getStorageType(),
                    per_axis_quant.getExpressedType(),
                    per_axis_quant.getScales(), per_axis_quant.getZeroPoints(),
                    *in_quant_dim, per_axis_quant.getStorageTypeMin(),
                    per_axis_quant.getStorageTypeMax());
            if (failed(InsertQDQ(reshape_op.getOperand(0), new_element_type,
                                 rewriter, reshape_op))) {
              return failure();
            }
            return success();
          }
        }
      }
      return rewriter.notifyMatchFailure(reshape_op,
                                         "input is not a dequantize op");
    }
    auto per_axis_quant = dyn_cast<quant::UniformQuantizedPerAxisType>(*qtype);
    if (!per_axis_quant) {
      return rewriter.notifyMatchFailure(reshape_op,
                                         "input is not per-axis quantized");
    }

    // Return if the result of ReshapeOp is already quantized
    if (GetQTypeFromConsumingQuantize(reshape_op.getResult())) {
      return rewriter.notifyMatchFailure(reshape_op,
                                         "output is already quantized");
    }

    // Get the new quantization dimension
    absl::StatusOr<int32_t> new_quant_dim = GetQuantDimensionAfterReshape(
        reshape_op.getInput().getType().getShape(),
        reshape_op.getType().getShape(),
        per_axis_quant.getQuantizedDimension());

    if (!new_quant_dim.ok()) {
      return rewriter.notifyMatchFailure(
          reshape_op, "Invalid quantization dimension after ReshapeOp");
    }

    // Insert a QDQ pair with the new quantized dimension after ReshapeOp
    auto new_element_type =
        mlir::quant::UniformQuantizedPerAxisType::getChecked(
            reshape_op.getLoc(), per_axis_quant.getFlags(),
            per_axis_quant.getStorageType(), per_axis_quant.getExpressedType(),
            per_axis_quant.getScales(), per_axis_quant.getZeroPoints(),
            *new_quant_dim, per_axis_quant.getStorageTypeMin(),
            per_axis_quant.getStorageTypeMax());

    if (failed(InsertQDQ(reshape_op.getResult(), new_element_type, rewriter))) {
      return failure();
    }

    return success();
  }
};

class PropagateTransposedPerAxisQuantDim
    : public OpRewritePattern<litert_compiler::tfl::TransposeOp> {
 public:
  explicit PropagateTransposedPerAxisQuantDim(MLIRContext* context)
      : OpRewritePattern<litert_compiler::tfl::TransposeOp>(context) {}
  LogicalResult matchAndRewrite(litert_compiler::tfl::TransposeOp transpose_op,
                                PatternRewriter& rewriter) const override {
    std::optional<quant::QuantizedType> qtype =
        GetQTypeFromDefiningDequantize(transpose_op.getOperand(0));
    if (!qtype.has_value()) {
      // Backward propagation: if result is quantized and input is not
      std::optional<quant::QuantizedType> out_qtype =
          GetQTypeFromConsumingQuantize(transpose_op.getResult());
      if (out_qtype.has_value()) {
        if (auto per_axis_quant =
                dyn_cast<quant::UniformQuantizedPerAxisType>(*out_qtype)) {
          DenseIntElementsAttr perm;
          if (matchPattern(transpose_op.getPerm(), m_Constant(&perm))) {
            auto input_type =
                mlir::cast<mlir::ShapedType>(transpose_op.getInput().getType());
            SmallVector<int64_t, 4> axes;
            axes.reserve(perm.getNumElements());
            for (const auto& axis_int : perm.getValues<APInt>()) {
              int64_t axis = axis_int.getSExtValue();
              if (axis < 0) {
                axis += input_type.getRank();
              }
              if (axis < 0 ||
                  (input_type.hasRank() && axis >= input_type.getRank())) {
                continue;
              }
              axes.push_back(axis);
            }
            int out_quant_dim = per_axis_quant.getQuantizedDimension();
            if (out_quant_dim >= 0 && out_quant_dim < axes.size()) {
              int in_quant_dim = axes[out_quant_dim];
              auto new_element_type =
                  mlir::quant::UniformQuantizedPerAxisType::getChecked(
                      transpose_op.getLoc(), per_axis_quant.getFlags(),
                      per_axis_quant.getStorageType(),
                      per_axis_quant.getExpressedType(),
                      per_axis_quant.getScales(),
                      per_axis_quant.getZeroPoints(), in_quant_dim,
                      per_axis_quant.getStorageTypeMin(),
                      per_axis_quant.getStorageTypeMax());
              if (failed(InsertQDQ(transpose_op.getOperand(0), new_element_type,
                                   rewriter, transpose_op))) {
                return failure();
              }
              return success();
            }
          }
        }
      }
      return rewriter.notifyMatchFailure(transpose_op,
                                         "input is not a dequantize op");
    }
    auto per_axis_quant = dyn_cast<quant::UniformQuantizedPerAxisType>(*qtype);
    if (!per_axis_quant) {
      return rewriter.notifyMatchFailure(transpose_op,
                                         "input is not per-axis quantized");
    }

    // Return if the result of TransposeOp is already quantized
    if (GetQTypeFromConsumingQuantize(transpose_op.getResult())) {
      return rewriter.notifyMatchFailure(transpose_op,
                                         "output is already quantized");
    }

    int32_t new_out_quant_dim;
    if (failed(GetQuantDimensionAfterTranspose(
            transpose_op, per_axis_quant.getQuantizedDimension(), rewriter,
            new_out_quant_dim))) {
      return failure();
    }

    // Insert a QDQ pair with the new quantized dimension after TransposeOp
    auto new_element_type =
        mlir::quant::UniformQuantizedPerAxisType::getChecked(
            transpose_op.getLoc(), per_axis_quant.getFlags(),
            per_axis_quant.getStorageType(), per_axis_quant.getExpressedType(),
            per_axis_quant.getScales(), per_axis_quant.getZeroPoints(),
            new_out_quant_dim, per_axis_quant.getStorageTypeMin(),
            per_axis_quant.getStorageTypeMax());

    if (failed(
            InsertQDQ(transpose_op.getResult(), new_element_type, rewriter))) {
      return failure();
    }

    return success();
  }
};

class PropagateQParams
    : public OpInterfaceRewritePattern<SameScalesOpInterface> {
  using OpInterfaceRewritePattern<
      SameScalesOpInterface>::OpInterfaceRewritePattern;

  LogicalResult matchAndRewrite(SameScalesOpInterface op,
                                PatternRewriter& rewriter) const final {
    // The per-axis quantized ops that don't directly transfer the quantized
    // types from input to output (e.g. TransposeOp, ReshapeOp), need dedicated
    // propagation patterns.
    if (!op.RequiredSameQuantizedAxes() && HasPerAxisQuantizedValue(op)) {
      return rewriter.notifyMatchFailure(
          op, "requires dedicated propagation pattern.");
    }

    std::optional<quant::QuantizedType> propagated_type = GetPropagatedType(op);
    if (!propagated_type) {
      return PropagateObservedResultTypeToQuantizedOperands(op, rewriter);
    }
    return PropagateQParamsAcrossOperandsAndResults(op, *propagated_type,
                                                    rewriter);
  }

 private:
  // Returns the type that all the observed (non-propagated) QuantizeOps of
  // `value` quantize to, if `value` has any.
  static std::optional<quant::QuantizedType> GetObservedQType(
      mlir::Value value) {
    std::optional<quant::QuantizedType> observed_qtype;
    for (mlir::Operation* user : value.getUsers()) {
      auto q_op = dyn_cast<litert_compiler::tfl::QuantizeOp>(user);
      if (!q_op || q_op->hasAttr(kPropagatedQuantizeOpAttr)) continue;
      auto qtype =
          cast<quant::QuantizedType>(getElementTypeOrSelf(q_op.getType()));
      if (observed_qtype && *observed_qtype != qtype) return std::nullopt;
      observed_qtype = qtype;
    }
    return observed_qtype;
  }

  // Returns true if `value` is used by a QuantizeOp to `qtype`.
  static bool HasQuantizeUser(mlir::Value value, quant::QuantizedType qtype) {
    return llvm::any_of(value.getUsers(), [&](mlir::Operation* user) {
      auto q_op = dyn_cast<litert_compiler::tfl::QuantizeOp>(user);
      return q_op && getElementTypeOrSelf(q_op.getType()) == qtype;
    });
  }

  // A result that also has users other than its QuantizeOp doesn't define the
  // propagated type, so that its other users are kept in float. Its observed
  // type is still propagated to the float operands that are already quantized
  // to that type by another user, as in the legacy converter. These operands
  // then read their quantized value, without a new QuantizeOp:
  //
  //   %0 = tfl.mul(...)
  //   %1 = tfl.reshape(%0)  // %1 also has a float user.
  //   %2 = tfl.quantize(%1) : qtype
  //   %3 = tfl.quantize(%0) : qtype
  //
  // becomes
  //
  //   %0 = tfl.mul(...)
  //   %3 = tfl.quantize(%0) : qtype
  //   %1 = tfl.reshape(tfl.dequantize(%3))
  //   %2 = tfl.quantize(%1) : qtype
  static LogicalResult PropagateObservedResultTypeToQuantizedOperands(
      SameScalesOpInterface same_scales_op, PatternRewriter& rewriter) {
    mlir::Operation* op = same_scales_op.getOperation();
    if (op->getNumResults() != 1) {
      return rewriter.notifyMatchFailure(op, "No propagated type found.");
    }
    std::optional<quant::QuantizedType> qtype =
        GetObservedQType(op->getResult(0));
    if (!qtype) {
      return rewriter.notifyMatchFailure(op, "No propagated type found.");
    }
    bool changed = false;
    for (mlir::Value operand : op->getOperands()) {
      if (!isa<FloatType>(getElementTypeOrSelf(operand)) ||
          GetQTypeFromDefiningDequantize(operand) ||
          !HasQuantizeUser(operand, *qtype)) {
        continue;
      }
      if (failed(InsertQDQ(operand, *qtype, rewriter, op))) return failure();
      changed = true;
    }
    return changed ? success()
                   : rewriter.notifyMatchFailure(
                         op, "No operand is quantized to the observed type.");
  }
};

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

struct PropagateQParamsPass
    : public impl::PropagateQParamsPassBase<PropagateQParamsPass> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PropagateQParamsPass)

  void runOnOperation() override;
};

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//
#include "litert_compiler/transforms/quantization/generated_strict_quantize.inc"

void PropagateQParamsPass::runOnOperation() {
  MLIRContext* ctx = &getContext();
  mlir::ModuleOp module = getOperation();

  RewritePatternSet patterns(ctx);
  patterns.add<PropagateQParams>(ctx);

  // Dedicated propagation patterns.
  patterns.add<PropagateTransposedPerAxisQuantDim,
               PropagateReshapedPerAxisQuantDim>(ctx);

  GreedyRewriteConfig greedy_config;
  greedy_config.enableFolding(false);
  if (failed(
          applyPatternsGreedily(module, std::move(patterns), greedy_config))) {
    module.emitError("Failed to apply PropagateQParamsPass patterns.");
    signalPassFailure();
    return;
  }

  // Optimize to Requantize and clean up redundant Q-DQs.
  RewritePatternSet cleanup_patterns(ctx);
  cleanup_patterns.add<FuseDqQToRequant, FuseQQToRequant, RemoveNoOpQ>(ctx);
  if (failed(applyPatternsGreedily(module, std::move(cleanup_patterns),
                                   greedy_config))) {
    module.emitError(
        "Failed to apply requant and clean up patterns during quantization "
        "parameters propagation.");
    signalPassFailure();
  }
}

}  // namespace

//===----------------------------------------------------------------------===//
// Pass Creation Function
//===----------------------------------------------------------------------===//

std::unique_ptr<OperationPass<mlir::ModuleOp>> CreatePropagateQParamsPass() {
  return std::make_unique<PropagateQParamsPass>();
}

}  // namespace litert_compiler::tfl
}  // namespace mlir
