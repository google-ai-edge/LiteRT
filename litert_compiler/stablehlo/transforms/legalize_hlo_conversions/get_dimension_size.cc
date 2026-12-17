/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

#include "litert_compiler/stablehlo/transforms/legalize_hlo_conversions/get_dimension_size.h"

#include <cstdint>

#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "litert_compiler/ir/tfl_ops.h"  // IWYU pragma: keep
#include "litert_compiler/stablehlo/transforms/legalize_hlo_conversions/util.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::litert_compiler {
namespace {

// Converts a StableHLO::GetDimensionSizeOP to TFL ops.
class LeagalizeDimensionSizeOp
    : public OpConversionPattern<stablehlo::GetDimensionSizeOp> {
 public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      stablehlo::GetDimensionSizeOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const final {
    ImplicitLocOpBuilder builder(op.getLoc(), rewriter);
    auto operand_type = llvm::cast<ShapedType>(op.getOperand().getType());

    auto shaped_op_type =
        RankedTensorType::get({operand_type.getRank()}, rewriter.getI64Type());
    Value shape_op = litert_compiler::tfl::ShapeOp::create(
        rewriter, op.getLoc(), shaped_op_type, op.getOperand());

    Value size = BuildIntArrayConstOp<arith::ConstantOp>(builder, rewriter, {1},
                                                         rewriter.getI64Type());

    auto begin = BuildIntArrayConstOp<arith::ConstantOp>(
        builder, rewriter,
        llvm::SmallVector<int64_t>({static_cast<int64_t>(op.getDimension())}),
        rewriter.getI64Type());

    auto slice_type = RankedTensorType::get({1}, rewriter.getI64Type());
    Value slice = litert_compiler::tfl::SliceOp::create(
        rewriter, op.getLoc(), slice_type, shape_op, begin, size);

    auto op_el_type = llvm::cast<ShapedType>(op.getType()).getElementType();
    if (op_el_type != slice_type.getElementType()) {
      slice = litert_compiler::tfl::CastOp::create(
          rewriter, op->getLoc(), slice_type.clone(op_el_type), slice);
    }

    rewriter.replaceOpWithNewOp<litert_compiler::tfl::SqueezeOp>(
        op, op.getType(), slice, rewriter.getI64ArrayAttr({0}));

    return success();
  }
};

}  // namespace

void PopulateGetDimensionSizePatterns(MLIRContext* ctx,
                                      RewritePatternSet& patterns,
                                      ConversionTarget& target) {
  target.addIllegalOp<stablehlo::GetDimensionSizeOp>();
  patterns.add<LeagalizeDimensionSizeOp>(ctx);
}

}  // namespace mlir::litert_compiler
