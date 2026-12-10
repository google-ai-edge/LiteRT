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
#include "litert_compiler/stablehlo/transforms/legalize_hlo_conversions/if.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "litert_compiler/ir/tfl_ops.h"  // IWYU pragma: keep
#include "litert_compiler/stablehlo/transforms/legalize_hlo_conversions/util.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::litert_compiler {
namespace {

class LegalizeIfOp : public OpConversionPattern<stablehlo::IfOp> {
 public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      stablehlo::IfOp if_op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const final {
    auto new_op = litert_compiler::tfl::IfOp::create(
        rewriter, if_op.getLoc(), if_op.getResultTypes(), if_op.getPred());

    new_op.getThenRegion().takeBody(if_op.getTrueBranch());
    new_op.getElseRegion().takeBody(if_op.getFalseBranch());

    ReplaceTerminatorWithYield(new_op.getThenRegion(), rewriter);
    ReplaceTerminatorWithYield(new_op.getElseRegion(), rewriter);

    rewriter.replaceOp(if_op, new_op.getResults());
    return success();
  }
};

}  // namespace

void PopulateIfPatterns(MLIRContext* ctx, RewritePatternSet& patterns,
                        ConversionTarget& target) {
  patterns.add<LegalizeIfOp>(ctx);
  target.addIllegalOp<stablehlo::IfOp>();
}

}  // namespace mlir::litert_compiler
