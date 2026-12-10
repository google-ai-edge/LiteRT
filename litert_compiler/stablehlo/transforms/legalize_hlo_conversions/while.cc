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

#include "litert_compiler/stablehlo/transforms/legalize_hlo_conversions/while.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "litert_compiler/ir/tfl_ops.h"  // IWYU pragma: keep
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir::litert_compiler {
namespace {

// Replaces `region`'s terminator to litert_compiler::tfl::Yield.
void TFLReplaceReturnOp(Region& region, PatternRewriter& rewriter) {
  OpBuilder::InsertionGuard guard(rewriter);

  for (auto& block : region.getBlocks()) {
    Operation* terminator = block.getTerminator();
    rewriter.setInsertionPoint(terminator);
    rewriter.replaceOpWithNewOp<litert_compiler::tfl::YieldOp>(
        terminator, terminator->getOperands());
  }
}

class LeagalizeWhileOp : public OpConversionPattern<stablehlo::WhileOp> {
 public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      stablehlo::WhileOp while_op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const final {
    // Creates a litert_compiler::tfl::WhileOp to replace the
    // stablehlo::WhileOp. HLO WhileOp currently doesn't support stateless, so
    // this parameters are set to the default values.
    auto is_stateless = rewriter.getBoolAttr(false);
    auto new_while = litert_compiler::tfl::WhileOp::create(
        rewriter, while_op.getLoc(), while_op->getResultTypes(),
        while_op->getOperands(),
        /*is_stateless=*/is_stateless);
    new_while.getCond().takeBody(while_op.getCond());
    new_while.getBody().takeBody(while_op.getBody());
    TFLReplaceReturnOp(new_while.getCond(), rewriter);
    TFLReplaceReturnOp(new_while.getBody(), rewriter);
    rewriter.replaceOp(while_op, new_while.getResults());
    return success();
  }
};

bool IsWhileLegal(stablehlo::WhileOp while_op) {
  for (auto type : while_op->getOperandTypes()) {
    if (mlir::isa<TupleType>(type)) return true;
  }
  return false;
}

}  // namespace

void PopulateWhilePatterns(MLIRContext* ctx, RewritePatternSet& patterns,
                           ConversionTarget& target) {
  target.addDynamicallyLegalOp<stablehlo::WhileOp>(IsWhileLegal);
  patterns.add<LeagalizeWhileOp>(ctx);
}

}  // namespace mlir::litert_compiler
