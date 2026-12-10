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
#include <memory>
#include <utility>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "litert_compiler/ir/tfl_ops.h"  // IWYU pragma: keep
#include "litert_compiler/stablehlo/transforms/legalize_hlo_conversions/gelu.h"
#include "litert_compiler/transforms/tfl_passes.h"  // IWYU pragma: keep
#include "stablehlo/dialect/ChloOps.h"  // IWYU pragma: keep
#include "stablehlo/dialect/StablehloOps.h"  // IWYU pragma: keep

namespace mlir {
namespace litert_compiler {
namespace {

#define GEN_PASS_DEF_LEGALIZECHLOTOTFLPASS
#include "litert_compiler/stablehlo/transforms/stablehlo_passes.h.inc"

class LegalizeChloToTflPass
    : public impl::LegalizeChloToTflPassBase<LegalizeChloToTflPass> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LegalizeChloToTflPass)

  void runOnOperation() override {
    auto func = getOperation();
    auto* ctx = &getContext();

    RewritePatternSet patterns(ctx);
    patterns.add<LowerGELU>(ctx);
    if (failed(applyPatternsGreedily(func, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

std::unique_ptr<OperationPass<func::FuncOp>> CreateLegalizeChloToTflPass() {
  return std::make_unique<LegalizeChloToTflPass>();
}

static PassRegistration<LegalizeChloToTflPass> pass;

}  // namespace litert_compiler
}  // namespace mlir
