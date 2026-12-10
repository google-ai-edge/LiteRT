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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_CLEANUP_OPTIMIZATION_BARRIER_PASS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_CLEANUP_OPTIMIZATION_BARRIER_PASS_H_

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"
#include "stablehlo/dialect/StablehloOps.h"  // IWYU pragma: keep
#include "litert_compiler/transforms/pass.h"

namespace mlir {
namespace litert_compiler::tfl {

// Pass to clean up shlo.optimization_barrier ops.

class CleanupOptimizationBarrierPass
    : public litert_compiler::tfl::Pass<CleanupOptimizationBarrierPass> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CleanupOptimizationBarrierPass)

  CleanupOptimizationBarrierPass() = default;
  CleanupOptimizationBarrierPass(const CleanupOptimizationBarrierPass&) {};

  void runOnOperation() override;
  static llvm::StringRef GetName() { return "CleanupOptimizationBarrierPass"; }
  static llvm::StringRef GetArgument() {
    return "litert-tfl-cleanup-optimization-barrier";
  }
  static llvm::StringRef GetDescription() {
    return "Pass to clean up shlo.optimization_barrier ops.";
  }

 private:
  void getDependentDialects(DialectRegistry& registry) const override {
    registry
        .insert<mlir::stablehlo::StablehloDialect, mlir::arith::ArithDialect>();
  }
};
}  // namespace litert_compiler::tfl
}  // namespace mlir

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_CLEANUP_OPTIMIZATION_BARRIER_PASS_H_
