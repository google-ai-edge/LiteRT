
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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_OPTIMIZE_BROADCAST_LIKE_PASS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_OPTIMIZE_BROADCAST_LIKE_PASS_H_

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"
#include "litert_compiler/ir/tfl_ops.h"
#include "litert_compiler/transforms/optimize_broadcast_like_pass_options.h"
#include "litert_compiler/transforms/pass.h"

namespace mlir {
namespace litert_compiler::tfl {

// Pass to optimize explicit broadcasting-like patterns.
class OptimizeBroadcastLikePass
    : public litert_compiler::tfl::Pass<OptimizeBroadcastLikePass,
                       OptimizeBroadcastLikePassOptions, func::FuncOp> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OptimizeBroadcastLikePass)

  OptimizeBroadcastLikePass() = default;
  OptimizeBroadcastLikePass(const OptimizeBroadcastLikePass&) {};
  explicit OptimizeBroadcastLikePass(const mlir::detail::PassOptions& options)
      : Pass<OptimizeBroadcastLikePass, OptimizeBroadcastLikePassOptions,
             func::FuncOp>(options) {}

  void runOnOperation() override;
  static llvm::StringRef GetName() { return "OptimizeBroadcastLikePass"; }
  static llvm::StringRef GetArgument() { return "litert-tfl-optimize-broadcast-like"; }
  static llvm::StringRef GetDescription() {
    return "Pass optimizing explicit broadcasting-like patterns.";
  }

 private:
  void getDependentDialects(DialectRegistry& registry) const override {
    registry.insert<mlir::litert_compiler::tfl::TensorFlowLiteDialect>();
  }
};
}  // namespace litert_compiler::tfl
}  // namespace mlir

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_OPTIMIZE_BROADCAST_LIKE_PASS_H_
