/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_LARGE_CONSTANT_FOLD_PASS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_LARGE_CONSTANT_FOLD_PASS_H_

#include <memory>

#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Support/TypeID.h"
#include "litert_compiler/ir/tfl_ops.h"
#include "litert_compiler/transforms/large_constant_fold_pass_options.h"
#include "litert_compiler/transforms/pass.h"

namespace mlir::litert_compiler::tfl {

class LargeConstantFoldPass
    : public litert_compiler::tfl::Pass<LargeConstantFoldPass, LargeConstantFoldPassOptions> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LargeConstantFoldPass)

  LargeConstantFoldPass() = default;
  explicit LargeConstantFoldPass(const LargeConstantFoldPassOptions& options)
      : litert_compiler::tfl::Pass<LargeConstantFoldPass, LargeConstantFoldPassOptions>(
            options) {}
  explicit LargeConstantFoldPass(const mlir::detail::PassOptions& options)
      : litert_compiler::tfl::Pass<LargeConstantFoldPass, LargeConstantFoldPassOptions>(
            options) {}
  explicit LargeConstantFoldPass(bool fold_fp16_resource_casts,
                                 bool fold_elementwise_ops = false) {
    GetOptions().fold_fp16_resource_casts = fold_fp16_resource_casts;
    GetOptions().fold_elementwise_ops = fold_elementwise_ops;
  }
  LargeConstantFoldPass(const LargeConstantFoldPass& other)
      : litert_compiler::tfl::Pass<LargeConstantFoldPass, LargeConstantFoldPassOptions>(other) {}

  void runOnOperation() override;
  static llvm::StringRef GetName() { return "LargeConstantFoldPass"; }
  static llvm::StringRef GetArgument() { return "litert-tfl-large-constant-fold"; }
  static llvm::StringRef GetDescription() {
    return "Fold operations on large constant resource attributes across "
           "functions in a module.";
  }

 private:
  void getDependentDialects(DialectRegistry& registry) const override {
    registry.insert<func::FuncDialect, mlir::litert_compiler::tfl::TensorFlowLiteDialect,
                    mlir::arith::ArithDialect>();
  }
};

std::unique_ptr<OperationPass<ModuleOp>> CreateLargeConstantFoldPass(
    bool fold_fp16_resource_casts = true, bool fold_elementwise_ops = false);

}  // namespace mlir::litert_compiler::tfl

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_LARGE_CONSTANT_FOLD_PASS_H_
