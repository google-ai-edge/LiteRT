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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_DOWNCAST_X64_PASS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_DOWNCAST_X64_PASS_H_

#include <memory>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"
#include "litert_compiler/ir/tfl_ops.h"
#include "litert_compiler/transforms/pass.h"
#include "litert_compiler/transforms/pass_options.h"

namespace mlir {
namespace litert_compiler::tfl {

// Pass to downcast x64 tensors and inputs to x32.

class DowncastX64Pass
    : public litert_compiler::tfl::Pass<DowncastX64Pass, EmptyPassOptions, func::FuncOp> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DowncastX64Pass)

  DowncastX64Pass() = default;
  DowncastX64Pass(const DowncastX64Pass&) {};

  void runOnOperation() override;
  static llvm::StringRef GetName() { return "DowncastX64Pass"; }
  static llvm::StringRef GetArgument() { return "litert-tfl-downcast-x64"; }
  static llvm::StringRef GetDescription() {
    return "Pass to downcast x64 tensors and inputs to x32.";
  }

 private:
  void getDependentDialects(DialectRegistry& registry) const override {
    registry.insert<func::FuncDialect, mlir::litert_compiler::tfl::TensorFlowLiteDialect>();
  }
};

std::unique_ptr<OperationPass<func::FuncOp>> CreateDowncastX64Pass();

}  // namespace litert_compiler::tfl
}  // namespace mlir

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_DOWNCAST_X64_PASS_H_
