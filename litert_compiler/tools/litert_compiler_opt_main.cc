// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// `litert-compiler-opt`: MLIR opt driver for the LiteRT compiler.

#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/Shape/IR/Shape.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"
#include "litert_compiler/ir/tfl_ops.h"
#include "litert_compiler/quantization/ir/QuantOps.h"
#include "litert_compiler/stablehlo/transforms/stablehlo_passes.h"
#include "litert_compiler/transforms/tfl_passes.h"
#include "stablehlo/dialect/Register.h"

// The TableGen pass registration references every TD pass (including the
// test-only runtime verifier), so it lives in this binary rather than in a
// library header.
namespace mlir::litert_compiler::tfl {
#define GEN_PASS_REGISTRATION
#include "litert_compiler/transforms/passes.h.inc"
}  // namespace mlir::litert_compiler::tfl

namespace mlir::litert_compiler {
#define GEN_PASS_REGISTRATION
#include "litert_compiler/stablehlo/transforms/stablehlo_passes.h.inc"
}  // namespace mlir::litert_compiler

namespace {

// Registers the TFL passes kept in litert_compiler.
void RegisterLiteRtCompilerPasses() {
  using namespace mlir::litert_compiler::tfl;  // NOLINT
  registerTensorFlowLiteTdPasses();
  Register<OptimizePass, OptimizePassOptions>();
  Register<OptimizeBatchMatmulPass>();
  Register<OptimizeBroadcastLikePass, OptimizeBroadcastLikePassOptions>();
  Register<PushTransposeThroughEwisePass>();
  Register<CleanupOptimizationBarrierPass>();
  Register<DowncastX64Pass>();
  Register<CastBf16OpsToF32Pass>();
  Register<LargeConstantFoldPass, LargeConstantFoldPassOptions>();
  // StableHLO-level passes.
  mlir::litert_compiler::registerOdmlStablehloPasses();
}

}  // namespace

int main(int argc, char** argv) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect,
                  mlir::quant::QuantDialect, mlir::shape::ShapeDialect,
                  mlir::litert_compiler::tfl::TFLDialect,
                  mlir::litert_compiler::quantfork::QuantizationForkDialect>();
  mlir::stablehlo::registerAllDialects(registry);
  mlir::func::registerInlinerExtension(registry);
  // Upstream passes used by the lit tests (canonicalize, inline, ...).
  mlir::registerTransformsPasses();
  mlir::registerPass([] { return mlir::createReconcileUnrealizedCastsPass(); });
  RegisterLiteRtCompilerPasses();
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "LiteRT compiler pass driver\n", registry));
}
