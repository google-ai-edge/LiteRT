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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_TFL_PASSES_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_TFL_PASSES_H_

// Declares the TFLite converter passes. Unlike `passes.h`, this header does not
// include the headers of (or depend on) the passes that operate on the
// TensorFlow dialect. Trimmed to the passes used by the StableHLO -> LiteRT
// path (plus the test-only runtime verifier).

#include <memory>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"  // IWYU pragma: keep
#include "litert_compiler/quantization/common/quantization_lib/quantization_config.h"
#include "litert_compiler/transforms/cast_bf16_ops_to_f32_pass.h"
#include "litert_compiler/transforms/cleanup_optimization_barrier_pass.h"
#include "litert_compiler/transforms/downcast_x64_pass.h"
#include "litert_compiler/transforms/large_constant_fold_pass.h"
#include "litert_compiler/transforms/optimize_batch_matmul_pass.h"
#include "litert_compiler/transforms/optimize_broadcast_like_pass.h"
#include "litert_compiler/transforms/optimize_broadcast_like_pass_options.h"
#include "litert_compiler/transforms/optimize_pass.h"
#include "litert_compiler/transforms/pass_registry_utils.h"
#include "litert_compiler/transforms/push_transpose_through_ewise_pass.h"

namespace mlir {
namespace quant {
class QuantDialect;
}
namespace litert_compiler::quantfork {
class QuantizationForkDialect;
}
namespace litert_compiler::tfl {
class TFLDialect;
typedef TFLDialect TensorFlowLiteDialect;
}  // namespace litert_compiler::tfl
namespace func {
class FuncOp;
}
class ModuleOp;
template <typename T>
class OperationPass;
class Type;

namespace litert_compiler::tfl {

////////////////////////////////////////////////////////////////////////////////
// Forward declarations
////////////////////////////////////////////////////////////////////////////////

struct OptimizePassOptions;

// Creates an instance of the TensorFlow Lite dialect Optimize pass.
inline std::unique_ptr<mlir::Pass> CreateOptimizePass() {
  return Create<OptimizePass>();
}

// Creates an instance of the Tensorflow Lite batch matmul Optimize pass.
inline std::unique_ptr<mlir::Pass> CreateOptimizeBatchMatmulPass() {
  return Create<OptimizeBatchMatmulPass>();
}

std::unique_ptr<OperationPass<ModuleOp>>
CreateFoldStablehloConstantTransformsPass();

std::unique_ptr<OperationPass<func::FuncOp>>
CreateFuseA4W2DRQFullyConnectedPass();

// Rewrites `tfl.blockwise_dequantize` ops on constants into `tfl.dequantize`
// ops on `!tfl.blockwise_quant` constants, which can be exported.
std::unique_ptr<OperationPass<func::FuncOp>>
CreateLowerBlockwiseDequantizePass();

// Folds f16 <-> f32 casts around a float fully_connected into it, producing a
// fully_connected with f16 activations and unchanged weights.
std::unique_ptr<OperationPass<func::FuncOp>>
CreateFoldFp16CastsIntoFullyConnectedPass();

std::unique_ptr<OperationPass<ModuleOp>> CreateLowerQuantAnnotationsPass();

// Creates an instance of the TFLite PropagateQParams pass which propagates
// scale and zero point (quantization parameters) through the graph.
std::unique_ptr<OperationPass<ModuleOp>> CreatePropagateQParamsPass();

std::unique_ptr<OperationPass<mlir::ModuleOp>> CreateBiasQuantizerPass(
    bool enable_int8_input_float_output = false);

std::unique_ptr<OperationPass<mlir::ModuleOp>> CreateFuseQDQPass(
    bool enable_int8_input_float_output = false);

// Creates an instance of the TensorFlow Lite dialect PostQuantize pass.
std::unique_ptr<OperationPass<func::FuncOp>> CreatePostQuantizePass();
std::unique_ptr<OperationPass<func::FuncOp>> CreatePostQuantizePass(
    bool emit_quant_adaptor_ops, const CustomOpMap& custom_op_map = {});

// Creates an instance of the TensorFlow Lite dialect PostQuantizeRemoveQDQ
// pass.
std::unique_ptr<OperationPass<func::FuncOp>> CreatePostQuantizeRemoveQDQPass();

// Verifies runtime constraints.
std::unique_ptr<OperationPass<func::FuncOp>> CreateRuntimeVerifyPass();

// Replace the tfl wrapped random function body with tfl.customOp.
std::unique_ptr<OperationPass<func::FuncOp>> CreateLegalizeJaxRandomPass();

// Conservatively pushes transposes through element-wise ops to prepare
// so redundant ones may be grouped and removed.
inline std::unique_ptr<mlir::Pass> CreatePushTransposeThroughEwisePass() {
  return Create<PushTransposeThroughEwisePass>();
}

// Create a pass that cleans up optimization barriers.
inline std::unique_ptr<mlir::Pass> CreateCleanupOptimizationBarrierPass() {
  return Create<CleanupOptimizationBarrierPass>();
}

#define GEN_PASS_DECL_BIASQUANTIZERPASS
#define GEN_PASS_DECL_FUSEQDQPASS
#define GEN_PASS_DECL_POSTQUANTIZEPASS
#include "litert_compiler/transforms/passes.h.inc"

}  // namespace litert_compiler::tfl

}  // namespace mlir

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_TFL_PASSES_H_
