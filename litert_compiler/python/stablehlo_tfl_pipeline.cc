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

#include "litert_compiler/python/stablehlo_tfl_pipeline.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Types.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/Timing.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Transforms/InliningUtils.h"
#include "mlir/Transforms/Passes.h"
#include "litert_compiler/converter_v2_options.h"
#include "litert_compiler/core/macros.h"
#include "litert_compiler/debug/debug_options.h"
#include "litert_compiler/debug/pass_manager_debug.h"
#include "litert_compiler/export/export.h"
#include "litert_compiler/ir/tfl_ops.h"
#include "litert_compiler/python/conversion_failure_reporter.h"
#include "litert_compiler/python/pass_debug_instrumentation.h"
#include "litert_compiler/python/preserve_regions.h"
#include "litert_compiler/stablehlo/transforms/stablehlo_passes.h"
#include "litert_compiler/transforms/cast_bf16_ops_to_f32_pass.h"
#include "litert_compiler/transforms/downcast_x64_pass.h"
#include "litert_compiler/transforms/large_constant_fold_pass.h"
#include "litert_compiler/transforms/optimize_broadcast_like_pass.h"
#include "litert_compiler/transforms/optimize_broadcast_like_pass_options.h"
#include "litert_compiler/transforms/pass_registry_utils.h"
#include "litert_compiler/transforms/tfl_passes.h"
#include "litert_compiler/utils/diagnostic_status_handler.h"
#include "litert_compiler/utils/file_utils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/dialect/VhloOps.h"
#include "stablehlo/transforms/Passes.h"

namespace mlir::litert_compiler::tfl {
namespace {

// Adds the keys of the resource blobs `module` references to `keys`, including
// resources nested in attributes or types (e.g. composite attributes and
// quantized element types via MLIR's sub-element walker).
void CollectResourceKeys(mlir::ModuleOp module, llvm::StringSet<>& keys) {
  mlir::AttrTypeWalker walker;
  walker.addWalk([&](mlir::DenseResourceElementsAttr res) {
    keys.insert(res.getRawHandle().getKey());
  });
  module.walk([&](mlir::Operation* op) {
    walker.walk(op->getAttrDictionary());
    for (mlir::Type t : op->getResultTypes()) {
      walker.walk(t);
    }
    for (mlir::Region& r : op->getRegions()) {
      for (mlir::Block& b : r) {
        for (mlir::Type t : b.getArgumentTypes()) {
          walker.walk(t);
        }
      }
    }
  });
}

class PruneDeadResourcesPass
    : public mlir::PassWrapper<PruneDeadResourcesPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PruneDeadResourcesPass)

  // `extra_live_keys` are kept in addition to the keys the module references,
  // for blobs that other modules in the same context still use.
  explicit PruneDeadResourcesPass(
      std::shared_ptr<const llvm::StringSet<>> extra_live_keys = nullptr)
      : extra_live_keys_(std::move(extra_live_keys)) {}

  llvm::StringRef getArgument() const final {
    return "litert-tfl-prune-dead-resources";
  }
  llvm::StringRef getDescription() const final {
    return "Prunes unreferenced resource blobs from the "
           "DialectResourceBlobManager to release memory.";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::MLIRContext* context = module.getContext();

    auto* builtin_dialect = context->getLoadedDialect<mlir::BuiltinDialect>();
    if (!builtin_dialect) return;

    auto* interface = builtin_dialect->getRegisteredInterface<
        mlir::ResourceBlobManagerDialectInterface>();
    if (!interface) return;

    // Collect all referenced resource keys in the module.
    llvm::StringSet<> live_resource_keys;
    CollectResourceKeys(module, live_resource_keys);
    auto is_live = [&](llvm::StringRef key) {
      return live_resource_keys.contains(key) ||
             (extra_live_keys_ && extra_live_keys_->contains(key));
    };

    // Prune unreferenced entries from the blob manager.
    mlir::DialectResourceBlobManager& blob_mgr = interface->getBlobManager();
    blob_mgr.getBlobMap(
        [&](const llvm::StringMap<mlir::DialectResourceBlobManager::BlobEntry>&
                map) {
          for (auto& entry_pair : map) {
            if (!is_live(entry_pair.first())) {
              const_cast<mlir::DialectResourceBlobManager::BlobEntry&>(
                  entry_pair.second)
                  .setBlob(mlir::AsmResourceBlob());
            }
          }
        });
  }

 private:
  std::shared_ptr<const llvm::StringSet<>> extra_live_keys_;
};

std::unique_ptr<mlir::Pass> CreatePruneDeadResourcesPass(
    std::shared_ptr<const llvm::StringSet<>> extra_live_keys = nullptr) {
  return std::make_unique<PruneDeadResourcesPass>(std::move(extra_live_keys));
}

// Adds the passes that lower the input module to TFL (stages 1-3).
void AddLoweringPasses(mlir::OpPassManager& pass_manager) {
  // =========================================================================
  // 1. Skip-to-TFLite & Pre-Lowering Passes
  // =========================================================================
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::CreateLegalizeChloToTflPass());
  // Inline private functions before lowering quant annotations to eliminate
  // func.call boundaries that cause func.call result type mismatches when
  // quantized types are introduced.
  pass_manager.addPass(mlir::createInlinerPass());
  pass_manager.addPass(
      mlir::litert_compiler::tfl::CreateFoldStablehloConstantTransformsPass());
  pass_manager.addPass(
      mlir::litert_compiler::tfl::CreateLowerQuantAnnotationsPass());
  pass_manager.addPass(mlir::createSymbolDCEPass());

  // =========================================================================
  // 2. HLO Optimization & Canonicalization Passes
  // =========================================================================
  // Drop shape assertion custom calls before VHLO legalization
  pass_manager.addPass(mlir::litert_compiler::CreateDropShapeAssertionsPass());

  // Legalize VHLO quant custom calls to StableHLO custom calls before VHLO
  // legalization
  pass_manager.addPass(
      mlir::litert_compiler::CreateLegalizeVhloQuantCustomCallsPass());

  // VHLO -> StableHLO, upgrading VHLO to the current version first.
  mlir::stablehlo::createStablehloDeserializePipeline(pass_manager);

  // Decompose newer StableHLO ops into equivalent older ops for baseline
  // compatibility with the TFLite legalization backend.
  pass_manager.addPass(
      mlir::stablehlo::createStablehloCompatibilityExpanderPass(
          {tflite_supported_stablehlo_version}));

  // CHLO -> StableHLO. CHLO ops that the exporter preserved as
  // `stablehlo.composite "chlo.<op>"` are recomposed first, so that they lower
  // like CHLO ops.
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::CreateChloRecomposeOpsPass());
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::stablehlo::createChloLegalizeToStablehloPass());
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::stablehlo::createShapeLegalizeToStablehloPass());

  pass_manager.addPass(mlir::litert_compiler::CreateTransposeCommuteOpsPass());

  // Uniform Quantization support
  pass_manager.addPass(
      mlir::litert_compiler::CreateComposeUniformQuantizedTypePass());

  // Jax Random legalization
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::tfl::CreateLegalizeJaxRandomPass());

  // Optimization and Canonicalization
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::createCanonicalizerPass());
  pass_manager.addNestedPass<mlir::func::FuncOp>(mlir::createCSEPass());
  pass_manager.addPass(mlir::createSymbolDCEPass());
  pass_manager.addPass(mlir::createInlinerPass());

  // High-level StableHLO optimizations
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::createStablehloUnfuseBatchNormPass());
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::createStablehloFuseConvolutionPass());

  // Build StableHLO composite from PyTorch mark_tensor ops.
  pass_manager.addPass(
      mlir::litert_compiler::createBuildStableHLOCompositePass());
  pass_manager.addPass(mlir::createInlinerPass());

  // Composite lowering.
  pass_manager.addPass(mlir::litert_compiler::CreateCompositeLoweringPass());
  pass_manager.addPass(mlir::createSymbolDCEPass());

  // StableHLO algebraic optimizations. (No einsum -> dot_general legalization:
  // JAX and PyTorch lower einsum to dot_general themselves; stablehlo.einsum is
  // only produced from TF, which goes through
  // AddCoreStablehloOptimizationPasses.)
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::createOptimizePass());

  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::createCanonicalizerPass());
  pass_manager.addNestedPass<mlir::func::FuncOp>(mlir::createCSEPass());

  // =========================================================================
  // 3. HLO to TFLite Legalization Passes
  // =========================================================================
  // HLO -> TFLite legalization
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::CreateUniformQuantizedStableHloToTflPass());
  // Fold and simplify StableHLO into the canonical form the legalization
  // expects (MHLO did this through its folders and canonicalizations).
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::CreateSimplifyHloPass());
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::CreatePrepareHloPass());
  // This pass must be added right before the legalization because pattern
  // rewriter driver applies folding by default.
  pass_manager.addPass(mlir::litert_compiler::CreateUnfoldSplatConstantPass());
  pass_manager.addPass(mlir::litert_compiler::CreateLegalizeHloToTfLitePass());

  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::createLegalizeCompositeToCustomOpPass());
}

// Adds the TFL optimization and quantization passes (stage 4), up to but not
// including `AddFinalizePasses`.
//
// Pruning only sees the module it runs on; `extra_live_resource_keys` names
// the blobs that other modules in the same context (the preserve-region
// bodies) still reference, so that they are not released.
void AddOptimizationPasses(mlir::OpPassManager& pass_manager,
                           const ::litert_compiler::ConverterV2Options& options,
                           std::shared_ptr<const llvm::StringSet<>>
                               extra_live_resource_keys = nullptr) {
  // =========================================================================
  // 4. TFLite Optimization & Quantization Passes
  // =========================================================================
  pass_manager.addPass(mlir::litert_compiler::tfl::CreateLargeConstantFoldPass(
      /*fold_fp16_resource_casts=*/false, /*fold_elementwise_ops=*/true));
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::tfl::CreateCastBf16OpsToF32Pass());

  // Final TFLite optimizations
  pass_manager.addPass(
      mlir::litert_compiler::tfl::CreatePushTransposeThroughEwisePass());
  // The default options keep unsafe fusion of dynamic shaped broadcasts off.
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::tfl::Create<
          mlir::litert_compiler::tfl::OptimizeBroadcastLikePass,
          mlir::litert_compiler::tfl::OptimizeBroadcastLikePassOptions>());
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::tfl::CreateOptimizePass());

  if (!options.unfold_batchmatmul) {
    pass_manager.addPass(
        mlir::litert_compiler::tfl::CreateLargeConstantFoldPass(
            /*fold_fp16_resource_casts=*/false, /*fold_elementwise_ops=*/true));
    pass_manager.addNestedPass<mlir::func::FuncOp>(
        mlir::litert_compiler::tfl::CreateOptimizeBatchMatmulPass());
    pass_manager.addPass(
        mlir::litert_compiler::tfl::CreateLargeConstantFoldPass(
            /*fold_fp16_resource_casts=*/false, /*fold_elementwise_ops=*/true));
    pass_manager.addNestedPass<mlir::func::FuncOp>(
        mlir::litert_compiler::tfl::CreateOptimizePass());
  }

  // Quantization
  pass_manager.addPass(
      mlir::litert_compiler::tfl::CreatePropagateQParamsPass());
  pass_manager.addPass(mlir::litert_compiler::tfl::CreateBiasQuantizerPass(
      options.enable_int8_input_float_output));
  pass_manager.addPass(mlir::litert_compiler::tfl::CreateFuseQDQPass(
      options.enable_int8_input_float_output));

  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::tfl::CreatePostQuantizePass(
          /*emit_quant_adaptor_ops=*/true));
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::createCanonicalizerPass());
  pass_manager.addPass(CreatePruneDeadResourcesPass(extra_live_resource_keys));

  // Some optimizations need to happen on the quantized graph.
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::tfl::CreateOptimizePass());

  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::createCanonicalizerPass());
  pass_manager.addNestedPass<mlir::func::FuncOp>(mlir::createCSEPass());

  // Fold operations on Large DenseResourceElementsAttr constants.
  pass_manager.addPass(mlir::litert_compiler::tfl::CreateLargeConstantFoldPass(
      /*fold_fp16_resource_casts=*/false, /*fold_elementwise_ops=*/true));
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::createCanonicalizerPass());
  pass_manager.addNestedPass<mlir::func::FuncOp>(mlir::createCSEPass());
  pass_manager.addPass(CreatePruneDeadResourcesPass(extra_live_resource_keys));
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::tfl::CreateFuseA4W2DRQFullyConnectedPass());
  // Blockwise dequantizes of constants that no fusion above claimed (e.g.
  // weight-only blockwise quantization) move their parameters onto the tensor
  // type so that they can be exported.
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::tfl::CreateLowerBlockwiseDequantizePass());
  if (options.fold_fp16_casts_into_fully_connected) {
    pass_manager.addNestedPass<mlir::func::FuncOp>(
        mlir::litert_compiler::tfl::
            CreateFoldFp16CastsIntoFullyConnectedPass());
  }
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::createCanonicalizerPass());
  pass_manager.addPass(mlir::createSymbolDCEPass());
  pass_manager.addPass(
      mlir::litert_compiler::tfl::CreateCleanupOptimizationBarrierPass());
  if (!options.enable_x64) {
    pass_manager.addNestedPass<mlir::func::FuncOp>(
        mlir::litert_compiler::tfl::CreateDowncastX64Pass());
    pass_manager.addNestedPass<mlir::func::FuncOp>(
        mlir::createCanonicalizerPass());
  }
}

// Adds the fixed pipeline run on preserve-region bodies in place of
// `AddOptimizationPasses`.
//
// It legalizes what the flatbuffer cannot represent otherwise and fuses
// authored Q/DQ ops into quantized kernels, without propagating quantization
// parameters to ops the author left in float. It has no
// canonicalizer, CSE, constant folding pass or TFL optimization patterns,
// which would rewrite authored ops (e.g. merge adjacent reshapes or fuse
// activations). The quantization passes do run op folders through their greedy
// drivers, so identity ops and ops whose operands are all constants can still
// fold. Fusions that the main pipeline runs after quantization (e.g.
// FuseA4W2DRQFullyConnected, FoldFp16CastsIntoFullyConnected) do not apply in
// regions.
//
// The region boundary must end up with the same types on both sides when the
// bodies are stitched back. That holds because `CastBf16OpsToF32` leaves
// `stablehlo.composite` ops and function signatures alone in both pipelines,
// and `DowncastX64` narrows both function signatures and all op results,
// composites included, in both pipelines.
void AddPreserveRegionPasses(
    mlir::OpPassManager& pass_manager,
    const ::litert_compiler::ConverterV2Options& options) {
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::tfl::CreateCastBf16OpsToF32Pass());

  // Quantization, so that authored Q/DQ ops fuse into quantized kernels.
  // `PropagateQParams` is left out on purpose: it would wrap float ops next
  // to a quantized value in new Q/DQ pairs and rewrite authored Q/DQ chains
  // into requantize ops, so it would quantize more than the author did. Only
  // ops whose operands and results the author quantized are fused.
  // `BiasQuantizer` only fires on ops whose non-bias operands the author
  // already quantized, and gives them the int32 bias their kernel needs.
  pass_manager.addPass(mlir::litert_compiler::tfl::CreateBiasQuantizerPass(
      options.enable_int8_input_float_output));
  pass_manager.addPass(mlir::litert_compiler::tfl::CreateFuseQDQPass(
      options.enable_int8_input_float_output));
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::tfl::CreatePostQuantizePass(
          /*emit_quant_adaptor_ops=*/true));
  pass_manager.addNestedPass<mlir::func::FuncOp>(
      mlir::litert_compiler::tfl::CreateLowerBlockwiseDequantizePass());

  pass_manager.addPass(
      mlir::litert_compiler::tfl::CreateCleanupOptimizationBarrierPass());
  if (!options.enable_x64) {
    // Unlike the main pipeline this is not followed by a canonicalizer, so a
    // 64-bit float constant in a region keeps the `tfl.cast` this inserts.
    pass_manager.addNestedPass<mlir::func::FuncOp>(
        mlir::litert_compiler::tfl::CreateDowncastX64Pass());
  }
}

// Adds the passes that run on the whole module right before export, after the
// preserve-region bodies have been stitched back.
void AddFinalizePasses(mlir::OpPassManager& pass_manager) {
  pass_manager.addPass(
      mlir::litert_compiler::createLegalizeStablehloToVhloPass());
  pass_manager.addPass(mlir::createReconcileUnrealizedCastsPass());
  pass_manager.addPass(CreatePruneDeadResourcesPass());
}

}  // namespace

static absl::Status VerifyInputModule(mlir::ModuleOp module,
                                      absl::string_view debug_dir,
                                      bool enable_debug,
                                      int64_t elide_elements_larger_than = 8) {
  mlir::MLIRContext* context = module->getContext();
  mlir::litert_compiler::tfl::DiagnosticStatusHandler initial_status_handler(
      context, /*propagate=*/false);
  bool verification_failed = mlir::failed(module.verify());
  absl::Status initial_status = initial_status_handler.ConsumeStatus();
  if (verification_failed) {
    std::string err_msg =
        initial_status.ok()
            ? "Input MLIR module verification failed."
            : absl::StrCat("Input MLIR module verification failed: ",
                           initial_status.message());
    std::string status_code =
        initial_status.ok() ? "INVALID_ARGUMENT"
                            : absl::StatusCodeToString(initial_status.code());
    ConversionFailureReporter::WriteFailureJson(
        debug_dir, module, err_msg, "JAX_Export_Module_Verification",
        status_code, /*failing_pass=*/"", /*failing_pass_arg=*/"",
        /*write_module_artifacts=*/enable_debug, /*failing_function=*/"",
        elide_elements_larger_than);
    return absl::InvalidArgumentError(err_msg);
  }
  return absl::OkStatus();
}

struct PassTimingSession {
  std::unique_ptr<std::string> timing_buffer;
  std::unique_ptr<llvm::raw_string_ostream> timing_stream;
  std::string debug_dir;
};

static PassTimingSession CreatePassTimingSession(absl::string_view debug_dir) {
  PassTimingSession session;
  session.debug_dir = std::string(debug_dir);
  session.timing_buffer = std::make_unique<std::string>();
  session.timing_stream =
      std::make_unique<llvm::raw_string_ostream>(*session.timing_buffer);
  return session;
}

static void AttachPassTiming(mlir::PassManager& pm,
                             PassTimingSession& session) {
  auto timing_manager = std::make_unique<mlir::DefaultTimingManager>();
  timing_manager->setEnabled(true);
  timing_manager->setDisplayMode(mlir::DefaultTimingManager::DisplayMode::List);

  if (session.timing_stream) {
    timing_manager->setOutput(mlir::createOutputStrategy(
        mlir::DefaultTimingManager::OutputFormat::Text,
        *session.timing_stream));
  }

  pm.enableTiming(std::move(timing_manager));
}

namespace {

// Lightweight func inliner interface for single-block functions, avoiding
// mlir::func::registerInlinerExtension's dependency on ControlFlowDialect.
struct LiteRtFuncInlinerInterface : public mlir::DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;

  bool isLegalToInline(mlir::Operation* call, mlir::Operation* callable,
                       bool would_be_cloned) const final {
    auto call_op = mlir::dyn_cast<mlir::func::CallOp>(call);
    auto func_op = mlir::dyn_cast<mlir::func::FuncOp>(callable);
    return !(call_op && call_op.getNoInline()) &&
           !(func_op &&
             (func_op.getNoInline() || !func_op.getBody().hasOneBlock()));
  }

  bool isLegalToInline(mlir::Operation*, mlir::Region*, bool,
                       mlir::IRMapping&) const final {
    return true;
  }

  bool isLegalToInline(mlir::Region* dest, mlir::Region* src, bool,
                       mlir::IRMapping&) const final {
    return src->hasOneBlock();
  }

  void handleTerminator(mlir::Operation* op, mlir::Block* new_dest) const final {
    llvm_unreachable("multi-block inlining is not supported");
  }

  void handleTerminator(mlir::Operation* op,
                        mlir::ValueRange values_to_repl) const final {
    auto return_op = mlir::cast<mlir::func::ReturnOp>(op);
    for (const auto& it : llvm::enumerate(return_op.getOperands())) {
      values_to_repl[it.index()].replaceAllUsesWith(it.value());
    }
  }
};

void RegisterLiteRtFuncInlinerExtension(mlir::DialectRegistry& registry) {
  registry.addExtension(
      +[](mlir::MLIRContext* ctx, mlir::func::FuncDialect* dialect) {
        dialect->addInterfaces<LiteRtFuncInlinerInterface>();
      });
}

}  // namespace

absl::Status ConvertStableHloToTFLite(
    mlir::ModuleOp module, const ::litert_compiler::ConverterV2Options& options,
    llvm::raw_pwrite_stream& export_stream) {
  mlir::MLIRContext* context = module->getContext();
  mlir::DialectRegistry registry;
  RegisterLiteRtFuncInlinerExtension(registry);
  registry.insert<mlir::litert_compiler::tfl::TensorFlowLiteDialect,
                  mlir::stablehlo::StablehloDialect, mlir::vhlo::VhloDialect,
                  mlir::quant::QuantDialect>();
  context->appendDialectRegistry(registry);
  context->loadAllAvailableDialects();

  bool enable_debug = options.enable_debug;
  std::string debug_dir =
      ConversionFailureReporter::GetOrCreateDebugDir(options.debug_dir);

  int64_t elide_elements_larger_than =
      options.debug_options.elide_elementsattrs_if_larger.value_or(8);

  if (auto status = VerifyInputModule(module, debug_dir, enable_debug,
                                      elide_elements_larger_than);
      !status.ok()) {
    return status;
  }

  PassTimingSession timing_session;
  if (enable_debug) {
    timing_session = CreatePassTimingSession(debug_dir);
  }

  PipelineFailureCoordinator failure_coordinator(debug_dir, enable_debug,
                                                 elide_elements_larger_than);

  // Runs the passes `add_passes` adds on `target`, with the converter's
  // instrumentation. The pipeline runs in several pieces so that preserve
  // regions can be split off after lowering; each piece gets the same setup.
  // Debug artifacts are therefore per piece: IR dump step numbers restart and
  // `ir_dump_dir` gets one timestamped directory per pass manager.
  auto run_passes =
      [&](mlir::ModuleOp target,
          absl::FunctionRef<void(mlir::OpPassManager&)> add_passes)
      -> absl::Status {
    mlir::PassManager pm(context);

    if (enable_debug) {
      pm.getContext()->disableMultithreading();
      AttachPassTiming(pm, timing_session);
      pm.addInstrumentation(failure_coordinator.CreateInstrumentation(
          options.debug_options.print_ir_before,
          options.debug_options.print_ir_after));
    } else {
      mlir::litert_compiler::tfl::InitPassManager(pm, options.debug_options);
    }

    add_passes(pm);

    mlir::litert_compiler::tfl::DiagnosticStatusHandler status_handler(
        context,
        /*propagate=*/false);
    if (mlir::succeeded(pm.run(target))) return absl::OkStatus();
    return failure_coordinator.ReportFailure(target,
                                             status_handler.ConsumeStatus());
  };

  // Runs a step outside of a pass manager, turning its diagnostics into the
  // returned status.
  auto run_step =
      [&](absl::FunctionRef<mlir::LogicalResult()> step) -> absl::Status {
    mlir::litert_compiler::tfl::DiagnosticStatusHandler status_handler(
        context,
        /*propagate=*/false);
    if (mlir::succeeded(step())) return absl::OkStatus();
    return failure_coordinator.ReportFailure(module,
                                             status_handler.ConsumeStatus());
  };

  auto run_pipeline = [&]() -> absl::Status {
    absl::Status status = run_passes(module, AddLoweringPasses);
    if (!status.ok()) return status;

    if (!HasPreserveRegions(module)) {
      return run_passes(module, [&](mlir::OpPassManager& pm) {
        AddOptimizationPasses(pm, options);
        AddFinalizePasses(pm);
      });
    }

    // Preserve regions: optimize the main module and the region bodies with
    // different pipelines, in separate modules, then stitch them back.
    mlir::OwningOpRef<mlir::ModuleOp> regions;
    status = run_step([&]() -> mlir::LogicalResult {
      auto split = SplitPreserveRegions(module);
      if (mlir::failed(split)) return mlir::failure();
      regions = std::move(*split);
      return mlir::success();
    });
    if (!status.ok()) return status;
    status = run_passes(*regions, [&](mlir::OpPassManager& pm) {
      AddPreserveRegionPasses(pm, options);
    });
    if (!status.ok()) return status;
    // The region bodies are final now. The blobs they reference must survive
    // the main module's pruning until the bodies are stitched back.
    auto region_resource_keys = std::make_shared<llvm::StringSet<>>();
    CollectResourceKeys(*regions, *region_resource_keys);
    status = run_passes(module, [&](mlir::OpPassManager& pm) {
      AddOptimizationPasses(pm, options, region_resource_keys);
    });
    if (!status.ok()) return status;
    status = run_step([&] { return StitchPreserveRegions(module, *regions); });
    if (!status.ok()) return status;
    return run_passes(module, AddFinalizePasses);
  };
  absl::Status pipeline_status = run_pipeline();

  if (timing_session.timing_stream) {
    timing_session.timing_stream->flush();
    if (!timing_session.debug_dir.empty() && timing_session.timing_buffer &&
        !timing_session.timing_buffer->empty()) {
      (void)CreateDirectories(timing_session.debug_dir);
      std::string timing_file =
          absl::StrCat(timing_session.debug_dir, "/mlir_pass_timing.log");
      (void)WriteStringToFile(timing_file, *timing_session.timing_buffer);
    }
  }

  if (!pipeline_status.ok()) {
    return pipeline_status;
  }

  std::string diag_errors;
  SerializationDiagHandler diag_handler(module.getContext(), &diag_errors);

  auto status =
      mlir::litert_compiler::tfl::ExportFlatbuffer(module, export_stream);

  if (!status.ok()) {
    return failure_coordinator.ReportSerializationFailure(module, status,
                                                          diag_errors);
  }

  return absl::OkStatus();
}

}  // namespace mlir::litert_compiler::tfl
