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

#include "litert_compiler/python/flatbuffer_to_mlir.h"

#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SMLoc.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/Func/IR/FuncDialect.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "litert_compiler/export/export.h"
#include "litert_compiler/import/flatbuffer_import.h"
#include "litert_compiler/ir/tfl_ops.h"
#include "litert_compiler/quantization/ir/QuantOps.h"
#include "litert_compiler/stablehlo/transforms/stablehlo_passes.h"
#include "litert_compiler/utils/diagnostic_status_handler.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/dialect/VhloOps.h"

namespace mlir::litert_compiler {
namespace {

// Returns the errors collected by `handler`, or an error with `message` if no
// error was reported.
absl::Status ErrorStatus(tfl::DiagnosticStatusHandler& handler,
                         absl::string_view message) {
  absl::Status status = handler.ConsumeStatus();
  if (status.ok()) return absl::InternalError(message);
  return absl::Status(status.code(),
                      absl::StrCat(message, ": ", status.message()));
}

}  // namespace

absl::StatusOr<std::string> FlatbufferToMlir(
    absl::string_view flatbuffer, bool bytecode,
    const MlirPrintOptions& print_options) {
  // The importer loads the dialects it needs.
  MLIRContext context;
  tfl::DiagnosticStatusHandler handler(&context);

  OwningOpRef<ModuleOp> module = FlatBufferToMlir(
      flatbuffer, &context, FileLineColLoc::get(&context, "flatbuffer", 0, 0));
  if (!module) {
    return ErrorStatus(handler, "Failed to import the TFLite flatbuffer");
  }
  if (failed(verify(*module))) {
    return ErrorStatus(handler, "The imported module is invalid");
  }

  std::string output;
  llvm::raw_string_ostream stream(output);
  if (bytecode) {
    if (failed(writeBytecodeToFile(*module, stream))) {
      return ErrorStatus(handler, "Failed to write MLIR bytecode");
    }
  } else {
    OpPrintingFlags flags;
    if (print_options.elide_elements_attrs_if_larger.has_value()) {
      flags.elideLargeElementsAttrs(
          *print_options.elide_elements_attrs_if_larger);
    }
    if (print_options.enable_debug_info) {
      flags.enableDebugInfo(/*enable=*/true,
                            /*prettyForm=*/print_options.pretty_debug_info);
    }
    if (print_options.print_generic_op_form) flags.printGenericOpForm();
    if (print_options.use_local_scope) flags.useLocalScope();
    module->print(stream, flags);
  }
  stream.flush();
  // Clears errors reported without failing the translation, which the handler
  // would otherwise DCHECK on. Warnings aren't collected.
  handler.ConsumeStatus().IgnoreError();
  return output;
}

absl::StatusOr<std::string> MlirToFlatbuffer(absl::string_view mlir) {
  DialectRegistry registry;
  registry
      .insert<arith::ArithDialect, func::FuncDialect, quant::QuantDialect,
              quantfork::QuantizationForkDialect, tfl::TensorFlowLiteDialect,
              stablehlo::StablehloDialect, vhlo::VhloDialect>();
  MLIRContext context(registry);
  tfl::DiagnosticStatusHandler handler(&context);

  // A copy, as the bytecode reader requires an aligned buffer.
  llvm::SourceMgr source_mgr;
  source_mgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(
          llvm::StringRef(mlir.data(), mlir.size()), "mlir"),
      llvm::SMLoc());
  OwningOpRef<ModuleOp> module =
      parseSourceFile<ModuleOp>(source_mgr, ParserConfig(&context));
  if (!module) return ErrorStatus(handler, "Failed to parse the MLIR module");
  if (failed(verify(*module))) {
    return ErrorStatus(handler, "The MLIR module is invalid");
  }

  // The exporter serializes StableHLO ops in the VHLO form.
  PassManager pass_manager(&context);
  pass_manager.addPass(createLegalizeStablehloToVhloPass());
  pass_manager.addPass(createReconcileUnrealizedCastsPass());
  if (failed(pass_manager.run(*module))) {
    return ErrorStatus(handler, "Failed to legalize StableHLO to VHLO");
  }

  llvm::SmallVector<char, 0> flatbuffer;
  llvm::raw_svector_ostream stream(flatbuffer);
  if (absl::Status status = tfl::ExportFlatbuffer(*module, stream);
      !status.ok()) {
    absl::Status diagnostics = handler.ConsumeStatus();
    if (diagnostics.ok()) return status;
    return absl::Status(status.code(), absl::StrCat(status.message(), ": ",
                                                    diagnostics.message()));
  }
  handler.ConsumeStatus().IgnoreError();
  return std::string(flatbuffer.data(), flatbuffer.size());
}

}  // namespace mlir::litert_compiler
