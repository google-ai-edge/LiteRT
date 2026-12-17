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

#include "litert_compiler/python/mlir_bytecode_to_tflite.h"

#include <memory>
#include <string>
#include <utility>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/FileUtilities.h"
#include "litert_compiler/converter_v2_options.h"
#include "litert_compiler/core/macros.h"
#include "litert_compiler/export/export.h"
#include "litert_compiler/ir/tfl_ops.h"
#include "litert_compiler/python/slim_model_importer.h"
#include "litert_compiler/python/stablehlo_tfl_pipeline.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/dialect/VhloOps.h"

namespace mlir::litert_compiler {

absl::Status ConvertMlirBytecodeToTFLite(
    const ::litert_compiler::ConverterV2Options& options,
    absl::string_view model_dir, llvm::raw_pwrite_stream& export_stream) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::BuiltinDialect, mlir::func::FuncDialect,
                  mlir::stablehlo::StablehloDialect, mlir::vhlo::VhloDialect,
                  mlir::litert_compiler::tfl::TensorFlowLiteDialect,
                  mlir::quant::QuantDialect>();
  auto context = std::make_unique<mlir::MLIRContext>(registry);
  context->loadAllAvailableDialects();

  auto module_or =
      LoadSlimModel(model_dir, context.get(), options.tf_tensor_names);
  if (!module_or.ok()) return module_or.status();
  auto module = std::move(module_or).value();

  if (!options.metadata.empty()) {
    // Read by the exporter, which adds each entry to the model metadata.
    llvm::SmallVector<mlir::NamedAttribute> metadata;
    for (const auto& [name, value] : options.metadata) {
      if (name == tflite_metadata_min_runtime_version ||
          name == tflite_metadata_buffer_location) {
        return absl::InvalidArgumentError(
            absl::StrCat("Metadata name '", name, "' is reserved."));
      }
      metadata.push_back(
          mlir::NamedAttribute(mlir::StringAttr::get(context.get(), name),
                               mlir::StringAttr::get(context.get(), value)));
    }
    module->getOperation()->setAttr(
        tfl::kMetadataAttrName,
        mlir::DictionaryAttr::get(context.get(), metadata));
  }

  if (options.inline_buffers) {
    module->getOperation()->setAttr(tfl::kInlineBuffersAttrName,
                                    mlir::UnitAttr::get(context.get()));
  }

  return mlir::litert_compiler::tfl::ConvertStableHloToTFLite(*module, options,
                                                              export_stream);
}

absl::Status ConvertMlirBytecodeToTFLite(
    const ::litert_compiler::ConverterV2Options& options,
    absl::string_view model_dir, absl::string_view output_file_path) {
  std::string error_msg;
  auto output = mlir::openOutputFile(output_file_path, &error_msg);
  if (!output) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to open output file: ", error_msg));
  }
  auto status = ConvertMlirBytecodeToTFLite(options, model_dir, output->os());
  if (!status.ok()) return status;
  output->os().close();
  if (output->os().has_error()) {
    return absl::InternalError("Error writing to output file.");
  }
  output->keep();
  return absl::OkStatus();
}

}  // namespace mlir::litert_compiler
