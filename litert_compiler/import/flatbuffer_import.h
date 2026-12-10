/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_IMPORT_FLATBUFFER_IMPORT_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_IMPORT_FLATBUFFER_IMPORT_H_

#include <string>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

namespace mlir::litert_compiler {

// Converts a TFLite flatbuffer stored in `buffer` to a MLIR module of TFLite,
// StableHLO (or VHLO) and func ops. Loads the dialects it needs into
// `context`.
//
// The buffer must live for the duration of the function call, and holds the
// whole model file, including the data stored after the flatbuffer (buffers
// and custom options referenced by offset). The caller receives ownership of
// the module. `base_loc` is used for error reporting and debug info.
//
// Returns nullptr on failure, and more specific errors are emitted via the
// context.
//
// If `use_external_constant` is true, it creates `tfl.external_const` instead
// of `tfl.const`. If `ordered_output_arrays` is not empty, then the imported
// main function only returns these tensors in the same order. If
// `experimental_prune_unreachable_nodes_unconditionally` is true, nodes that
// are not ancestors of the output nodes are pruned. Unless
// `disable_vhlo_to_stablehlo` is true, the VHLO ops of the model are converted
// to StableHLO.
//
// Unlike the TensorFlow importer, STRING, RESOURCE and VARIANT tensors are
// imported with the TFLite element types (`!tfl.string`, `!tfl.resource` and
// `!tfl.variant`), and control dependencies stored in the model metadata are
// ignored.
OwningOpRef<ModuleOp> FlatBufferToMlir(
    absl::string_view buffer, MLIRContext* context, Location base_loc,
    bool use_external_constant = false,
    const std::vector<std::string>& ordered_input_arrays = {},
    const std::vector<std::string>& ordered_output_arrays = {},
    bool experimental_prune_unreachable_nodes_unconditionally = false,
    bool disable_vhlo_to_stablehlo = false);

}  // namespace mlir::litert_compiler

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_IMPORT_FLATBUFFER_IMPORT_H_
