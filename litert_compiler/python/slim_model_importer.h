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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_PYTHON_SLIM_MODEL_IMPORTER_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_PYTHON_SLIM_MODEL_IMPORTER_H_

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

namespace mlir::litert_compiler {

// Loads a slim model from a directory.
// The directory is expected to contain:
// - weights_metadata.json
// - params.bin
// - one or more .mlirbc files as specified in weights_metadata.json
//
// With `tf_tensor_names`, the signature input and output tensors are named
// like the TF SavedModel converter names them (`<signature>_<input>:0`,
// `StatefulPartitionedCall:<index>`), which existing runtimes and tools look
// tensors up by.
absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> LoadSlimModel(
    absl::string_view model_dir, mlir::MLIRContext* context,
    bool tf_tensor_names = false);

}  // namespace mlir::litert_compiler

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_PYTHON_SLIM_MODEL_IMPORTER_H_
