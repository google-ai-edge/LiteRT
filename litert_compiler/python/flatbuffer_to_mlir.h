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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_PYTHON_FLATBUFFER_TO_MLIR_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_PYTHON_FLATBUFFER_TO_MLIR_H_

#include <cstdint>
#include <optional>
#include <string>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

// Translations between TFLite flatbuffers and MLIR (textual IR or bytecode),
// e.g. to inspect or edit a converted model.

namespace mlir::litert_compiler {

// Options to print MLIR textual IR. They mirror the `-mlir-*` printing flags
// of MLIR tools.
struct MlirPrintOptions {
  // Elides elements attributes with more elements than this.
  std::optional<int64_t> elide_elements_attrs_if_larger;
  // Prints the locations of the ops.
  bool enable_debug_info = false;
  // Prints the locations in a more readable (but not parsable) form. Requires
  // `enable_debug_info`.
  bool pretty_debug_info = false;
  // Prints the ops in the generic form.
  bool print_generic_op_form = false;
  // Prints the ops without the context of their parents (e.g. SSA names
  // aren't shared with the rest of the module).
  bool use_local_scope = false;
};

// Translates the TFLite model `flatbuffer` (the whole model file) to an MLIR
// module of TFLite, StableHLO and func ops. Returns MLIR bytecode if
// `bytecode` is true, and textual IR printed with `print_options` otherwise.
absl::StatusOr<std::string> FlatbufferToMlir(
    absl::string_view flatbuffer, bool bytecode,
    const MlirPrintOptions& print_options = {});

// Translates `mlir`, an MLIR module (textual IR or bytecode) of TFLite,
// StableHLO (or VHLO) and func ops, e.g. one returned by `FlatbufferToMlir`,
// to a TFLite model.
absl::StatusOr<std::string> MlirToFlatbuffer(absl::string_view mlir);

}  // namespace mlir::litert_compiler

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_PYTHON_FLATBUFFER_TO_MLIR_H_
