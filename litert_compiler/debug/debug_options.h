/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_DEBUG_DEBUG_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_DEBUG_DEBUG_OPTIONS_H_

#include <cstdint>
#include <optional>
#include <string>

namespace litert_compiler {

// Additional parameters that control the debug behavior of the Converter.
struct DebugOptions {
  // If not empty, dumps MLIR to the specified directory. The initial state of
  // the MLIR after import will be dumped at the beginning of each pass manager
  // run. Additionally, MLIR will be dumped before and after each pass
  // depending on pass names and functions matched using the
  // `ir_dump_pass_regex` and `ir_dump_func_regex` values.
  std::string ir_dump_dir;

  // Regular expression that matches the names of passes in pascal case (e.g.,
  // FooPass) before/after which MLIR will be dumped. Effective only if
  // ir_dump_dir is not empty.
  std::string ir_dump_pass_regex = ".*";

  // Regular expression that matches the names of functions to be dumped. MLIR
  // modules are dumped only if there's at least one public function in the
  // module whose name matches the pattern. Effective only if ir_dump_dir is
  // not empty.
  std::string ir_dump_func_regex = ".*";

  // If true, report the execution time of each MLIR pass.
  bool enable_timing = false;

  // Prints MLIR before specified passes. Supports regular expressions for
  // matching against the names of the desired passes.
  std::string print_ir_before;

  // Prints MLIR after specified passes. Supports regular expressions for
  // matching against the names of the desired passes. Currently only prints
  // after a pass if the MLIR is mutated.
  std::string print_ir_after;

  // If true, always print the top-level operation when printing IR for
  // print_ir_[before|after].
  bool print_ir_module_scope = true;

  // Elide ElementsAttrs with "..." that have more elements than the given
  // upper limit.
  std::optional<int64_t> elide_elementsattrs_if_larger;

  // If true, log RSS memory usage (in MB) before and after each MLIR pass.
  bool log_rss = false;
};

}  // namespace litert_compiler

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_DEBUG_DEBUG_OPTIONS_H_
