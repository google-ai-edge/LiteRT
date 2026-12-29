// Copyright 2025 Google LLC.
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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_LITERT_RUNTIME_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_LITERT_RUNTIME_OPTIONS_H_

#include <cstddef>
#include <string>
#include <vector>

#include "litert/c/litert_common.h"

// Internal LiteRt runtime options struct. This data structure is used to
// pass runtime options to the interpreter and will be used in the framework
// code.
struct LiteRtRuntimeOptionsT {
  // If true, the interpreter will enable profiling.
  bool enable_profiling = false;

  // Error reporter mode to use for this model
  LiteRtErrorReporterMode error_reporter_mode =
      LiteRtErrorReporterMode::kLiteRtErrorReporterModeNone;

  // If true, per-channel quantization zero-points that are all identical will
  // be stored as a single value to reduce memory usage.
  bool compress_quantization_zero_points = false;

  // If true, the interpreter will disable delegate clustering.
  bool disable_delegate_clustering = false;

  // The selected TFLite signature keys identifying the root subgraphs that the
  // compiled model prepares for execution. Empty means all signatures are
  // active.
  std::vector<std::string> selected_signature_keys;

  // If true, creating a compiled model fails when the compiler plugins fail,
  // instead of running the model without compiler plugins (see
  // litert::internal::CheckFallbackAfterPluginFailure).
  bool fail_on_compiler_plugin_error = false;

  static const char* Identifier() { return "runtime_options_string"; }
};

namespace litert {
namespace internal {

LiteRtStatus ParseLiteRtRuntimeOptions(const void* data, size_t size,
                                       LiteRtRuntimeOptionsT* options);

}  // namespace internal
}  // namespace litert

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_LITERT_RUNTIME_OPTIONS_H_
