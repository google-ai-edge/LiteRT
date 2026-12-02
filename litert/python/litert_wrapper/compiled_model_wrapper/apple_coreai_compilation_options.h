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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_PYTHON_LITERT_WRAPPER_COMPILED_MODEL_WRAPPER_APPLE_COREAI_COMPILATION_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_PYTHON_LITERT_WRAPPER_COMPILED_MODEL_WRAPPER_APPLE_COREAI_COMPILATION_OPTIONS_H_

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_options.h"

namespace litert::compiled_model_wrapper {

// Apple CoreAI options of the Python CompiledModel API, in the sentinel
// encoding of the pybind wrapper: a negative `compute_unit` or
// `keep_model_cache` and an empty `model_cache_directory` mean "unset".
struct AppleCoreAiCompilationOptions {
  int compute_unit = -1;
  absl::string_view model_cache_directory;
  int keep_model_cache = -1;
};

// Whether any Apple CoreAI option is set.
bool HasAppleCoreAiOptions(const AppleCoreAiCompilationOptions& apple_options);

// Adds the set Apple CoreAI options to `options` (as the
// `litert::apple_coreai::AppleCoreAiOptions` opaque options item). Unset
// fields are left at the runtime defaults; nothing is added when no field is
// set.
//
// Returns an error for a compute unit that does not name a
// `LiteRtAppleCoreAiComputeUnit` or a directory the C API rejects.
Expected<void> PopulateAppleCoreAiOptions(
    Options& options, const AppleCoreAiCompilationOptions& apple_options);

}  // namespace litert::compiled_model_wrapper

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_PYTHON_LITERT_WRAPPER_COMPILED_MODEL_WRAPPER_APPLE_COREAI_COMPILATION_OPTIONS_H_
