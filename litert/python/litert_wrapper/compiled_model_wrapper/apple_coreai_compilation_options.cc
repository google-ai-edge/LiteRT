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

#include "litert/python/litert_wrapper/compiled_model_wrapper/apple_coreai_compilation_options.h"

#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_apple_coreai_options.h"

namespace litert::compiled_model_wrapper {

bool HasAppleCoreAiOptions(const AppleCoreAiCompilationOptions& apple_options) {
  return apple_options.compute_unit >= 0 ||
         !apple_options.model_cache_directory.empty() ||
         apple_options.keep_model_cache >= 0;
}

Expected<void> PopulateAppleCoreAiOptions(
    Options& options, const AppleCoreAiCompilationOptions& apple_options) {
  if (!HasAppleCoreAiOptions(apple_options)) {
    return {};
  }
  LITERT_ASSIGN_OR_RETURN(
      auto& coreai_options,
      options.GetOptions<apple_coreai::AppleCoreAiOptions>());
  if (apple_options.compute_unit >= 0) {
    // `SetComputeUnit` rejects values that do not name an enumerator.
    LITERT_RETURN_IF_ERROR(coreai_options.SetComputeUnit(
        static_cast<apple_coreai::AppleCoreAiOptions::ComputeUnit>(
            apple_options.compute_unit)));
  }
  if (!apple_options.model_cache_directory.empty()) {
    LITERT_RETURN_IF_ERROR(coreai_options.SetModelCacheDirectory(
        apple_options.model_cache_directory));
  }
  if (apple_options.keep_model_cache >= 0) {
    LITERT_RETURN_IF_ERROR(
        coreai_options.SetKeepModelCache(apple_options.keep_model_cache != 0));
  }
  return {};
}

}  // namespace litert::compiled_model_wrapper
