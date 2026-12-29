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

#include "litert/runtime/litert_runtime_options.h"

#include <cstddef>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_toml_parser.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_macros.h"

namespace litert {
namespace internal {

LiteRtStatus ParseLiteRtRuntimeOptions(const void* data, size_t size,
                                       LiteRtRuntimeOptionsT* options) {
  if (!data || size == 0 || !options) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  absl::string_view payload(static_cast<const char*>(data), size);

  return litert::internal::ParseToml(
      payload,
      [options](absl::string_view key,
                absl::string_view value) -> LiteRtStatus {
        if (key == "enable_profiling") {
          LITERT_ASSIGN_OR_RETURN(options->enable_profiling,
                                  litert::internal::ParseTomlBool(value));
        } else if (key == "compress_quantization_zero_points") {
          LITERT_ASSIGN_OR_RETURN(options->compress_quantization_zero_points,
                                  litert::internal::ParseTomlBool(value));
        } else if (key == "error_reporter_mode") {
          LITERT_ASSIGN_OR_RETURN(auto val,
                                  litert::internal::ParseTomlInt(value));
          options->error_reporter_mode =
              static_cast<LiteRtErrorReporterMode>(val);
        } else if (key == "disable_delegate_clustering") {
          LITERT_ASSIGN_OR_RETURN(options->disable_delegate_clustering,
                                  litert::internal::ParseTomlBool(value));
        } else if (key == "selected_signature_keys") {
          LITERT_ASSIGN_OR_RETURN(
              options->selected_signature_keys,
              litert::internal::ParseTomlStringArray(value));
        } else if (key == "fail_on_compiler_plugin_error") {
          LITERT_ASSIGN_OR_RETURN(options->fail_on_compiler_plugin_error,
                                  litert::internal::ParseTomlBool(value));
        }
        return kLiteRtStatusOk;
      });
}

}  // namespace internal
}  // namespace litert
