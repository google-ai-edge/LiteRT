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

#include "litert/c/options/litert_runtime_options.h"

#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "litert/c/internal/litert_options_encoder.h"
#include "litert/c/internal/litert_options_helper.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_macros.h"

struct LrtRuntimeOptions {
  std::optional<bool> enable_profiling;
  std::optional<LiteRtErrorReporterMode> error_reporter_mode;
  std::optional<bool> compress_quantization_zero_points;
  std::optional<bool> disable_delegate_clustering;
  std::vector<std::string> selected_signature_keys;
  std::optional<bool> fail_on_compiler_plugin_error;
};

LiteRtStatus LrtCreateRuntimeOptions(LrtRuntimeOptions** options) {
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *options = new LrtRuntimeOptions();
  if (!*options) {
    return kLiteRtStatusErrorMemoryAllocationFailure;
  }
  return kLiteRtStatusOk;
}

void LrtDestroyRuntimeOptions(LrtRuntimeOptions* options) {
  if (options) {
    delete options;
  }
}

LiteRtStatus LrtGetOpaqueRuntimeOptionsData(const LrtRuntimeOptions* options,
                                            const char** identifier,
                                            void** payload,
                                            void (**payload_deleter)(void*)) {
  if (!options || !identifier || !payload || !payload_deleter) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  litert::internal::OptionsEncoder encoder;
  if (options->enable_profiling.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeBool(
        "enable_profiling", options->enable_profiling.value()));
  }
  if (options->error_reporter_mode.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(
        "error_reporter_mode",
        static_cast<int>(options->error_reporter_mode.value())));
  }
  if (options->compress_quantization_zero_points.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeBool("compress_quantization_zero_points",
                           options->compress_quantization_zero_points.value()));
  }
  if (options->disable_delegate_clustering.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeBool("disable_delegate_clustering",
                           options->disable_delegate_clustering.value()));
  }
  if (!options->selected_signature_keys.empty()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeStringArray(
        "selected_signature_keys", options->selected_signature_keys));
  }
  if (options->fail_on_compiler_plugin_error.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeBool("fail_on_compiler_plugin_error",
                           options->fail_on_compiler_plugin_error.value()));
  }

  *identifier = LrtGetRuntimeOptionsIdentifier();
  litert::internal::MakeCStringPayload(encoder.Str(), payload, payload_deleter);

  return kLiteRtStatusOk;
}

const char* LrtGetRuntimeOptionsIdentifier() {
  return "runtime_options_string";
}

LiteRtStatus LrtSetRuntimeOptionsEnableProfiling(LrtRuntimeOptions* options,
                                                 bool enable_profiling) {
  if (!options) return kLiteRtStatusErrorInvalidArgument;
  options->enable_profiling = enable_profiling;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetRuntimeOptionsEnableProfiling(
    const LrtRuntimeOptions* options, bool* enable_profiling) {
  if (!options || !enable_profiling) return kLiteRtStatusErrorInvalidArgument;
  if (!options->enable_profiling.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *enable_profiling = options->enable_profiling.value();
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetRuntimeOptionsErrorReporterMode(
    LrtRuntimeOptions* options, LiteRtErrorReporterMode error_reporter_mode) {
  if (!options) return kLiteRtStatusErrorInvalidArgument;
  options->error_reporter_mode = error_reporter_mode;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetRuntimeOptionsErrorReporterMode(
    const LrtRuntimeOptions* options,
    LiteRtErrorReporterMode* error_reporter_mode) {
  if (!options || !error_reporter_mode)
    return kLiteRtStatusErrorInvalidArgument;
  if (!options->error_reporter_mode.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *error_reporter_mode = options->error_reporter_mode.value();
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetRuntimeOptionsCompressQuantizationZeroPoints(
    LrtRuntimeOptions* options, bool compress_zero_points) {
  if (!options) return kLiteRtStatusErrorInvalidArgument;
  options->compress_quantization_zero_points = compress_zero_points;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetRuntimeOptionsCompressQuantizationZeroPoints(
    const LrtRuntimeOptions* options, bool* compress_zero_points) {
  if (!options || !compress_zero_points)
    return kLiteRtStatusErrorInvalidArgument;
  if (!options->compress_quantization_zero_points.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *compress_zero_points = options->compress_quantization_zero_points.value();
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetRuntimeOptionsDisableDelegateClustering(
    LrtRuntimeOptions* options, bool disable_delegate_clustering) {
  if (!options) return kLiteRtStatusErrorInvalidArgument;
  options->disable_delegate_clustering = disable_delegate_clustering;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetRuntimeOptionsDisableDelegateClustering(
    const LrtRuntimeOptions* options, bool* disable_delegate_clustering) {
  if (!options || !disable_delegate_clustering)
    return kLiteRtStatusErrorInvalidArgument;
  if (!options->disable_delegate_clustering.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *disable_delegate_clustering = options->disable_delegate_clustering.value();
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetRuntimeOptionsFailOnCompilerPluginError(
    LrtRuntimeOptions* options, bool fail_on_compiler_plugin_error) {
  if (!options) return kLiteRtStatusErrorInvalidArgument;
  options->fail_on_compiler_plugin_error = fail_on_compiler_plugin_error;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetRuntimeOptionsFailOnCompilerPluginError(
    const LrtRuntimeOptions* options, bool* fail_on_compiler_plugin_error) {
  if (!options || !fail_on_compiler_plugin_error)
    return kLiteRtStatusErrorInvalidArgument;
  if (!options->fail_on_compiler_plugin_error.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *fail_on_compiler_plugin_error =
      options->fail_on_compiler_plugin_error.value();
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetRuntimeOptionsSelectedSignatures(
    LrtRuntimeOptions* options, const std::vector<std::string>& keys) {
  if (!options) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (keys.empty()) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  // Validate each key is non-empty and unique.
  absl::flat_hash_set<std::string> seen;
  seen.reserve(keys.size());
  for (const std::string& key : keys) {
    if (key.empty()) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (!seen.insert(key).second) {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }

  options->selected_signature_keys = keys;
  return kLiteRtStatusOk;
}
