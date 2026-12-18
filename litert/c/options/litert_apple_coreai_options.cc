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

#include "litert/c/options/litert_apple_coreai_options.h"

#include <cstdint>
#include <optional>
#include <string>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_options_encoder.h"
#include "litert/c/internal/litert_options_helper.h"
#include "litert/c/internal/litert_toml_parser.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_macros.h"

namespace {

// TOML keys of the serialized payload. These are part of the wire format shared
// with every reader of the payload; never rename them.
constexpr absl::string_view kComputeUnitKey = "compute_unit";
constexpr absl::string_view kModelCacheDirectoryKey = "model_cache_directory";
constexpr absl::string_view kKeepModelCacheKey = "keep_model_cache";
constexpr absl::string_view kUseRuntimeOwnedBuffersKey =
    "use_runtime_owned_buffers";
constexpr absl::string_view kUseBorrowedIoKey = "use_borrowed_io";

// Value reported by the getters when the corresponding field is unset.
constexpr LiteRtAppleCoreAiComputeUnit kDefaultComputeUnit =
    kLiteRtAppleCoreAiComputeUnitAuto;
constexpr char kDefaultModelCacheDirectory[] = "";
constexpr bool kDefaultKeepModelCache = false;
constexpr bool kDefaultUseRuntimeOwnedBuffers = true;
constexpr bool kDefaultUseBorrowedIo = true;

// The payload is a line-based document: a value containing a line break would
// be split into several keys when parsed back.
constexpr absl::string_view kLineBreakCharacters = "\r\n";

bool IsValidComputeUnit(int64_t value) {
  return value >= kLiteRtAppleCoreAiComputeUnitAuto &&
         value <= kLiteRtAppleCoreAiComputeUnitNeuralEngine;
}

}  // namespace

// Fields are optional so that only explicitly set values are serialized: this
// keeps the payload minimal and lets readers apply their own defaults.
struct LrtAppleCoreAiOptionsT {
  std::optional<LiteRtAppleCoreAiComputeUnit> compute_unit;
  std::optional<std::string> model_cache_directory;
  std::optional<bool> keep_model_cache;
  std::optional<bool> use_runtime_owned_buffers;
  std::optional<bool> use_borrowed_io;
};

const char* LrtAppleCoreAiOptionsGetIdentifier() { return "apple_coreai"; }

LiteRtStatus LrtCreateAppleCoreAiOptions(LrtAppleCoreAiOptions* options) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *options = new LrtAppleCoreAiOptionsT;
  return kLiteRtStatusOk;
}

void LrtDestroyAppleCoreAiOptions(LrtAppleCoreAiOptions options) {
  delete options;
}

LiteRtStatus LrtCreateAppleCoreAiOptionsFromToml(
    const char* toml_payload, LrtAppleCoreAiOptions* options) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LITERT_RETURN_IF_ERROR(LrtCreateAppleCoreAiOptions(options));

  if (toml_payload == nullptr || toml_payload[0] == '\0') {
    return kLiteRtStatusOk;
  }

  LrtAppleCoreAiOptions parsed = *options;
  const LiteRtStatus status = litert::internal::ParseToml(
      toml_payload,
      [parsed](absl::string_view key, absl::string_view value) -> LiteRtStatus {
        if (key == kComputeUnitKey) {
          LITERT_ASSIGN_OR_RETURN(const int64_t compute_unit,
                                  litert::internal::ParseTomlInt(value));
          // Validate before the cast: converting an unknown value to the C
          // enum would be undefined behaviour in C++.
          if (!IsValidComputeUnit(compute_unit)) {
            return kLiteRtStatusErrorInvalidArgument;
          }
          return LrtAppleCoreAiOptionsSetComputeUnit(
              parsed, static_cast<LiteRtAppleCoreAiComputeUnit>(compute_unit));
        }
        if (key == kModelCacheDirectoryKey) {
          // `ParseToml` already strips the surrounding quotes.
          return LrtAppleCoreAiOptionsSetModelCacheDirectory(
              parsed, std::string(value).c_str());
        }
        if (key == kKeepModelCacheKey) {
          LITERT_ASSIGN_OR_RETURN(const bool keep_model_cache,
                                  litert::internal::ParseTomlBool(value));
          return LrtAppleCoreAiOptionsSetKeepModelCache(parsed,
                                                        keep_model_cache);
        }
        if (key == kUseRuntimeOwnedBuffersKey) {
          LITERT_ASSIGN_OR_RETURN(const bool use_runtime_owned_buffers,
                                  litert::internal::ParseTomlBool(value));
          return LrtAppleCoreAiOptionsSetUseRuntimeOwnedBuffers(
              parsed, use_runtime_owned_buffers);
        }
        if (key == kUseBorrowedIoKey) {
          LITERT_ASSIGN_OR_RETURN(const bool use_borrowed_io,
                                  litert::internal::ParseTomlBool(value));
          return LrtAppleCoreAiOptionsSetUseBorrowedIo(parsed, use_borrowed_io);
        }
        // Unknown keys are ignored to keep the payload forward compatible.
        return kLiteRtStatusOk;
      });

  if (status != kLiteRtStatusOk) {
    LrtDestroyAppleCoreAiOptions(*options);
    *options = nullptr;
  }
  return status;
}

LiteRtStatus LrtGetOpaqueAppleCoreAiOptionsData(
    LrtAppleCoreAiOptions options, const char** identifier, void** payload,
    void (**payload_deleter)(void*)) {
  if (options == nullptr || identifier == nullptr || payload == nullptr ||
      payload_deleter == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  litert::internal::OptionsEncoder encoder;
  if (options->compute_unit.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(
        kComputeUnitKey, static_cast<int>(*options->compute_unit)));
  }
  if (options->model_cache_directory.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeString(
        kModelCacheDirectoryKey, *options->model_cache_directory));
  }
  if (options->keep_model_cache.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeBool(kKeepModelCacheKey, *options->keep_model_cache));
  }
  if (options->use_runtime_owned_buffers.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeBool(
        kUseRuntimeOwnedBuffersKey, *options->use_runtime_owned_buffers));
  }
  if (options->use_borrowed_io.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeBool(kUseBorrowedIoKey, *options->use_borrowed_io));
  }

  *identifier = LrtAppleCoreAiOptionsGetIdentifier();
  litert::internal::MakeCStringPayload(encoder.Str(), payload, payload_deleter);
  return kLiteRtStatusOk;
}

// compute_unit ----------------------------------------------------------------

LiteRtStatus LrtAppleCoreAiOptionsSetComputeUnit(
    LrtAppleCoreAiOptions options, LiteRtAppleCoreAiComputeUnit compute_unit) {
  if (options == nullptr || !IsValidComputeUnit(compute_unit)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->compute_unit = compute_unit;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtAppleCoreAiOptionsGetComputeUnit(
    LrtAppleCoreAiOptions options, LiteRtAppleCoreAiComputeUnit* compute_unit) {
  if (options == nullptr || compute_unit == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *compute_unit = options->compute_unit.value_or(kDefaultComputeUnit);
  return kLiteRtStatusOk;
}

// model_cache_directory -------------------------------------------------------

LiteRtStatus LrtAppleCoreAiOptionsSetModelCacheDirectory(
    LrtAppleCoreAiOptions options, const char* model_cache_directory) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (model_cache_directory == nullptr) {
    return kLiteRtStatusOk;
  }
  const absl::string_view directory(model_cache_directory);
  if (directory.find_first_of(kLineBreakCharacters) !=
      absl::string_view::npos) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (directory.empty()) {
    options->model_cache_directory.reset();
  } else {
    options->model_cache_directory = std::string(directory);
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LrtAppleCoreAiOptionsGetModelCacheDirectory(
    LrtAppleCoreAiOptions options, const char** model_cache_directory) {
  if (options == nullptr || model_cache_directory == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *model_cache_directory = options->model_cache_directory.has_value()
                               ? options->model_cache_directory->c_str()
                               : kDefaultModelCacheDirectory;
  return kLiteRtStatusOk;
}

// keep_model_cache ------------------------------------------------------------

LiteRtStatus LrtAppleCoreAiOptionsSetKeepModelCache(
    LrtAppleCoreAiOptions options, bool keep_model_cache) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->keep_model_cache = keep_model_cache;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtAppleCoreAiOptionsGetKeepModelCache(
    LrtAppleCoreAiOptions options, bool* keep_model_cache) {
  if (options == nullptr || keep_model_cache == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *keep_model_cache =
      options->keep_model_cache.value_or(kDefaultKeepModelCache);
  return kLiteRtStatusOk;
}

// use_runtime_owned_buffers ---------------------------------------------------

LiteRtStatus LrtAppleCoreAiOptionsSetUseRuntimeOwnedBuffers(
    LrtAppleCoreAiOptions options, bool use_runtime_owned_buffers) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->use_runtime_owned_buffers = use_runtime_owned_buffers;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtAppleCoreAiOptionsGetUseRuntimeOwnedBuffers(
    LrtAppleCoreAiOptions options, bool* use_runtime_owned_buffers) {
  if (options == nullptr || use_runtime_owned_buffers == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *use_runtime_owned_buffers =
      options->use_runtime_owned_buffers.value_or(
          kDefaultUseRuntimeOwnedBuffers);
  return kLiteRtStatusOk;
}

// use_borrowed_io -------------------------------------------------------------

LiteRtStatus LrtAppleCoreAiOptionsSetUseBorrowedIo(
    LrtAppleCoreAiOptions options, bool use_borrowed_io) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->use_borrowed_io = use_borrowed_io;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtAppleCoreAiOptionsGetUseBorrowedIo(
    LrtAppleCoreAiOptions options, bool* use_borrowed_io) {
  if (options == nullptr || use_borrowed_io == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *use_borrowed_io = options->use_borrowed_io.value_or(kDefaultUseBorrowedIo);
  return kLiteRtStatusOk;
}
